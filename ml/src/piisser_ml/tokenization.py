from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
import tensorflow as tf
from keras_hub.models import BertTokenizer

from piisser_ml.bio import TAG_TO_ID, TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, DetectedSpan, EntitySubtype, Example
from piisser_ml.errors import OutputComplexityError

PRESET = "bert_small_en_uncased"
SEQUENCE_LENGTH = 128
TOKEN_OVERLAP = 32

ASCII_TOKEN_PATTERN = re.compile(rb"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\s]")
_SUPPORTED_CONTROLS = frozenset((0x09, 0x0A, 0x0D))
_TAG_DETAILS: tuple[tuple[str, EntitySubtype] | None, ...] = (None,) + tuple(
    (prefix, sub_type)
    for sub_type in ENTITY_SUBTYPES
    for prefix in ("B", "I")
)


@dataclass(frozen=True, slots=True)
class AsciiToken:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TokenByteMapping:
    token_position: int
    byte_start: int
    byte_end: int
    is_first_subword: bool


@dataclass(frozen=True, slots=True)
class FirstSubwordMapping:
    token_position: int
    global_token_index: int
    byte_start: int
    byte_end: int


@dataclass(frozen=True, slots=True)
class TokenWindow:
    token_ids: tuple[int, ...]
    segment_ids: tuple[int, ...]
    padding_mask: tuple[int, ...]
    first_subwords: tuple[FirstSubwordMapping, ...]


@dataclass(frozen=True, slots=True)
class WindowedTokens:
    original_tokens: tuple[AsciiToken, ...]
    windows: tuple[TokenWindow, ...]


@dataclass(frozen=True, slots=True)
class EncodedDataset:
    token_ids: np.ndarray
    segment_ids: np.ndarray
    padding_mask: np.ndarray
    label_ids: np.ndarray
    sample_weights: np.ndarray
    token_to_bytes: tuple[tuple[TokenByteMapping, ...], ...]

    def model_inputs(self) -> dict[str, np.ndarray]:
        return {
            "token_ids": self.token_ids,
            "segment_ids": self.segment_ids,
            "padding_mask": self.padding_mask,
        }


def create_tokenizer(
    vocabulary: Sequence[str] | str | None = None,
    preset: str = PRESET,
) -> BertTokenizer:
    if vocabulary is None:
        tokenizer = BertTokenizer.from_preset(preset, split=False)
    else:
        tokenizer = BertTokenizer(
            vocabulary=vocabulary,
            lowercase=True,
            split=False,
        )
    if tokenizer.split:
        raise ValueError("BERT tokenizer pre-splitting must be disabled")
    return tokenizer


def tokenizer_vocabulary_bytes(tokenizer: BertTokenizer) -> bytes:
    vocabulary = tuple(tokenizer.get_vocabulary())
    if not vocabulary or any(
        not isinstance(token, str) or "\n" in token or "\r" in token
        for token in vocabulary
    ):
        raise ValueError("tokenizer vocabulary is invalid")
    return ("\n".join(vocabulary) + "\n").encode("utf-8")


def pretokenize_ascii(text: str) -> tuple[AsciiToken, ...]:
    try:
        encoded = text.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError(
            "training text must contain only supported ASCII bytes"
        ) from error
    if any(
        byte not in _SUPPORTED_CONTROLS and not 0x20 <= byte <= 0x7E for byte in encoded
    ):
        raise ValueError("training text must contain only supported ASCII bytes")

    tokens = tuple(
        AsciiToken(
            text=match.group().decode("ascii"),
            start=match.start(),
            end=match.end(),
        )
        for match in ASCII_TOKEN_PATTERN.finditer(encoded)
    )
    covered = bytearray(len(encoded))
    for token in tokens:
        covered[token.start : token.end] = b"\x01" * (token.end - token.start)
    if any(
        byte not in _SUPPORTED_CONTROLS and byte != 0x20 and not covered[index]
        for index, byte in enumerate(encoded)
    ):
        raise ValueError("non-whitespace byte was not tokenized")
    return tokens


def _labels_for_tokens(
    example: Example,
    tokens: tuple[AsciiToken, ...],
) -> tuple[int, ...]:
    labels: list[int] = []
    for token in tokens:
        containing = tuple(
            span
            for span in example.spans
            if span.start <= token.start and token.end <= span.end
        )
        overlapping = tuple(
            span
            for span in example.spans
            if span.start < token.end and token.start < span.end
        )
        if overlapping and not containing:
            raise ValueError("entity boundary does not align with ASCII tokens")
        if not containing:
            labels.append(TAG_TO_ID["O"])
            continue
        if len(containing) != 1:
            raise ValueError("token belongs to multiple entities")
        span = containing[0]
        prefix = "B" if token.start == span.start else "I"
        labels.append(TAG_TO_ID[f"{prefix}-{span.sub_type.upper()}"])

    for span in example.spans:
        entity_tokens = tuple(
            token
            for token in tokens
            if span.start <= token.start and token.end <= span.end
        )
        if (
            not entity_tokens
            or entity_tokens[0].start != span.start
            or entity_tokens[-1].end != span.end
        ):
            raise ValueError("entity span is not exactly aligned with ASCII tokens")
    return tuple(labels)


def piece_rows(value: Any) -> list[list[int]]:
    if isinstance(value, tf.RaggedTensor):
        rows = value.to_list()
    elif tf.is_tensor(value):
        rows = value.numpy().tolist()
    else:
        rows = value
    return [[int(piece) for piece in row] for row in rows]


def _wordpieces_for_tokens(
    tokenizer: BertTokenizer,
    tokens: tuple[AsciiToken, ...],
    batch_size: int,
) -> tuple[tuple[int, ...], ...]:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("tokenizer batch size must be a positive integer")

    output: list[tuple[int, ...]] = []
    for batch_start in range(0, len(tokens), batch_size):
        batch = tokens[batch_start : batch_start + batch_size]
        grouped_pieces = tokenizer(
            tf.constant([[token.text] for token in batch], dtype=tf.string)
        )
        rows = piece_rows(grouped_pieces)
        if len(rows) != len(batch):
            raise ValueError("WordPiece grouping did not preserve pretoken count")
        if any(not row for row in rows):
            raise ValueError("a pretoken produced no WordPiece tokens")
        output.extend(tuple(row) for row in rows)
    return tuple(output)


def _tokenize_pretokens(
    tokenizer: BertTokenizer,
    tokenized_examples: tuple[tuple[AsciiToken, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    flat_tokens = tuple(
        token for example_tokens in tokenized_examples for token in example_tokens
    )
    if not flat_tokens:
        return tuple(() for _ in tokenized_examples)

    piece_rows = _wordpieces_for_tokens(tokenizer, flat_tokens, 256)
    output: list[tuple[tuple[int, ...], ...]] = []
    cursor = 0
    for example_tokens in tokenized_examples:
        rows = piece_rows[cursor : cursor + len(example_tokens)]
        output.append(tuple(rows))
        cursor += len(example_tokens)
    if cursor != len(piece_rows):
        raise ValueError("WordPiece grouping did not preserve pretoken count")
    return tuple(output)


def build_token_windows(
    text: str,
    tokenizer: BertTokenizer,
    sequence_length: int = SEQUENCE_LENGTH,
    token_overlap: int = TOKEN_OVERLAP,
    tokenizer_batch_size: int = 256,
) -> WindowedTokens:
    if type(sequence_length) is not int or sequence_length < 3:
        raise ValueError("sequence length must be an integer of at least 3")
    content_capacity = sequence_length - 2
    if (
        type(token_overlap) is not int
        or token_overlap < 0
        or token_overlap > content_capacity
    ):
        raise ValueError("token overlap is invalid")

    original_tokens = pretokenize_ascii(text)
    wordpieces = _wordpieces_for_tokens(
        tokenizer,
        original_tokens,
        tokenizer_batch_size,
    )
    if any(len(pieces) > content_capacity for pieces in wordpieces):
        raise ValueError("a pretoken exceeds the model window capacity")
    if not original_tokens:
        return WindowedTokens(original_tokens=(), windows=())

    windows: list[TokenWindow] = []
    start = 0
    while start < len(original_tokens):
        end = start
        content_count = 0
        while (
            end < len(original_tokens)
            and content_count + len(wordpieces[end]) <= content_capacity
        ):
            content_count += len(wordpieces[end])
            end += 1
        if end == start:
            raise ValueError("a pretoken exceeds the model window capacity")

        content_ids: list[int] = []
        first_subwords: list[FirstSubwordMapping] = []
        token_position = 1
        for global_index in range(start, end):
            token = original_tokens[global_index]
            pieces = wordpieces[global_index]
            first_subwords.append(
                FirstSubwordMapping(
                    token_position=token_position,
                    global_token_index=global_index,
                    byte_start=token.start,
                    byte_end=token.end,
                )
            )
            content_ids.extend(pieces)
            token_position += len(pieces)

        occupied = len(content_ids) + 2
        padding = sequence_length - occupied
        windows.append(
            TokenWindow(
                token_ids=(
                    int(tokenizer.cls_token_id),
                    *content_ids,
                    int(tokenizer.sep_token_id),
                    *(int(tokenizer.pad_token_id) for _ in range(padding)),
                ),
                segment_ids=(0,) * sequence_length,
                padding_mask=(1,) * occupied + (0,) * padding,
                first_subwords=tuple(first_subwords),
            )
        )
        if end == len(original_tokens):
            break

        next_token_count = len(wordpieces[end])
        overlap_budget = min(
            token_overlap,
            content_capacity - next_token_count,
        )
        next_start = end
        overlap_count = 0
        while next_start > start:
            candidate_count = len(wordpieces[next_start - 1])
            if overlap_count + candidate_count > overlap_budget:
                break
            next_start -= 1
            overlap_count += candidate_count
        start = end if next_start <= start else next_start

    return WindowedTokens(
        original_tokens=original_tokens,
        windows=tuple(windows),
    )


def merge_token_probabilities(
    encoded: WindowedTokens,
    values: tuple[np.ndarray, ...],
) -> np.ndarray:
    if len(encoded.windows) != len(values):
        raise ValueError("window and probability counts do not match")
    if not encoded.original_tokens:
        if values:
            raise ValueError("empty tokenization has window probabilities")
        return np.empty((0, len(TAGS)), dtype=np.float32)

    totals = np.zeros(
        (len(encoded.original_tokens), len(TAGS)),
        dtype=np.float32,
    )
    counts = np.zeros(len(encoded.original_tokens), dtype=np.int32)
    for window, probabilities in zip(encoded.windows, values, strict=True):
        if probabilities.shape != (len(window.token_ids), len(TAGS)):
            raise ValueError("window probability shape is invalid")
        for mapping in window.first_subwords:
            totals[mapping.global_token_index] += probabilities[mapping.token_position]
            counts[mapping.global_token_index] += 1

    if np.any(counts == 0):
        raise ValueError("token probabilities have incomplete coverage")
    totals /= counts[:, np.newaxis]
    return totals


def encode_examples(
    examples: Sequence[Example],
    tokenizer: BertTokenizer,
    sequence_length: int = SEQUENCE_LENGTH,
) -> EncodedDataset:
    if type(sequence_length) is not int or sequence_length < 2:
        raise ValueError("sequence length must be an integer of at least 2")
    items = tuple(examples)
    tokenized_examples = tuple(pretokenize_ascii(example.text) for example in items)
    wordpiece_examples = _tokenize_pretokens(tokenizer, tokenized_examples)
    shape = (len(items), sequence_length)
    token_ids = np.full(
        shape,
        int(tokenizer.pad_token_id),
        dtype=np.int32,
    )
    segment_ids = np.zeros(shape, dtype=np.int32)
    padding_mask = np.zeros(shape, dtype=np.int32)
    label_ids = np.zeros(shape, dtype=np.int32)
    sample_weights = np.zeros(shape, dtype=np.float32)
    all_mappings: list[tuple[TokenByteMapping, ...]] = []
    for row, (example, tokens, wordpieces) in enumerate(
        zip(items, tokenized_examples, wordpiece_examples, strict=True)
    ):
        token_labels = _labels_for_tokens(example, tokens)
        required_length = 2 + sum(len(pieces) for pieces in wordpieces)
        if required_length > sequence_length:
            raise ValueError(
                f"training example needs {required_length} tokens and exceeds "
                f"{sequence_length}"
            )

        token_ids[row, 0] = int(tokenizer.cls_token_id)
        cursor = 1
        mappings: list[TokenByteMapping] = []
        for token, pieces, label in zip(
            tokens,
            wordpieces,
            token_labels,
            strict=True,
        ):
            token_ids[row, cursor : cursor + len(pieces)] = pieces
            label_ids[row, cursor] = label
            sample_weights[row, cursor] = 1.0
            mappings.extend(
                TokenByteMapping(
                    token_position=cursor + piece_index,
                    byte_start=token.start,
                    byte_end=token.end,
                    is_first_subword=piece_index == 0,
                )
                for piece_index in range(len(pieces))
            )
            cursor += len(pieces)
        token_ids[row, cursor] = int(tokenizer.sep_token_id)
        padding_mask[row, : cursor + 1] = 1
        all_mappings.append(tuple(mappings))

    return EncodedDataset(
        token_ids=token_ids,
        segment_ids=segment_ids,
        padding_mask=padding_mask,
        label_ids=label_ids,
        sample_weights=sample_weights,
        token_to_bytes=tuple(all_mappings),
    )


class TokenPredictionDecoder:
    def __init__(
        self,
        threshold: float,
        max_entities: int | None = None,
    ) -> None:
        if (
            isinstance(threshold, bool)
            or not isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("confidence threshold must be between 0 and 1")
        if max_entities is not None and (
            type(max_entities) is not int or max_entities <= 0
        ):
            raise ValueError("maximum entities must be a positive integer")
        self._threshold = threshold
        self._max_entities = max_entities
        self._detected: list[DetectedSpan] = []
        self._current_sub_type: EntitySubtype | None = None
        self._current_start = 0
        self._current_end = 0
        self._confidence_sum = 0.0
        self._tag_count = 0

    def consume(
        self,
        probability_row: np.ndarray,
        start: int,
        end: int,
    ) -> None:
        if probability_row.shape != (len(TAGS),) or not np.all(
            np.isfinite(probability_row)
        ):
            raise ValueError("token probabilities are invalid")
        tag_id = int(np.argmax(probability_row))
        details = _TAG_DETAILS[tag_id]
        if details is None:
            self._flush()
            return
        prefix, sub_type = details
        if prefix == "B" or self._current_sub_type != sub_type:
            self._flush()
            self._current_sub_type = sub_type
            self._current_start = start
        self._current_end = end
        self._confidence_sum += float(probability_row[tag_id])
        self._tag_count += 1

    def finish(self) -> tuple[DetectedSpan, ...]:
        self._flush()
        return tuple(self._detected)

    def _flush(self) -> None:
        try:
            if self._current_sub_type is not None:
                confidence = self._confidence_sum / self._tag_count
                threshold = np.float32(self._threshold)
                previous = np.nextafter(
                    threshold,
                    np.float32(-np.inf),
                )
                boundary = (float(threshold) + float(previous)) / 2.0
                if confidence >= boundary:
                    if (
                        self._max_entities is not None
                        and len(self._detected) >= self._max_entities
                    ):
                        raise OutputComplexityError("output complexity limit exceeded")
                    self._detected.append(
                        DetectedSpan(
                            self._current_sub_type,
                            self._current_start,
                            self._current_end,
                            confidence,
                        )
                    )
        finally:
            self._current_sub_type = None
            self._confidence_sum = 0.0
            self._tag_count = 0


def decode_token_predictions(
    probabilities: np.ndarray,
    token_to_bytes: tuple[TokenByteMapping, ...],
    threshold: float,
) -> tuple[DetectedSpan, ...]:
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != len(TAGS)
        or not np.all(np.isfinite(probabilities))
    ):
        raise ValueError("token probabilities are invalid")
    first_subwords = tuple(
        mapping for mapping in token_to_bytes if mapping.is_first_subword
    )
    positions = tuple(mapping.token_position for mapping in first_subwords)
    if any(
        position < 0 or position >= probabilities.shape[0] for position in positions
    ):
        raise ValueError("token-to-byte mapping is outside the probability array")
    relevant_probabilities = probabilities[list(positions)]
    decoder = TokenPredictionDecoder(threshold)
    for probability_row, mapping in zip(
        relevant_probabilities,
        first_subwords,
        strict=True,
    ):
        decoder.consume(
            probability_row,
            mapping.byte_start,
            mapping.byte_end,
        )
    return decoder.finish()
