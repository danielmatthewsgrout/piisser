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
from piisser_ml.domain import DetectedSpan, EntitySubtype, Example

PRESET = "bert_small_en_uncased"
SEQUENCE_LENGTH = 128

_ASCII_TOKEN = re.compile(rb"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\s]")
_SUPPORTED_CONTROLS = frozenset((0x09, 0x0A, 0x0D))
_TAG_DETAILS: tuple[tuple[str, EntitySubtype] | None, ...] = (
    None,
    ("B", "person"),
    ("I", "person"),
    ("B", "address"),
    ("I", "address"),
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
class EncodedDataset:
    token_ids: np.ndarray
    segment_ids: np.ndarray
    padding_mask: np.ndarray
    label_ids: np.ndarray
    sample_weights: np.ndarray
    token_to_bytes: tuple[tuple[TokenByteMapping, ...], ...]
    max_sequence_tokens: int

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
        for match in _ASCII_TOKEN.finditer(encoded)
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


def _piece_rows(value: Any) -> list[list[int]]:
    if isinstance(value, tf.RaggedTensor):
        rows = value.to_list()
    elif tf.is_tensor(value):
        rows = value.numpy().tolist()
    else:
        rows = value
    return [[int(piece) for piece in row] for row in rows]


def _tokenize_pretokens(
    tokenizer: BertTokenizer,
    tokenized_examples: tuple[tuple[AsciiToken, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    flat_tokens = tuple(
        token.text for example_tokens in tokenized_examples for token in example_tokens
    )
    if not flat_tokens:
        return tuple(() for _ in tokenized_examples)

    grouped_pieces = tokenizer(
        tf.constant([[token] for token in flat_tokens], dtype=tf.string)
    )
    piece_rows = _piece_rows(grouped_pieces)
    output: list[tuple[tuple[int, ...], ...]] = []
    cursor = 0
    for example_tokens in tokenized_examples:
        rows = piece_rows[cursor : cursor + len(example_tokens)]
        pieces = tuple(tuple(row) for row in rows)
        if any(not row for row in pieces):
            raise ValueError("a pretoken produced no WordPiece tokens")
        output.append(pieces)
        cursor += len(example_tokens)
    if cursor != len(piece_rows):
        raise ValueError("WordPiece grouping did not preserve pretoken count")
    return tuple(output)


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
    max_sequence_tokens = 0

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
        max_sequence_tokens = max(max_sequence_tokens, cursor + 1)
        all_mappings.append(tuple(mappings))

    return EncodedDataset(
        token_ids=token_ids,
        segment_ids=segment_ids,
        padding_mask=padding_mask,
        label_ids=label_ids,
        sample_weights=sample_weights,
        token_to_bytes=tuple(all_mappings),
        max_sequence_tokens=max_sequence_tokens,
    )


def _decode_word_bio(
    tag_ids: np.ndarray,
    probabilities: np.ndarray,
    offsets: tuple[tuple[int, int], ...],
    threshold: float,
) -> tuple[DetectedSpan, ...]:
    detected: list[DetectedSpan] = []
    current_sub_type: EntitySubtype | None = None
    current_start = 0
    current_end = 0
    confidence_sum = 0.0
    tag_count = 0

    def flush() -> None:
        nonlocal current_sub_type, confidence_sum, tag_count
        if current_sub_type is not None:
            confidence = confidence_sum / tag_count
            if confidence >= threshold:
                detected.append(
                    DetectedSpan(
                        current_sub_type,
                        current_start,
                        current_end,
                        confidence,
                    )
                )
        current_sub_type = None
        confidence_sum = 0.0
        tag_count = 0

    for raw_tag_id, probability_row, (start, end) in zip(
        tag_ids,
        probabilities,
        offsets,
        strict=True,
    ):
        tag_id = int(raw_tag_id)
        details = _TAG_DETAILS[tag_id]
        if details is None:
            flush()
            continue
        prefix, sub_type = details
        if prefix == "B" or current_sub_type != sub_type:
            flush()
            current_sub_type = sub_type
            current_start = start
        current_end = end
        confidence_sum += float(probability_row[tag_id])
        tag_count += 1
    flush()
    return tuple(detected)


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
    if (
        isinstance(threshold, bool)
        or not isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("confidence threshold must be between 0 and 1")

    first_subwords = tuple(
        mapping for mapping in token_to_bytes if mapping.is_first_subword
    )
    positions = tuple(mapping.token_position for mapping in first_subwords)
    if any(
        position < 0 or position >= probabilities.shape[0] for position in positions
    ):
        raise ValueError("token-to-byte mapping is outside the probability array")
    relevant_probabilities = probabilities[list(positions)]
    tag_ids = np.argmax(relevant_probabilities, axis=-1).astype(np.int32)
    offsets = tuple(
        (mapping.byte_start, mapping.byte_end) for mapping in first_subwords
    )
    return _decode_word_bio(
        tag_ids,
        relevant_probabilities,
        offsets,
        threshold,
    )
