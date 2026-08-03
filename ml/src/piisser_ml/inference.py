from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from math import isfinite
from threading import BoundedSemaphore
from typing import Any

import numpy as np
import tensorflow as tf

from piisser_ml.artifacts import LoadedArtifact
from piisser_ml.domain import ENTITY_SUBTYPES, DetectedSpan
from piisser_ml.errors import (
    InferenceBusyError,
    InferenceExecutionError,
    InputComplexityError,
    OutputComplexityError,
)
from piisser_ml.model_output import probabilities_from_outputs
from piisser_ml.tokenization import (
    ASCII_TOKEN_PATTERN,
    SEQUENCE_LENGTH,
    TokenPredictionDecoder,
    piece_rows,
)

_DEFAULT_MAX_INPUT_BYTES = 1_048_576
_MAX_PRETOKENS = 24_000
_MAX_UNIQUE_WORDPIECES = 24_000
_MAX_MODEL_WINDOWS = 256
_MAX_ENTITIES = 1_000
_TOKENIZER_BATCH_SIZE = 256
_MODEL_BATCH_SIZE = 32
_SUPPORTED_CONTROLS = frozenset((0x09, 0x0A, 0x0D))
_SUPPORTED_SUBTYPES = frozenset(ENTITY_SUBTYPES)
_INFERENCE_SEMAPHORE = BoundedSemaphore(1)


@dataclass(slots=True)
class _StreamingToken:
    global_index: int
    byte_start: int
    byte_end: int
    piece_ids: list[int]

    def clear(self) -> None:
        for index in range(len(self.piece_ids)):
            self.piece_ids[index] = 0
        self.piece_ids.clear()


@dataclass(frozen=True, slots=True)
class _StreamingMapping:
    token_position: int
    global_index: int
    byte_start: int
    byte_end: int


@dataclass(slots=True)
class _StreamingWindow:
    token_ids: list[int]
    padding_mask: list[int]
    mappings: list[_StreamingMapping]

    def clear(self) -> None:
        for values in (self.token_ids, self.padding_mask):
            for index in range(len(values)):
                values[index] = 0
            values.clear()
        self.mappings.clear()


@dataclass(slots=True)
class _ProbabilityTotal:
    values: np.ndarray
    count: int
    byte_start: int
    byte_end: int


def _iter_wordpieces(
    text: bytearray,
    tokenizer: Any,
    batch_size: int = _TOKENIZER_BATCH_SIZE,
) -> Generator[_StreamingToken]:
    matches = iter(ASCII_TOKEN_PATTERN.finditer(text))
    global_index = 0
    rows: list[list[int]] = []
    try:
        while True:
            offsets: list[tuple[int, int]] = []
            for _ in range(batch_size):
                try:
                    match = next(matches)
                except StopIteration:
                    break
                offsets.append((match.start(), match.end()))
            if not offsets:
                return

            texts: list[str] = []
            token_values: tf.Tensor | None = None
            grouped_pieces: object | None = None
            rows = []
            try:
                texts.extend(text[start:end].decode("ascii") for start, end in offsets)
                token_values = tf.constant(
                    [[value] for value in texts],
                    dtype=tf.string,
                )
                grouped_pieces = tokenizer(token_values)
                rows = piece_rows(grouped_pieces)
            finally:
                token_values = None
                grouped_pieces = None
                for index in range(len(texts)):
                    texts[index] = ""
                texts.clear()

            if len(rows) != len(offsets):
                raise ValueError("WordPiece grouping did not preserve pretoken count")
            if any(not row for row in rows):
                raise ValueError("a pretoken produced no WordPiece tokens")
            for (start, end), row in zip(offsets, rows, strict=True):
                yield _StreamingToken(
                    global_index=global_index,
                    byte_start=start,
                    byte_end=end,
                    piece_ids=list(row),
                )
                global_index += 1
            for row in rows:
                row.clear()
            rows.clear()
    finally:
        for row in rows:
            row.clear()
        rows.clear()


def _preflight_wordpieces(
    text: bytearray,
    tokenizer: Any,
    budget: int = _MAX_UNIQUE_WORDPIECES,
) -> int:
    stream = _iter_wordpieces(text, tokenizer)
    count = 0
    try:
        for token in stream:
            count += len(token.piece_ids)
            token.clear()
            if count > budget:
                raise InputComplexityError("input complexity limit exceeded")
    finally:
        stream.close()
    return count


def _preflight_pretokens(
    text: bytearray,
    budget: int = _MAX_PRETOKENS,
) -> int:
    count = 0
    for _ in ASCII_TOKEN_PATTERN.finditer(text):
        count += 1
        if count > budget:
            raise InputComplexityError("input complexity limit exceeded")
    return count


def _stream_windows(
    text: bytearray,
    tokenizer: Any,
    sequence_length: int,
    token_overlap: int,
) -> Generator[_StreamingWindow]:
    content_capacity = sequence_length - 2
    source = _iter_wordpieces(text, tokenizer)
    carry: list[_StreamingToken] = []
    active: list[_StreamingToken] = []
    pending: _StreamingToken | None = None
    try:
        while True:
            active = carry
            carry = []
            content_count = sum(len(token.piece_ids) for token in active)
            exhausted = False
            while True:
                if pending is None:
                    try:
                        token = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                else:
                    token = pending
                    pending = None
                piece_count = len(token.piece_ids)
                if piece_count > content_capacity:
                    token.clear()
                    raise ValueError("a pretoken exceeds the model window capacity")
                if content_count + piece_count > content_capacity:
                    pending = token
                    break
                active.append(token)
                content_count += piece_count

            if not active:
                if exhausted:
                    break
                raise ValueError("a pretoken exceeds the model window capacity")

            content_ids: list[int] = []
            mappings: list[_StreamingMapping] = []
            token_position = 1
            for token in active:
                mappings.append(
                    _StreamingMapping(
                        token_position=token_position,
                        global_index=token.global_index,
                        byte_start=token.byte_start,
                        byte_end=token.byte_end,
                    )
                )
                content_ids.extend(token.piece_ids)
                token_position += len(token.piece_ids)

            if not exhausted:
                if pending is None:
                    raise ValueError("streaming window did not retain lookahead")
                overlap_budget = min(
                    token_overlap,
                    content_capacity - len(pending.piece_ids),
                )
                overlap_count = 0
                overlap_start = len(active)
                while overlap_start > 0:
                    candidate_count = len(active[overlap_start - 1].piece_ids)
                    if overlap_count + candidate_count > overlap_budget:
                        break
                    overlap_start -= 1
                    overlap_count += candidate_count
                carry = active[overlap_start:]
            else:
                overlap_start = len(active)

            occupied = len(content_ids) + 2
            padding = sequence_length - occupied
            window = _StreamingWindow(
                token_ids=[
                    int(tokenizer.cls_token_id),
                    *content_ids,
                    int(tokenizer.sep_token_id),
                    *(int(tokenizer.pad_token_id) for _ in range(padding)),
                ],
                padding_mask=[1] * occupied + [0] * padding,
                mappings=mappings,
            )
            for token in active[:overlap_start]:
                token.clear()
            active = []
            yield window
            if exhausted:
                break
    finally:
        for token in active:
            token.clear()
        for token in carry:
            token.clear()
        if pending is not None:
            pending.clear()
        source.close()


class _ProbabilityMerger:
    def __init__(self, decoder: TokenPredictionDecoder) -> None:
        self._decoder = decoder
        self._totals: dict[int, _ProbabilityTotal] = {}
        self._next_index = 0

    def consume(
        self,
        window: _StreamingWindow,
        probabilities: np.ndarray,
    ) -> None:
        if not window.mappings:
            raise ValueError("streaming window has no token mappings")
        self._finalize_until(window.mappings[0].global_index)
        for mapping in window.mappings:
            values = probabilities[mapping.token_position]
            total = self._totals.get(mapping.global_index)
            if total is None:
                self._totals[mapping.global_index] = _ProbabilityTotal(
                    values=values.copy(),
                    count=1,
                    byte_start=mapping.byte_start,
                    byte_end=mapping.byte_end,
                )
                continue
            if (
                total.byte_start != mapping.byte_start
                or total.byte_end != mapping.byte_end
            ):
                raise ValueError("overlap token offsets do not match")
            total.values += values
            total.count += 1

    def finish(self) -> tuple[DetectedSpan, ...]:
        if self._totals:
            self._finalize_until(max(self._totals) + 1)
        return self._decoder.finish()

    def clear(self) -> None:
        for total in self._totals.values():
            total.values.fill(0)
        self._totals.clear()

    def _finalize_until(self, boundary: int) -> None:
        while self._next_index < boundary:
            try:
                total = self._totals.pop(self._next_index)
            except KeyError as error:
                raise ValueError(
                    "token probabilities have incomplete coverage"
                ) from error
            total.values /= total.count
            self._decoder.consume(
                total.values,
                total.byte_start,
                total.byte_end,
            )
            total.values.fill(0)
            self._next_index += 1


class InferenceEngine:
    def __init__(
        self,
        artifact: LoadedArtifact,
        threshold: float,
        max_input_bytes: int = _DEFAULT_MAX_INPUT_BYTES,
    ) -> None:
        if isinstance(threshold, bool):
            raise TypeError("confidence threshold must be a number")
        try:
            normalized_threshold = float(threshold)
        except (TypeError, ValueError) as error:
            raise ValueError("confidence threshold must be between 0 and 1") from error
        if (
            not isfinite(normalized_threshold)
            or normalized_threshold < 0.0
            or normalized_threshold > 1.0
        ):
            raise ValueError("confidence threshold must be between 0 and 1")
        if type(max_input_bytes) is not int:
            raise TypeError("max input bytes must be an integer")
        if max_input_bytes <= 0:
            raise ValueError("max input bytes must be positive")

        self._artifact = artifact
        self._threshold = normalized_threshold
        self._max_input_bytes = max_input_bytes

    def try_acquire(self) -> bool:
        return _INFERENCE_SEMAPHORE.acquire(blocking=False)

    def release(self) -> None:
        _INFERENCE_SEMAPHORE.release()

    def detect(self, text: bytes) -> tuple[DetectedSpan, ...]:
        if not isinstance(text, bytes):
            raise TypeError("inference input must be bytes")
        if not self.try_acquire():
            del text
            raise InferenceBusyError("inference is busy") from None
        request = text
        del text
        try:
            return self.detect_reserved(request)
        finally:
            request = b""
            self.release()

    def detect_reserved(self, text: bytes) -> tuple[DetectedSpan, ...]:
        if not isinstance(text, bytes):
            raise TypeError("inference input must be bytes")
        text_length = len(text)
        if text_length > self._max_input_bytes:
            limit = (
                "1 MiB"
                if self._max_input_bytes == _DEFAULT_MAX_INPUT_BYTES
                else f"{self._max_input_bytes} byte"
            )
            del text
            raise ValueError(f"inference input exceeds {limit} input limit")

        text_copy: bytearray | None = None
        try:
            text_copy = bytearray(text)
            del text
            return self._detect_locked(text_copy, text_length)
        finally:
            if text_copy is not None:
                text_copy[:] = bytes(text_length)

    def _detect_locked(
        self,
        text: bytearray,
        text_length: int,
    ) -> tuple[DetectedSpan, ...]:
        if any(
            value not in _SUPPORTED_CONTROLS and not 0x20 <= value <= 0x7E
            for value in text
        ):
            raise ValueError("input contains an unsupported ASCII byte")
        if not text:
            return ()

        input_complexity_failure = False
        output_complexity_failure = False
        execution_failure = False
        spans: tuple[DetectedSpan, ...] = ()
        try:
            _preflight_pretokens(text)
            _preflight_wordpieces(
                text,
                self._artifact.tokenizer,
            )
            spans = self._infer_stream(text)
            spans = self._validate_spans(spans, text_length)
        except InputComplexityError as error:
            error.__traceback__ = None
            input_complexity_failure = True
        except OutputComplexityError as error:
            error.__traceback__ = None
            output_complexity_failure = True
        except Exception as error:  # noqa: BLE001
            error.__traceback__ = None
            execution_failure = True

        if input_complexity_failure:
            raise InputComplexityError("input complexity limit exceeded") from None
        if output_complexity_failure:
            raise OutputComplexityError("output complexity limit exceeded") from None
        if execution_failure:
            raise InferenceExecutionError("inference failed") from None
        return spans

    def _infer_stream(self, text: bytearray) -> tuple[DetectedSpan, ...]:
        windows = _stream_windows(
            text,
            self._artifact.tokenizer,
            self._artifact.manifest.sequence_length,
            self._artifact.manifest.token_overlap,
        )
        batch: list[_StreamingWindow] = []
        merger = _ProbabilityMerger(
            TokenPredictionDecoder(
                self._threshold,
                max_entities=_MAX_ENTITIES,
            )
        )
        window_count = 0
        try:
            for window in windows:
                window_count += 1
                if window_count > _MAX_MODEL_WINDOWS:
                    window.clear()
                    raise InputComplexityError("input complexity limit exceeded")
                batch.append(window)
                if len(batch) == _MODEL_BATCH_SIZE:
                    self._infer_batch(batch, merger)
                    batch.clear()
            if batch:
                self._infer_batch(batch, merger)
                batch.clear()
            return merger.finish()
        finally:
            windows.close()
            for window in batch:
                window.clear()
            batch.clear()
            merger.clear()

    def _infer_batch(
        self,
        windows: list[_StreamingWindow],
        merger: _ProbabilityMerger,
    ) -> None:
        shape = (len(windows), SEQUENCE_LENGTH)
        token_ids = np.zeros(shape, dtype=np.int32)
        segment_ids = np.zeros(shape, dtype=np.int32)
        padding_mask = np.zeros(shape, dtype=np.int32)
        batch_probabilities: np.ndarray | None = None
        try:
            for row, window in enumerate(windows):
                token_ids[row] = window.token_ids
                padding_mask[row] = window.padding_mask
            outputs = self._artifact.signature(
                token_ids=token_ids,
                segment_ids=segment_ids,
                padding_mask=padding_mask,
            )
            batch_probabilities = self._model_probabilities(
                outputs,
                len(windows),
            )
            for row, window in enumerate(windows):
                merger.consume(window, batch_probabilities[row])
        finally:
            if batch_probabilities is not None:
                batch_probabilities.fill(0)
            token_ids.fill(0)
            segment_ids.fill(0)
            padding_mask.fill(0)
            for window in windows:
                window.clear()

    @staticmethod
    def _model_probabilities(
        outputs: object,
        batch_size: int,
    ) -> np.ndarray:
        return probabilities_from_outputs(outputs, batch_size)

    @staticmethod
    def _validate_spans(
        spans: object,
        text_length: int,
    ) -> tuple[DetectedSpan, ...]:
        if not isinstance(spans, tuple):
            raise TypeError("decoded spans must be a tuple")

        for span in spans:
            if not isinstance(span, DetectedSpan):
                raise TypeError("decoded span has an invalid type")
            if (
                span.sub_type not in _SUPPORTED_SUBTYPES
                or type(span.start) is not int
                or type(span.end) is not int
                or span.start < 0
                or span.end <= span.start
                or span.end > text_length
                or not isfinite(span.confidence)
                or span.confidence < 0.0
                or span.confidence > 1.0
            ):
                raise ValueError("decoded span is invalid")

        return tuple(
            sorted(
                spans,
                key=lambda span: (span.start, span.end, span.sub_type),
            )
        )
