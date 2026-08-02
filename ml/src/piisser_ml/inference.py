from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np
import tensorflow as tf

from piisser_ml.artifacts import LoadedArtifact
from piisser_ml.bio import TAGS
from piisser_ml.domain import DetectedSpan
from piisser_ml.tokenization import (
    SEQUENCE_LENGTH,
    TokenByteMapping,
    WindowedTokens,
    build_token_windows,
    decode_token_predictions,
    merge_token_probabilities,
)

_DEFAULT_MAX_INPUT_BYTES = 1_048_576
_MODEL_BATCH_SIZE = 32
_SUPPORTED_CONTROLS = frozenset((0x09, 0x0A, 0x0D))
_SUPPORTED_SUBTYPES = frozenset(("person", "address"))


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

    def detect(self, text: bytes) -> tuple[DetectedSpan, ...]:
        if not isinstance(text, bytes):
            raise TypeError("inference input must be bytes")
        if len(text) > self._max_input_bytes:
            limit = (
                "1 MiB"
                if self._max_input_bytes == _DEFAULT_MAX_INPUT_BYTES
                else f"{self._max_input_bytes} byte"
            )
            raise ValueError(f"inference input exceeds {limit} input limit")

        text_copy = bytearray(text)
        try:
            self._validate_ascii(text_copy)
            if not text_copy:
                return ()

            encoded = build_token_windows(
                text_copy.decode("ascii"),
                self._artifact.tokenizer,
                sequence_length=self._artifact.manifest.sequence_length,
                token_overlap=self._artifact.manifest.token_overlap,
            )
            if not encoded.windows:
                return ()

            window_probabilities = self._infer_windows(encoded)
            probabilities = merge_token_probabilities(
                encoded,
                window_probabilities,
            )
            self._validate_probabilities(probabilities)
            mappings = tuple(
                TokenByteMapping(
                    token_position=index,
                    byte_start=token.start,
                    byte_end=token.end,
                    is_first_subword=True,
                )
                for index, token in enumerate(encoded.original_tokens)
            )
            spans = decode_token_predictions(
                probabilities,
                mappings,
                self._threshold,
            )
            return self._validate_spans(spans, len(text_copy))
        finally:
            text_copy[:] = bytes(len(text_copy))

    @staticmethod
    def _validate_ascii(text: bytearray) -> None:
        if any(
            value not in _SUPPORTED_CONTROLS and not 0x20 <= value <= 0x7E
            for value in text
        ):
            raise ValueError("input contains an unsupported ASCII byte")

    def _infer_windows(
        self,
        encoded: WindowedTokens,
    ) -> tuple[np.ndarray, ...]:
        probabilities: list[np.ndarray] = []
        for batch_start in range(
            0,
            len(encoded.windows),
            _MODEL_BATCH_SIZE,
        ):
            batch_windows = encoded.windows[
                batch_start : batch_start + _MODEL_BATCH_SIZE
            ]
            shape = (len(batch_windows), SEQUENCE_LENGTH)
            token_ids = np.zeros(shape, dtype=np.int32)
            segment_ids = np.zeros(shape, dtype=np.int32)
            padding_mask = np.zeros(shape, dtype=np.int32)
            try:
                for row, window in enumerate(batch_windows):
                    token_ids[row] = window.token_ids
                    segment_ids[row] = window.segment_ids
                    padding_mask[row] = window.padding_mask
                outputs = self._artifact.signature(
                    token_ids=token_ids,
                    segment_ids=segment_ids,
                    padding_mask=padding_mask,
                )
                batch_probabilities = self._model_probabilities(
                    outputs,
                    len(batch_windows),
                )
                probabilities.extend(
                    batch_probabilities[row].copy() for row in range(len(batch_windows))
                )
            finally:
                token_ids.fill(0)
                segment_ids.fill(0)
                padding_mask.fill(0)
        return tuple(probabilities)

    @staticmethod
    def _model_probabilities(
        outputs: object,
        batch_size: int,
    ) -> np.ndarray:
        if not isinstance(outputs, Mapping) or set(outputs) != {"logits"}:
            raise ValueError("model output must contain exactly logits")

        try:
            logits = np.asarray(outputs["logits"])
        except (TypeError, ValueError) as error:
            raise ValueError("model logits are malformed") from error
        expected_shape = (batch_size, SEQUENCE_LENGTH, len(TAGS))
        if logits.shape != expected_shape:
            raise ValueError("model logits have an invalid shape")
        if logits.dtype != np.float32:
            raise ValueError("model logits must use float32")
        if not np.all(np.isfinite(logits)):
            raise ValueError("model logits must be finite")

        probabilities = tf.nn.softmax(logits, axis=-1).numpy()
        InferenceEngine._validate_probabilities(probabilities)
        return probabilities

    @staticmethod
    def _validate_probabilities(probabilities: np.ndarray) -> None:
        if probabilities.ndim not in (2, 3):
            raise ValueError("model probabilities have an invalid shape")
        if probabilities.shape[-1] != len(TAGS):
            raise ValueError("model probabilities have an invalid shape")
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("model probabilities must be finite")
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError("model probabilities must be between 0 and 1")
        if not np.allclose(
            probabilities.sum(axis=-1),
            1.0,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("model probabilities must sum to 1")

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
