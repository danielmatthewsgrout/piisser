from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

import numpy as np
import tensorflow as tf

from piisser_ml.artifacts import LoadedArtifact
from piisser_ml.bio import TAGS, decode_bio
from piisser_ml.domain import DetectedSpan
from piisser_ml.windows import Window, make_windows, merge_probabilities

_DEFAULT_MAX_INPUT_BYTES = 1_048_576
_WINDOW_SIZE = 512
_WINDOW_OVERLAP = 128
_BATCH_SIZE = 128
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

            windows = make_windows(
                len(text_copy),
                size=_WINDOW_SIZE,
                overlap=_WINDOW_OVERLAP,
            )
            window_probabilities = self._infer_windows(text_copy, windows)
            probabilities = merge_probabilities(
                windows,
                window_probabilities,
                len(text_copy),
            )
            self._validate_probabilities(probabilities)
            tag_ids = np.argmax(probabilities, axis=-1).astype(np.int32)
            spans = decode_bio(tag_ids, probabilities, self._threshold)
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
        text: bytearray,
        windows: tuple[Window, ...],
    ) -> tuple[np.ndarray, ...]:
        probabilities: list[np.ndarray] = []
        for batch_start in range(0, len(windows), _BATCH_SIZE):
            batch_windows = windows[batch_start : batch_start + _BATCH_SIZE]
            characters = np.zeros(
                (len(batch_windows), _WINDOW_SIZE),
                dtype=np.int32,
            )
            try:
                for row, window in enumerate(batch_windows):
                    length = window.end - window.start
                    source = np.frombuffer(
                        text,
                        dtype=np.uint8,
                        count=length,
                        offset=window.start,
                    )
                    characters[row, :length] = source
                    characters[row, :length] += 1

                outputs = self._artifact.signature(characters=characters)
                batch_probabilities = self._model_probabilities(
                    outputs,
                    len(batch_windows),
                )
                for row, window in enumerate(batch_windows):
                    length = window.end - window.start
                    probabilities.append(batch_probabilities[row, :length].copy())
            finally:
                characters.fill(0)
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
        expected_shape = (batch_size, _WINDOW_SIZE, len(TAGS))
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
        if probabilities.ndim != 2 and probabilities.ndim != 3:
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
