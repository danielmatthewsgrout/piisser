from __future__ import annotations

import hashlib
import threading
import time
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest

import piisser_ml.inference as inference_module
from piisser_ml.artifacts import LoadedArtifact
from piisser_ml.bio import TAG_TO_ID, TAGS
from piisser_ml.domain import (
    ENTITY_SUBTYPES,
    ArtifactManifest,
    DetectedSpan,
    LabeledSpan,
)
from piisser_ml.inference import InferenceEngine
from piisser_ml.tokenization import (
    WindowedTokens,
    build_token_windows,
    create_tokenizer,
    pretokenize_ascii,
)

LOCAL_VOCABULARY = (
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "a",
    "meet",
    "ada",
    "love",
    "##lace",
    "o'neill",
    "##-smith",
    "at",
    "12",
    "king",
    "##-fisher",
    "road",
    ".",
    ",",
    "~",
)
VOCABULARY_BYTES = ("\n".join(LOCAL_VOCABULARY) + "\n").encode()
VOCABULARY_SHA256 = hashlib.sha256(VOCABULARY_BYTES).hexdigest()
Responder = Callable[[np.ndarray, np.ndarray, np.ndarray], object]


class OnePieceTokenizer:
    pad_token_id = 0
    cls_token_id = 2
    sep_token_id = 3
    split = False

    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.batch_sizes: list[int] = []

    def __call__(self, values):
        self.batch_sizes.append(int(values.shape[0]))
        if self.failure is not None:
            raise self.failure
        return [[5] for _ in range(values.shape[0])]


class TwoPieceTokenizer(OnePieceTokenizer):
    def __call__(self, values):
        self.batch_sizes.append(int(values.shape[0]))
        return [[5, 6] for _ in range(values.shape[0])]


class FakeSignature:
    def __init__(
        self,
        prepared: tuple[np.ndarray, ...] | None = None,
        responder: Responder | None = None,
    ) -> None:
        self.prepared = prepared
        self.responder = responder
        self.cursor = 0
        self.inputs: list[dict[str, np.ndarray]] = []
        self.snapshots: list[dict[str, np.ndarray]] = []

    def __call__(
        self,
        *,
        token_ids: np.ndarray,
        segment_ids: np.ndarray,
        padding_mask: np.ndarray,
    ) -> object:
        inputs = {
            "token_ids": token_ids,
            "segment_ids": segment_ids,
            "padding_mask": padding_mask,
        }
        self.inputs.append(inputs)
        self.snapshots.append({name: value.copy() for name, value in inputs.items()})
        if self.responder is not None:
            return self.responder(token_ids, segment_ids, padding_mask)
        if self.prepared is None:
            tag_ids = np.zeros((token_ids.shape[0], 128), dtype=np.int32)
            return {"logits": _strong_logits(tag_ids)}

        end = self.cursor + token_ids.shape[0]
        logits = np.stack(self.prepared[self.cursor : end])
        self.cursor = end
        return {"logits": logits}


def _manifest() -> ArtifactManifest:
    return ArtifactManifest(
        schema_version=3,
        preset="bert_small_en_uncased",
        sequence_length=128,
        token_overlap=32,
        vocabulary_sha256=VOCABULARY_SHA256,
        tags=TAGS,
        training_seed=20260802,
    )


def _artifact(signature: FakeSignature, tokenizer=None) -> LoadedArtifact:
    if tokenizer is None:
        tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    return LoadedArtifact(
        manifest=_manifest(),
        signature=signature,
        tokenizer=tokenizer,
    )


def _strong_logits(tag_ids: np.ndarray) -> np.ndarray:
    logits = np.full((*tag_ids.shape, len(TAGS)), -100.0, dtype=np.float32)
    rows = np.indices(tag_ids.shape)
    logits[*rows, tag_ids] = 100.0
    return logits


def _set_confidence(logits: np.ndarray, row: int, tag_id: int, value: float) -> None:
    logits[row] = np.log((1.0 - value) / (len(TAGS) - 1))
    logits[row, tag_id] = np.log(value)


def _internal_traceback_text(error: BaseException) -> str:
    values: list[str] = []
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        module_name = str(frame.f_globals.get("__name__", ""))
        if module_name.startswith("piisser_ml"):
            values.extend(repr(value) for value in frame.f_locals.values())
        traceback = traceback.tb_next
    return "\n".join(values)


def _prepared_logits(
    text: bytes,
    spans: tuple[LabeledSpan, ...],
) -> tuple[object, WindowedTokens, tuple[np.ndarray, ...]]:
    tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    encoded = build_token_windows(text.decode("ascii"), tokenizer)
    global_tags = np.zeros(len(encoded.original_tokens), dtype=np.int32)
    for span in spans:
        token_indexes = [
            index
            for index, token in enumerate(encoded.original_tokens)
            if span.start <= token.start and token.end <= span.end
        ]
        assert token_indexes
        prefix = span.sub_type.upper()
        global_tags[token_indexes[0]] = TAG_TO_ID[f"B-{prefix}"]
        global_tags[token_indexes[1:]] = TAG_TO_ID[f"I-{prefix}"]

    prepared = []
    for window in encoded.windows:
        window_tags = np.zeros(128, dtype=np.int32)
        for mapping in window.first_subwords:
            window_tags[mapping.token_position] = global_tags[
                mapping.global_token_index
            ]
        prepared.append(_strong_logits(window_tags))
    return tokenizer, encoded, tuple(prepared)


def test_detect_preserves_punctuation_apostrophe_and_hyphen_offsets() -> None:
    text = b"Meet O'Neill-Smith, at 12 King-Fisher Road."
    spans = (
        LabeledSpan("person", 5, 18),
        LabeledSpan("address", 23, 42),
    )
    tokenizer, _, prepared = _prepared_logits(text, spans)
    engine = InferenceEngine(
        _artifact(FakeSignature(prepared), tokenizer),
        0.80,
    )

    assert engine.detect(text) == (
        DetectedSpan("person", 5, 18, pytest.approx(1.0)),
        DetectedSpan("address", 23, 42, pytest.approx(1.0)),
    )


def test_detect_decodes_one_entity_across_token_window_boundary() -> None:
    text = " ".join("a" for _ in range(150)).encode()
    tokens = pretokenize_ascii(text.decode())
    span = LabeledSpan("address", tokens[120].start, tokens[130].end)
    tokenizer, encoded, prepared = _prepared_logits(text, (span,))
    assert len(encoded.windows) == 2
    engine = InferenceEngine(
        _artifact(FakeSignature(prepared), tokenizer),
        0.80,
    )

    assert engine.detect(text) == (
        DetectedSpan("address", span.start, span.end, pytest.approx(1.0)),
    )


def test_detect_averages_repeated_original_token_probabilities() -> None:
    text = " ".join("a" for _ in range(150)).encode()
    tokens = pretokenize_ascii(text.decode())
    span = LabeledSpan("person", tokens[100].start, tokens[100].end)
    tokenizer, encoded, raw_prepared = _prepared_logits(text, (span,))
    prepared = list(raw_prepared)
    confidences = (0.90, 0.72)
    for window_index, window in enumerate(encoded.windows):
        mapping = next(
            item for item in window.first_subwords if item.global_token_index == 100
        )
        _set_confidence(
            prepared[window_index],
            mapping.token_position,
            TAG_TO_ID["B-PERSON"],
            confidences[window_index],
        )
    engine = InferenceEngine(
        _artifact(FakeSignature(tuple(prepared)), tokenizer),
        0.80,
    )

    detected = engine.detect(text)

    assert len(detected) == 1
    assert (detected[0].start, detected[0].end) == (span.start, span.end)
    assert detected[0].confidence == pytest.approx(0.81)


def test_detect_returns_spans_in_deterministic_order() -> None:
    text = b"Meet Ada at 12 Road."
    spans = (
        LabeledSpan("person", 5, 8),
        LabeledSpan("address", 12, 19),
    )
    tokenizer, _, prepared = _prepared_logits(text, spans)
    engine = InferenceEngine(
        _artifact(FakeSignature(prepared), tokenizer),
        0.80,
    )

    assert engine.detect(text) == (
        DetectedSpan("person", 5, 8, pytest.approx(1.0)),
        DetectedSpan("address", 12, 19, pytest.approx(1.0)),
    )


def test_detect_filters_span_below_threshold() -> None:
    text = b"Ada"
    span = LabeledSpan("person", 0, 3)
    tokenizer, encoded, raw_prepared = _prepared_logits(text, (span,))
    prepared = list(raw_prepared)
    mapping = encoded.windows[0].first_subwords[0]
    _set_confidence(
        prepared[0],
        mapping.token_position,
        TAG_TO_ID["B-PERSON"],
        0.79,
    )
    engine = InferenceEngine(
        _artifact(FakeSignature(tuple(prepared)), tokenizer),
        0.80,
    )

    assert engine.detect(text) == ()


@pytest.mark.parametrize("text", (b"", b" \t\r\n"))
def test_detect_returns_empty_without_calling_model(text: bytes) -> None:
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature), 0.80)

    assert engine.detect(text) == ()
    assert signature.inputs == []


def test_detect_uses_all_three_inputs_and_clears_them() -> None:
    signature = FakeSignature()
    tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    engine = InferenceEngine(_artifact(signature, tokenizer), 0.80)

    assert engine.detect(b"\t A~") == ()

    snapshot = signature.snapshots[0]
    assert set(snapshot) == {"token_ids", "segment_ids", "padding_mask"}
    assert all(value.dtype == np.int32 for value in snapshot.values())
    assert all(value.shape == (1, 128) for value in snapshot.values())
    assert snapshot["token_ids"][0, :4].tolist() == [
        tokenizer.cls_token_id,
        LOCAL_VOCABULARY.index("a"),
        LOCAL_VOCABULARY.index("~"),
        tokenizer.sep_token_id,
    ]
    assert snapshot["padding_mask"][0, :4].tolist() == [1, 1, 1, 1]
    assert np.count_nonzero(snapshot["padding_mask"][0, 4:]) == 0
    assert np.count_nonzero(snapshot["segment_ids"]) == 0
    assert all(
        np.count_nonzero(value) == 0
        for inputs in signature.inputs
        for value in inputs.values()
    )


def test_detect_uses_model_batches_of_at_most_32() -> None:
    text = " ".join("a" for _ in range(3_200)).encode()
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature), 0.80)

    assert engine.detect(text) == ()

    batch_sizes = [snapshot["token_ids"].shape[0] for snapshot in signature.snapshots]
    assert len(batch_sizes) > 1
    assert max(batch_sizes) == 32
    assert all(size <= 32 for size in batch_sizes)
    assert all(
        np.count_nonzero(value) == 0
        for inputs in signature.inputs
        for value in inputs.values()
    )


def test_detect_does_not_call_materialized_window_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object, **__: object) -> WindowedTokens:
        raise AssertionError("production inference must stream windows")

    monkeypatch.setattr(
        inference_module,
        "build_token_windows",
        fail,
        raising=False,
    )
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    assert engine.detect(b"Ada") == ()


def test_preflight_enforces_unique_wordpiece_budget() -> None:
    preflight = inference_module._preflight_wordpieces
    tokenizer = OnePieceTokenizer()

    assert preflight(bytearray(b"...."), tokenizer, 4) == 4
    with pytest.raises(
        inference_module.InputComplexityError,
        match="complexity",
    ):
        preflight(bytearray(b"....."), tokenizer, 4)


def test_operational_limits_are_fixed() -> None:
    assert inference_module._MAX_PRETOKENS == 24_000
    assert inference_module._MAX_UNIQUE_WORDPIECES == 24_000
    assert inference_module._MAX_MODEL_WINDOWS == 256
    assert inference_module._MAX_ENTITIES == 1_000
    assert inference_module._SUPPORTED_SUBTYPES == frozenset(ENTITY_SUBTYPES)


def test_pretoken_limit_rejects_before_tokenizer_or_model() -> None:
    tokenizer = OnePieceTokenizer()
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature, tokenizer), 0.80)

    with pytest.raises(inference_module.InputComplexityError) as raised:
        engine.detect(b"." * 24_001)

    assert tokenizer.batch_sizes == []
    assert signature.inputs == []
    assert raised.value.__context__ is None


def test_wordpiece_limit_rejects_before_model() -> None:
    tokenizer = TwoPieceTokenizer()
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature, tokenizer), 0.80)

    with pytest.raises(inference_module.InputComplexityError):
        engine.detect(b"." * 12_001)

    assert tokenizer.batch_sizes
    assert max(tokenizer.batch_sizes) <= 256
    assert signature.inputs == []


def test_maximum_accepted_workload_uses_eight_model_calls() -> None:
    tokenizer = OnePieceTokenizer()
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature, tokenizer), 0.80)

    assert engine.detect(b"." * 24_000) == ()

    batch_sizes = [snapshot["token_ids"].shape[0] for snapshot in signature.snapshots]
    assert sum(batch_sizes) == 255
    assert len(batch_sizes) == 8
    assert max(batch_sizes) == 32
    assert tokenizer.batch_sizes
    assert max(tokenizer.batch_sizes) <= 256


def test_model_window_limit_rejects_before_next_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference_module, "_MAX_MODEL_WINDOWS", 64)
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature, OnePieceTokenizer()), 0.80)

    with pytest.raises(inference_module.InputComplexityError):
        engine.detect(b"." * 6_200)

    assert len(signature.snapshots) == 2
    assert sum(snapshot["token_ids"].shape[0] for snapshot in signature.snapshots) == 64


def test_exact_boundary_punctuation_rejected_with_bounded_memory() -> None:
    tokenizer = OnePieceTokenizer()
    signature = FakeSignature()
    engine = InferenceEngine(_artifact(signature, tokenizer), 0.80)
    text = b"." * 1_048_576
    error_type = inference_module.InputComplexityError

    tracemalloc.start()
    try:
        with pytest.raises(error_type) as raised:
            engine.detect(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 32 * 1_048_576
    assert signature.inputs == []
    assert tokenizer.batch_sizes == []
    assert raised.value.__context__ is None
    assert "." * 64 not in _internal_traceback_text(raised.value)


def test_tokenizer_failure_raises_sanitized_exception_without_plaintext() -> None:
    marker = b"PRIVATE Ada"
    tokenizer = OnePieceTokenizer(RuntimeError("tokenizer failed"))
    engine = InferenceEngine(_artifact(FakeSignature(), tokenizer), 0.80)
    error_type = inference_module.InferenceExecutionError

    with pytest.raises(error_type, match="inference failed") as raised:
        engine.detect(marker)

    assert raised.value.__context__ is None
    internal_text = _internal_traceback_text(raised.value)
    assert "PRIVATE" not in internal_text
    assert "Ada" not in internal_text


def test_model_failure_raises_sanitized_exception_without_plaintext() -> None:
    marker = b"PRIVATE Ada"

    def fail(*_: np.ndarray) -> object:
        raise RuntimeError("model failed")

    engine = InferenceEngine(_artifact(FakeSignature(responder=fail)), 0.80)
    error_type = inference_module.InferenceExecutionError

    with pytest.raises(error_type, match="inference failed") as raised:
        engine.detect(marker)

    assert raised.value.__context__ is None
    internal_text = _internal_traceback_text(raised.value)
    assert "PRIVATE" not in internal_text
    assert "Ada" not in internal_text


def test_entity_limit_aborts_with_sanitized_output_complexity() -> None:
    def all_entities(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        tag_ids = np.full(token_ids.shape, TAG_TO_ID["B-PERSON"], dtype=np.int32)
        return {"logits": _strong_logits(tag_ids)}

    marker = b"PRIVATE " + b"." * 1_001
    signature = FakeSignature(responder=all_entities)
    engine = InferenceEngine(_artifact(signature, OnePieceTokenizer()), 0.80)

    with pytest.raises(inference_module.OutputComplexityError) as raised:
        engine.detect(marker)

    assert raised.value.__context__ is None
    internal_text = _internal_traceback_text(raised.value)
    assert "PRIVATE" not in internal_text
    assert "." * 64 not in internal_text
    assert len(signature.snapshots) == 1


def test_concurrent_inference_fails_fast_and_releases_after_success() -> None:
    started = threading.Event()
    release = threading.Event()
    call_lock = threading.Lock()
    call_count = 0

    def block_first(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        nonlocal call_count
        with call_lock:
            call_count += 1
            current_call = call_count
        if current_call == 1:
            started.set()
            release.wait(5.0)
        tag_ids = np.zeros(token_ids.shape, dtype=np.int32)
        return {"logits": _strong_logits(tag_ids)}

    engine = InferenceEngine(
        _artifact(FakeSignature(responder=block_first)),
        0.80,
    )
    first_results: list[tuple[DetectedSpan, ...]] = []
    first_errors: list[BaseException] = []

    def run_first() -> None:
        try:
            first_results.append(engine.detect(b"Ada"))
        except (RuntimeError, TypeError, ValueError) as error:
            first_errors.append(error)

    worker = threading.Thread(target=run_first)
    worker.start()
    assert started.wait(2.0)
    started_at = time.monotonic()
    try:
        with pytest.raises(inference_module.InferenceBusyError) as raised:
            engine.detect(b"PRIVATE Ada")
        assert time.monotonic() - started_at < 0.25
        assert raised.value.__context__ is None
        internal_text = _internal_traceback_text(raised.value)
        assert "PRIVATE" not in internal_text
        assert "Ada" not in internal_text
    finally:
        release.set()
        worker.join(5.0)

    assert not worker.is_alive()
    assert first_errors == []
    assert first_results == [()]
    assert engine.detect(b"Ada") == ()


def test_reserved_detect_uses_existing_inference_slot() -> None:
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    assert engine.try_acquire() is True
    try:
        assert engine.detect_reserved(b"Ada") == ()
    finally:
        engine.release()


def test_inference_slot_releases_after_failure() -> None:
    call_count = 0

    def fail_once(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("model failed")
        tag_ids = np.zeros(token_ids.shape, dtype=np.int32)
        return {"logits": _strong_logits(tag_ids)}

    engine = InferenceEngine(
        _artifact(FakeSignature(responder=fail_once)),
        0.80,
    )

    with pytest.raises(inference_module.InferenceExecutionError):
        engine.detect(b"Ada")

    assert engine.detect(b"Ada") == ()


def test_inference_engine_has_no_dead_probability_wrapper() -> None:
    assert not hasattr(InferenceEngine, "_validate_probabilities")


def test_detect_accepts_exact_supported_ascii_set() -> None:
    text = b"\t\n\r" + bytes(range(0x20, 0x7F))
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    assert engine.detect(text) == ()


@pytest.mark.parametrize(
    "text",
    (b"\x00", b"\x0b", b"\x0c", b"\x1f", b"\x7f", b"\x80", b"\xff"),
)
def test_detect_rejects_unsupported_ascii_bytes(text: bytes) -> None:
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    with pytest.raises(ValueError, match="ASCII"):
        engine.detect(text)


def test_detect_rejects_input_above_one_mibibyte() -> None:
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    with pytest.raises(ValueError, match="1 MiB"):
        engine.detect(b"a" * (1_048_576 + 1))


def test_detect_rejects_non_bytes_input() -> None:
    engine = InferenceEngine(_artifact(FakeSignature()), 0.80)

    with pytest.raises(TypeError, match="bytes"):
        engine.detect("Ada")


def test_detect_rejects_missing_model_logits() -> None:
    with pytest.raises(ValueError, match="logits"):
        InferenceEngine._model_probabilities({}, 1)


def test_detect_rejects_model_output_with_wrong_shape() -> None:
    def wrong_shape(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        return {
            "logits": np.zeros(
                (token_ids.shape[0], 127, len(TAGS)),
                dtype=np.float32,
            )
        }

    with pytest.raises(ValueError, match="shape"):
        InferenceEngine._model_probabilities(
            wrong_shape(
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
            ),
            1,
        )


def test_detect_rejects_model_output_with_wrong_dtype() -> None:
    def wrong_dtype(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        return {
            "logits": np.zeros(
                (token_ids.shape[0], 128, len(TAGS)),
                dtype=np.float64,
            )
        }

    with pytest.raises(ValueError, match="float32"):
        InferenceEngine._model_probabilities(
            wrong_dtype(
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
            ),
            1,
        )


def test_detect_rejects_unconvertible_model_logits() -> None:
    class BrokenArray:
        def __array__(
            self,
            dtype: np.dtype | None = None,
            copy: bool | None = None,
        ) -> np.ndarray:
            raise TypeError("cannot convert")

    with pytest.raises(ValueError, match="malformed"):
        InferenceEngine._model_probabilities({"logits": BrokenArray()}, 1)


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_detect_rejects_non_finite_model_output(value: float) -> None:
    def non_finite(
        token_ids: np.ndarray,
        _: np.ndarray,
        __: np.ndarray,
    ) -> object:
        logits = np.zeros(
            (token_ids.shape[0], 128, len(TAGS)),
            dtype=np.float32,
        )
        logits[0, 0, 0] = value
        return {"logits": logits}

    with pytest.raises(ValueError, match="finite"):
        InferenceEngine._model_probabilities(
            non_finite(
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
                np.zeros((1, 128), dtype=np.int32),
            ),
            1,
        )


def test_detect_rejects_invalid_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class InvalidProbabilities:
        def numpy(self) -> np.ndarray:
            values = np.zeros((1, 128, len(TAGS)), dtype=np.float32)
            values[..., 0] = 2.0
            values[..., 1] = -1.0
            return values

    monkeypatch.setattr(
        inference_module.tf.nn,
        "softmax",
        lambda *_args, **_kwargs: InvalidProbabilities(),
    )
    with pytest.raises(ValueError, match="between 0 and 1"):
        InferenceEngine._model_probabilities(
            {"logits": np.zeros((1, 128, len(TAGS)), dtype=np.float32)},
            1,
        )


@pytest.mark.parametrize(
    "span",
    (
        DetectedSpan("person", -1, 2, 0.90),
        DetectedSpan("person", 0, 4, 0.90),
        DetectedSpan("person", 1, 1, 0.90),
        DetectedSpan("person", 0, 2, float("nan")),
        DetectedSpan("person", 0, 2, 1.01),
    ),
)
def test_detect_rejects_invalid_decoded_span(
    span: DetectedSpan,
) -> None:
    with pytest.raises(ValueError, match="decoded span"):
        InferenceEngine._validate_spans((span,), 3)


def test_detect_clears_request_and_all_inputs_when_model_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copies: list[bytearray] = []

    class TrackingBytearray(bytearray):
        def __init__(self, source: bytes) -> None:
            super().__init__(source)
            copies.append(self)

    def fail(*_: np.ndarray) -> object:
        raise RuntimeError("model failed")

    monkeypatch.setattr(
        inference_module,
        "bytearray",
        TrackingBytearray,
        raising=False,
    )
    signature = FakeSignature(responder=fail)
    engine = InferenceEngine(_artifact(signature), 0.80)

    with pytest.raises(
        inference_module.InferenceExecutionError,
        match="inference failed",
    ):
        engine.detect(b"Ada")

    assert all(
        np.count_nonzero(value) == 0
        for inputs in signature.inputs
        for value in inputs.values()
    )
    assert copies == [bytes(3)]


@pytest.mark.parametrize(
    "threshold",
    (-0.01, 1.01, float("nan"), float("inf")),
)
def test_inference_engine_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        InferenceEngine(_artifact(FakeSignature()), threshold)
