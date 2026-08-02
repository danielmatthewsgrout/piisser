# PiiSSER ML subsystem implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic TensorFlow training pipeline and a private in-memory inference service for person and address spans.

**Architecture:** A Python package owns synthetic generation, BIO encoding, model construction, artifact validation, windowed inference, and a loopback-only ASGI service. Training examples stay in memory. The checked-in release artifact contains only the model, manifest, metrics, vocabulary, and model card.

**Tech stack:** Python 3.13, TensorFlow `<2.21` (locked at 2.20.x) with CPU execution, KerasHub, NumPy, Starlette, Uvicorn, pytest, Ruff, and uv.

> **Architecture amendment (shipped):** The original char-level BiLSTM /
> 512-byte window design in the task steps below failed synthetic release gates.
> The released model is a fine-tuned BERT Small (`bert_small_en_uncased`) token
> classifier with `schema_version: 2`, 128-token windows, 32-token overlap, and an
> offline vocabulary. Treat the approved design
> (`docs/superpowers/specs/2026-08-02-piisser-platform-design.md`) and the checked-in
> `ml/artifacts/` as authoritative for the shipped architecture.

## Global constraints

- Accept horizontal tab, line feed, carriage return, and bytes `0x20` through `0x7e`.
- Limit inference bodies to 1 MiB by default.
- Use 128-token windows with 32-token overlap for the shipped BERT Small artifact (historical task text below may still show the superseded 512/128 char windows).
- Emit only `person` and `address` spans.
- Apply a default confidence threshold of 0.80.
- Never log, cache, or write inference content.
- Generate training, validation, and test examples in memory from separate pools and template partitions.
- Require macro precision 0.90, macro recall 0.85, macro F1 0.88, and per-entity precision and recall 0.80 on the synthetic holdout.
- Keep imports at module scope.
- Do not add explanatory code comments unless the code cannot be understood without one.
- Do not create git commits unless the user separately requests them.

## File map

```text
ml/
  .python-version                        Python runtime pin
  README.md                              ML package commands and artifact notes
  pyproject.toml                         Package metadata, dependencies, and commands
  uv.lock                                Resolved dependency lock
  src/piisser_ml/__init__.py             Package version
  src/piisser_ml/domain.py               Span, example, prediction, and manifest types
  src/piisser_ml/settings.py             Strict environment settings
  src/piisser_ml/bio.py                  BIO encoding, repair, and decoding
  src/piisser_ml/windows.py              Window creation and probability merging
  src/piisser_ml/synthetic.py            Split-safe synthetic example generation
  src/piisser_ml/model.py                Keras model construction and export
  src/piisser_ml/metrics.py              Exact-span metrics and release gate
  src/piisser_ml/artifacts.py            Manifest and SavedModel loading
  src/piisser_ml/training.py             Deterministic training command
  src/piisser_ml/inference.py            Windowed inference engine
  src/piisser_ml/app.py                  Loopback ASGI application and process entry point
  tests/test_bio.py                      BIO behavior
  tests/test_windows.py                  Chunking behavior
  tests/test_synthetic.py                Generator and split isolation
  tests/test_model.py                    Model shape and export smoke tests
  tests/test_metrics.py                  Metric calculations and thresholds
  tests/test_artifacts.py                Artifact validation
  tests/test_inference.py                Span inference behavior
  tests/test_app.py                      HTTP limits, health, and content safety
  artifacts/model/                       Checked-in SavedModel
  artifacts/manifest.json                Artifact contract
  artifacts/metrics.json                 Synthetic holdout results
  artifacts/model-card.md                Scope, metrics, and limitations
```

---

### Task 1: Create the Python package and domain contracts

**Files:**
- Create: `ml/.python-version`
- Create: `ml/README.md`
- Create: `ml/pyproject.toml`
- Create: `ml/uv.lock`
- Create: `ml/src/piisser_ml/__init__.py`
- Create: `ml/src/piisser_ml/domain.py`
- Create: `ml/src/piisser_ml/settings.py`
- Create: `ml/tests/test_settings.py`

**Interfaces:**
- Produces: `LabeledSpan`, `DetectedSpan`, `Example`, `ArtifactManifest`, and `Settings`.
- `Settings.from_env(environ: Mapping[str, str]) -> Settings` is the only environment parser.

- [ ] **Step 1: Create the package with current compatible dependencies**

Run:

```bash
brew install uv
uv python install 3.13
mkdir -p ml
cd ml
uv init --package --name piisser-ml --python 3.13
mkdir -p tests
uv add tensorflow numpy starlette uvicorn
uv add --dev pytest httpx ruff
```

Expected: `pyproject.toml` and `uv.lock` resolve under Python 3.13.

- [ ] **Step 2: Write failing settings and domain tests**

Create `ml/tests/test_settings.py`:

```python
import pytest

from piisser_ml.domain import ArtifactManifest, LabeledSpan
from piisser_ml.settings import Settings


def test_settings_use_secure_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.host == "127.0.0.1"
    assert settings.port == 8091
    assert settings.max_input_bytes == 1_048_576
    assert settings.confidence_threshold == 0.80


def test_settings_reject_public_binding() -> None:
    with pytest.raises(ValueError, match="loopback"):
        Settings.from_env({"PIISSER_ML_HOST": "0.0.0.0"})


def test_domain_types_are_immutable() -> None:
    span = LabeledSpan(sub_type="person", start=0, end=4)
    with pytest.raises(AttributeError):
        span.start = 1


def test_manifest_rejects_unknown_schema() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        ArtifactManifest(
            schema_version=2,
            window_size=512,
            overlap=128,
            vocabulary_sha256="a" * 64,
            tags=("O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS"),
            training_seed=20260802,
        )
```

- [ ] **Step 3: Run the tests and verify the expected failure**

Run: `cd ml && uv run pytest tests/test_settings.py -q`

Expected: FAIL because `piisser_ml.domain` and `piisser_ml.settings` do not exist.

- [ ] **Step 4: Implement immutable contracts and strict settings**

Create `ml/src/piisser_ml/domain.py` with frozen, slotted dataclasses:

```python
from dataclasses import dataclass
from typing import Literal

EntitySubtype = Literal["person", "address"]


@dataclass(frozen=True, slots=True)
class LabeledSpan:
    sub_type: EntitySubtype
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("span must be non-empty and ordered")


@dataclass(frozen=True, slots=True)
class DetectedSpan:
    sub_type: EntitySubtype
    start: int
    end: int
    confidence: float


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    spans: tuple[LabeledSpan, ...]


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    schema_version: int
    window_size: int
    overlap: int
    vocabulary_sha256: str
    tags: tuple[str, ...]
    training_seed: int

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1")
```

Create `ml/src/piisser_ml/settings.py`:

```python
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Mapping


@dataclass(frozen=True, slots=True)
class Settings:
    host: str
    port: int
    max_input_bytes: int
    confidence_threshold: float
    artifact_dir: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "Settings":
        host = environ.get("PIISSER_ML_HOST", "127.0.0.1")
        if not ip_address(host).is_loopback:
            raise ValueError("PIISSER_ML_HOST must be a loopback address")
        port = int(environ.get("PIISSER_ML_PORT", "8091"))
        max_input_bytes = int(environ.get("PIISSER_MAX_INPUT_BYTES", "1048576"))
        confidence_threshold = float(
            environ.get("PIISSER_MODEL_CONFIDENCE", "0.80")
        )
        if not 1 <= port <= 65535:
            raise ValueError("PIISSER_ML_PORT must be between 1 and 65535")
        if max_input_bytes <= 0:
            raise ValueError("PIISSER_MAX_INPUT_BYTES must be positive")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("PIISSER_MODEL_CONFIDENCE must be between 0 and 1")
        return cls(
            host=host,
            port=port,
            max_input_bytes=max_input_bytes,
            confidence_threshold=confidence_threshold,
            artifact_dir=environ.get(
                "PIISSER_MODEL_DIR", "artifacts"
            ),
        )
```

Set `__version__ = "0.1.0"` in `ml/src/piisser_ml/__init__.py`. Add pytest and Ruff configuration to `pyproject.toml`, including `src` on the package path and a `piisser-ml` script that points to `piisser_ml.app:main`.

- [ ] **Step 5: Run tests and static checks**

Run:

```bash
cd ml
uv run pytest tests/test_settings.py -q
uv run ruff check src tests
uv run ruff format --check src tests
```

Expected: all checks pass.

---

### Task 2: Implement BIO labels and overlapping windows

**Files:**
- Create: `ml/src/piisser_ml/bio.py`
- Create: `ml/src/piisser_ml/windows.py`
- Create: `ml/tests/test_bio.py`
- Create: `ml/tests/test_windows.py`

**Interfaces:**
- Consumes: `LabeledSpan` and `DetectedSpan` from Task 1.
- Produces: `encode_bio(text, spans) -> np.ndarray`.
- Produces: `decode_bio(tag_ids, probabilities, threshold) -> tuple[DetectedSpan, ...]`.
- Produces: `make_windows(length, size=512, overlap=128) -> tuple[Window, ...]`.
- Produces: `merge_probabilities(windows, values, text_length) -> np.ndarray`.

- [ ] **Step 1: Write failing BIO tests**

Create tests that assert:

```python
def test_bio_round_trip_uses_exact_offsets() -> None:
    text = "Meet Ada Lovelace at 12 Main Street."
    spans = (
        LabeledSpan("person", 5, 17),
        LabeledSpan("address", 21, 35),
    )
    tags = encode_bio(text, spans)
    probabilities = one_hot(tags, len(TAGS))
    assert decode_bio(tags, probabilities, 0.80) == (
        DetectedSpan("person", 5, 17, 1.0),
        DetectedSpan("address", 21, 35, 1.0),
    )


def test_decode_repairs_leading_inside_tag() -> None:
    tags = np.array([TAG_TO_ID["I-PERSON"], TAG_TO_ID["I-PERSON"]])
    probabilities = one_hot(tags, len(TAGS))
    assert decode_bio(tags, probabilities, 0.80) == (
        DetectedSpan("person", 0, 2, 1.0),
    )


def test_encode_rejects_overlapping_spans() -> None:
    with pytest.raises(ValueError, match="overlap"):
        encode_bio(
            "abcdef",
            (LabeledSpan("person", 0, 4), LabeledSpan("address", 3, 6)),
        )
```

- [ ] **Step 2: Write failing window tests**

Cover an empty input, a short input, a 513-byte input, complete coverage, 128-byte overlap, and averaging duplicated positions:

```python
def test_windows_cover_input_with_overlap() -> None:
    windows = make_windows(900, size=512, overlap=128)
    assert windows == (
        Window(start=0, end=512),
        Window(start=384, end=896),
        Window(start=768, end=900),
    )


def test_merge_probabilities_averages_overlap() -> None:
    windows = (Window(0, 3), Window(2, 5))
    values = (
        np.array([[1.0], [1.0], [1.0]]),
        np.array([[3.0], [3.0], [3.0]]),
    )
    assert merge_probabilities(windows, values, 5).ravel().tolist() == [
        1.0,
        1.0,
        2.0,
        3.0,
        3.0,
    ]
```

- [ ] **Step 3: Run tests and verify they fail**

Run: `cd ml && uv run pytest tests/test_bio.py tests/test_windows.py -q`

Expected: FAIL because the modules do not exist.

- [ ] **Step 4: Implement BIO conversion**

Use these constants in `bio.py`:

```python
TAGS = ("O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS")
TAG_TO_ID = {tag: index for index, tag in enumerate(TAGS)}
```

`encode_bio` must sort spans, reject overlaps and out-of-bounds ranges, fill `B-` at `start`, and fill `I-` through `end`. `decode_bio` must repair an `I-` tag after `O` or a different subtype by treating it as `B-`. Span confidence is the arithmetic mean of the selected tag probability across the span. Drop spans below the threshold.

- [ ] **Step 5: Implement windows and probability merging**

Create:

```python
@dataclass(frozen=True, slots=True)
class Window:
    start: int
    end: int


def make_windows(
    length: int, size: int = 512, overlap: int = 128
) -> tuple[Window, ...]:
    if length < 0 or size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("invalid window settings")
    if length == 0:
        return ()
    step = size - overlap
    windows = []
    start = 0
    while start < length:
        end = min(start + size, length)
        windows.append(Window(start, end))
        if end == length:
            break
        start += step
    return tuple(windows)
```

`merge_probabilities` must sum each window into a `float32` array, track a count for each position, divide by the count, and reject shape or coverage mismatches.

- [ ] **Step 6: Run focused and full checks**

Run:

```bash
cd ml
uv run pytest tests/test_bio.py tests/test_windows.py -q
uv run pytest -q
uv run ruff check src tests
```

Expected: all checks pass.

---

### Task 3: Build the split-safe synthetic generator

**Files:**
- Create: `ml/src/piisser_ml/synthetic.py`
- Create: `ml/tests/test_synthetic.py`

**Interfaces:**
- Consumes: `Example` and `LabeledSpan`.
- Produces: `generate_examples(split: Split, count: int, seed: int) -> tuple[Example, ...]`.
- Produces: `training_arrays(examples) -> tuple[np.ndarray, np.ndarray, np.ndarray]`.

- [ ] **Step 1: Write failing generator tests**

Test deterministic output, ASCII-only text, valid non-overlapping spans, maximum 512-byte examples, all labels represented, hard negatives without spans, and disjoint split values:

```python
def test_generation_is_reproducible() -> None:
    first = generate_examples("train", 20, 20260802)
    second = generate_examples("train", 20, 20260802)
    assert first == second


def test_splits_do_not_share_entity_values() -> None:
    train = entity_values(generate_examples("train", 200, 1))
    validation = entity_values(generate_examples("validation", 100, 2))
    test = entity_values(generate_examples("test", 100, 3))
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_generated_text_is_supported_ascii() -> None:
    for example in generate_examples("train", 200, 4):
        assert len(example.text) <= 512
        assert all(
            character in "\t\n\r" or 0x20 <= ord(character) <= 0x7E
            for character in example.text
        )
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd ml && uv run pytest tests/test_synthetic.py -q`

Expected: FAIL because `piisser_ml.synthetic` does not exist.

- [ ] **Step 3: Implement deterministic pools and templates**

Define separate person and address pools for `train`, `validation`, and `test`. Use at least 30 names and 30 addresses per split. Use separate template tuples per split, including:

```python
TRAIN_TEMPLATES = (
    "Please contact {person}.",
    "Send the package to {address}.",
    "{person} moved to {address}.",
    "Attendee: {person}\nDelivery: {address}",
)

VALIDATION_TEMPLATES = (
    "The booking belongs to {person}.",
    "Our destination is {address}.",
    "Recipient {person}; location {address}.",
)

TEST_TEMPLATES = (
    "Record holder {person}.",
    "Use this postal address: {address}.",
    "{person} can be reached by post at {address}.",
)
```

Add hard negatives such as `"Main Street is closed."`, `"The address field is empty."`, `"Person count: 12."`, and `"Ada is a programming language."` with no spans. Build spans while substituting values instead of searching the finished string.

- [ ] **Step 4: Implement fixed-width arrays**

Encode characters as `ord(character) + 1`, reserve 0 for padding, pad to 512, use `encode_bio` for labels, and return a float sample-weight array with 1 for real characters and 0 for padding.

- [ ] **Step 5: Run tests and checks**

Run:

```bash
cd ml
uv run pytest tests/test_synthetic.py -q
uv run pytest -q
uv run ruff check src tests
```

Expected: all checks pass.

---

### Task 4: Train, evaluate, and export the TensorFlow model

**Files:**
- Create: `ml/src/piisser_ml/model.py`
- Create: `ml/src/piisser_ml/metrics.py`
- Create: `ml/src/piisser_ml/training.py`
- Create: `ml/src/piisser_ml/artifacts.py`
- Create: `ml/tests/test_model.py`
- Create: `ml/tests/test_metrics.py`
- Create: `ml/tests/test_artifacts.py`

**Interfaces:**
- Consumes: arrays and domain types from Tasks 1 through 3.
- Produces: `build_model() -> keras.Model`.
- Produces: `calculate_metrics(expected, actual) -> Metrics`.
- Produces: `gate_metrics(metrics) -> None`.
- Produces: `train_and_export(output_dir: Path, seed: int) -> ArtifactManifest`.
- Produces: `load_artifact(path: Path) -> LoadedArtifact`.

- [ ] **Step 1: Write failing model and metric tests**

Assert model input shape `(None, 512)`, output shape `(None, 512, 5)`, padding mask weights, exact-span metric values, each release threshold, strict manifest JSON, and SavedModel signature names.

```python
def test_model_has_expected_shapes() -> None:
    model = build_model()
    assert model.input_shape == (None, 512)
    assert model.output_shape == (None, 512, 5)


def test_metric_gate_rejects_low_recall() -> None:
    metrics = Metrics(
        macro_precision=0.95,
        macro_recall=0.84,
        macro_f1=0.89,
        by_subtype={
            "person": EntityMetrics(0.95, 0.84, 0.89),
            "address": EntityMetrics(0.95, 0.84, 0.89),
        },
    )
    with pytest.raises(ValueError, match="macro recall"):
        gate_metrics(metrics)
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
cd ml
uv run pytest tests/test_model.py tests/test_metrics.py tests/test_artifacts.py -q
```

Expected: FAIL because model, metrics, training, and artifact modules do not exist.

- [ ] **Step 3: Implement the model**

Build this Keras graph in `model.py`:

```python
def build_model() -> keras.Model:
    characters = keras.Input(
        shape=(512,), dtype="int32", name="characters"
    )
    embedded = keras.layers.Embedding(
        input_dim=129,
        output_dim=24,
        mask_zero=True,
        name="character_embedding",
    )(characters)
    encoded = keras.layers.Bidirectional(
        keras.layers.LSTM(32, return_sequences=True),
        name="context",
    )(embedded)
    logits = keras.layers.Dense(len(TAGS), name="logits")(encoded)
    model = keras.Model(characters, logits)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model
```

- [ ] **Step 4: Implement exact-span metrics and the release gate**

Count a true positive only when subtype, start, and end all match. Calculate precision, recall, and F1 for each subtype and macro-average the two subtypes. `gate_metrics` must raise a distinct error for every failed aggregate or per-subtype threshold.

- [ ] **Step 5: Implement deterministic training and export**

`train_and_export` must:

1. Set Python, NumPy, and TensorFlow seeds.
2. enable TensorFlow deterministic operations;
3. generate 2,000 training, 400 validation, and 400 test examples;
4. train for at most 8 epochs with early stopping on validation loss;
5. decode test predictions with the 0.80 threshold;
6. calculate and gate exact-span metrics;
7. export a SavedModel with a `serve` signature accepting `characters`;
8. atomically write `manifest.json`, `metrics.json`, and `model-card.md` after the gate passes.

Use a temporary directory beside the destination, rename it only after all outputs validate, and never write generated example text.

- [ ] **Step 6: Implement strict artifact loading**

`load_artifact` must reject unknown manifest fields, schema versions other than 1, window settings other than 512 and 128, a tag tuple different from `TAGS`, a vocabulary checksum mismatch, or a missing `serve` signature. Return the callable signature and manifest in a frozen `LoadedArtifact`.

- [ ] **Step 7: Run tests**

Run:

```bash
cd ml
uv run pytest tests/test_model.py tests/test_metrics.py tests/test_artifacts.py -q
uv run pytest -q
uv run ruff check src tests
```

Expected: all tests pass. The model smoke tests use a tiny in-memory batch and do not create a release artifact.

---

### Task 5: Implement windowed inference

**Files:**
- Create: `ml/src/piisser_ml/inference.py`
- Create: `ml/tests/test_inference.py`

**Interfaces:**
- Consumes: `LoadedArtifact`, `make_windows`, `merge_probabilities`, and `decode_bio`.
- Produces: `InferenceEngine.detect(text: bytes) -> tuple[DetectedSpan, ...]`.

- [ ] **Step 1: Write failing inference tests**

Use a deterministic callable that returns prepared logits. Verify exact byte offsets, cross-window entities, sorted output, threshold filtering, empty input, unsupported bytes, and a model output with the wrong shape.

```python
def test_detect_preserves_byte_offsets() -> None:
    engine = InferenceEngine(FakeArtifact.for_person(5, 17), 0.80)
    assert engine.detect(b"Meet Ada Lovelace today") == (
        DetectedSpan("person", 5, 17, 1.0),
    )


def test_detect_rejects_non_ascii() -> None:
    engine = InferenceEngine(FakeArtifact.outside_only(), 0.80)
    with pytest.raises(ValueError, match="ASCII"):
        engine.detect("Jos\u00e9".encode())
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd ml && uv run pytest tests/test_inference.py -q`

Expected: FAIL because `piisser_ml.inference` does not exist.

- [ ] **Step 3: Implement batch window inference**

Encode each window into a zero-padded `(512,)` integer row. Send all rows to the SavedModel signature in batches of 128. Apply softmax to logits, trim padding, merge overlapping probabilities, select tag IDs, and call `decode_bio`.

Reject input above 1 MiB, input outside the supported ASCII set, missing or malformed model outputs, NaN or infinite probabilities, and decoded spans outside the input.

Clear mutable NumPy input arrays and bytearray copies in `finally` blocks.

- [ ] **Step 4: Run inference and full tests**

Run:

```bash
cd ml
uv run pytest tests/test_inference.py -q
uv run pytest -q
uv run ruff check src tests
```

Expected: all checks pass.

---

### Task 6: Expose the private inference service

**Files:**
- Create: `ml/src/piisser_ml/app.py`
- Create: `ml/tests/test_app.py`

**Interfaces:**
- Consumes: `Settings`, `load_artifact`, and `InferenceEngine`.
- Produces: `create_app(engine, settings) -> Starlette`.
- Produces: `disable_core_dumps(set_limit=resource.setrlimit) -> None`.
- Produces: process command `piisser-ml`.
- HTTP: `GET /health/live`, `GET /health/ready`, and `POST /infer`.

- [ ] **Step 1: Write failing HTTP tests**

Test core-dump limit setup, liveness, readiness, `application/octet-stream`, empty input, 1 MiB boundary, 413 above the boundary, non-ASCII 422, engine failure 500 without echoed content, and a successful response:

```python
def test_infer_returns_metadata_only() -> None:
    marker = b"PRIVATE Ada Lovelace"
    engine = StubEngine(
        (DetectedSpan("person", 8, 20, 0.99),)
    )
    response = client_for(engine).post(
        "/infer",
        content=marker,
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 200
    assert response.json() == {
        "entities": [
            {
                "sub_type": "person",
                "start": 8,
                "end": 20,
                "confidence": 0.99,
            }
        ]
    }
    assert "PRIVATE" not in response.text
```

- [ ] **Step 2: Run tests and verify failure**

Run: `cd ml && uv run pytest tests/test_app.py -q`

Expected: FAIL because `piisser_ml.app` does not exist.

- [ ] **Step 3: Implement bounded streaming and responses**

Read `request.stream()` into a bytearray. Stop and return 413 as soon as the configured limit is crossed. Require `application/octet-stream`, reject empty input with 400, reject invalid ASCII with 422, and return generic 500 JSON for inference errors.

Successful JSON has this exact shape:

```json
{
  "entities": [
    {
      "sub_type": "person",
      "start": 8,
      "end": 20,
      "confidence": 0.99
    }
  ]
}
```

Clear the request bytearray in a `finally` block. Do not install request logging middleware.

- [ ] **Step 4: Implement startup and shutdown**

`main()` must set both `resource.RLIMIT_CORE` soft and hard limits to zero, parse `Settings`, load and validate the artifact before serving, build `InferenceEngine`, disable Uvicorn access logging, and bind to the validated loopback host. Treat failure to disable core dumps as a startup failure.

```python
uvicorn.run(
    create_app(engine, settings),
    host=settings.host,
    port=settings.port,
    access_log=False,
    log_level="warning",
)
```

- [ ] **Step 5: Run HTTP and full tests**

Run:

```bash
cd ml
uv run pytest tests/test_app.py -q
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

Expected: all checks pass.

---

### Task 7: Generate and verify the release artifact

**Files:**
- Create: `ml/artifacts/model/`
- Create: `ml/artifacts/manifest.json`
- Create: `ml/artifacts/metrics.json`
- Create: `ml/artifacts/model-card.md`
- Modify: `ml/pyproject.toml`

**Interfaces:**
- Consumes: the complete training and artifact APIs.
- Produces: a checked-in, CPU-compatible SavedModel and its evidence files.
- Produces: `python -m piisser_ml.artifacts verify <artifact-root>`.

- [ ] **Step 1: Add the training command**

Add a `piisser-train` project script pointing to `piisser_ml.training:main`. The command accepts only `--output` and `--seed`, defaults to `artifacts` and `20260802`, and exits nonzero when the metric gate fails. Add an artifact module CLI with one `verify` subcommand. It loads the manifest and SavedModel, validates `metrics.json` against the release gate, and exits nonzero on any mismatch.

- [ ] **Step 2: Run the clean training pipeline**

Run:

```bash
cd ml
test ! -e artifacts.next
uv run piisser-train --output artifacts.next --seed 20260802
```

Expected: the command passes every metric gate and writes only SavedModel files, `manifest.json`, `metrics.json`, and `model-card.md`.

- [ ] **Step 3: Validate artifact contents**

Run a Python verification command that loads the artifact, checks every manifest field, checks metric thresholds, scans regular files for known synthetic person and address values, and fails if those values appear outside TensorFlow protobuf or variable files. The model card must state that synthetic scores do not establish real-world accuracy.

- [ ] **Step 4: Promote and test the artifact**

Run:

```bash
cd ml
test ! -e artifacts
mv artifacts.next artifacts
uv run pytest -q
uv run ruff check src tests
uv run piisser-ml
```

Expected: tests pass and the service becomes ready on `127.0.0.1:8091`. Stop the foreground service after verifying `/health/ready` and one `/infer` request.

## Plan verification

Before treating this plan as executed:

- Every production function added by these tasks has a test that failed first.
- `uv run pytest -q` passes without warnings.
- `uv run ruff check src tests` passes.
- `uv run ruff format --check src tests` passes.
- A clean artifact rebuild passes the metric gate.
- The inference service binds only to loopback and emits no submitted content.
