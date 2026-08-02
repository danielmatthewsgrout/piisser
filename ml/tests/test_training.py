from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from keras_hub.models import BertBackbone, BertTokenizer
from tensorflow import keras

import piisser_ml.artifacts as artifacts_module
from piisser_ml import training
from piisser_ml.artifacts import load_artifact, load_metrics, verify_artifact
from piisser_ml.bio import TAGS
from piisser_ml.domain import ArtifactManifest, Example
from piisser_ml.inference import InferenceEngine
from piisser_ml.metrics import EntityMetrics, Metrics
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.tokenization import (
    EncodedDataset,
    TokenByteMapping,
    create_tokenizer,
    encode_examples,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*unexpected keyword argument.*:DeprecationWarning"
)

SYNTHETIC_RESULTS_LIMITATION = (
    "Evaluation uses synthetic data only; results do not establish performance "
    "on real-world personal data."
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
    ".",
)
VOCABULARY_BYTES = ("\n".join(LOCAL_VOCABULARY) + "\n").encode()
VOCABULARY_SHA256 = hashlib.sha256(VOCABULARY_BYTES).hexdigest()


def artifact_manifest(seed: int = 20260802) -> ArtifactManifest:
    return ArtifactManifest(
        schema_version=2,
        preset="bert_small_en_uncased",
        sequence_length=128,
        token_overlap=32,
        vocabulary_sha256=VOCABULARY_SHA256,
        tags=TAGS,
        training_seed=seed,
    )


def metrics_data() -> dict[str, object]:
    return {
        "macro_precision": 0.95,
        "macro_recall": 0.95,
        "macro_f1": 0.95,
        "by_subtype": {
            "person": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
            "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
        },
    }


def write_validation_files(
    path: Path,
    metrics: object | None = None,
    model_card: str | None = SYNTHETIC_RESULTS_LIMITATION,
) -> None:
    path.mkdir()
    if metrics is not None:
        (path / "metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if model_card is not None:
        (path / "model-card.md").write_text(model_card, encoding="utf-8")


def validate_written_artifact(path: Path) -> None:
    manifest = artifact_manifest()

    def verifier(artifact_path: Path) -> SimpleNamespace:
        load_metrics(artifact_path / "metrics.json")
        artifacts_module._validate_model_card(artifact_path / "model-card.md")
        return SimpleNamespace(manifest=manifest)

    training._validate_written_artifact(path, manifest, verifier)


@pytest.mark.parametrize(
    "metrics",
    (
        {
            "macro_precision": 0.95,
            "macro_recall": 0.95,
            "by_subtype": {
                "person": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
                "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
            },
        },
        {
            **metrics_data(),
            "unexpected": True,
        },
        {
            **metrics_data(),
            "by_subtype": {
                "person": {"precision": 0.95, "recall": 0.95},
                "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
            },
        },
        {
            **metrics_data(),
            "by_subtype": {
                "person": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
                "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
                "other": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
            },
        },
    ),
)
def test_written_artifact_rejects_corrupt_metrics_schema(
    tmp_path: Path,
    metrics: object,
) -> None:
    artifact_dir = tmp_path / "artifact"
    write_validation_files(artifact_dir, metrics)

    with pytest.raises(ValueError, match="metrics fields"):
        validate_written_artifact(artifact_dir)


def test_written_artifact_rejects_non_finite_metrics(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifact"
    metrics = metrics_data()
    metrics["by_subtype"] = {
        "person": {"precision": 0.95, "recall": 0.95, "f1": float("nan")},
        "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
    }
    write_validation_files(artifact_dir, metrics)

    with pytest.raises(ValueError, match="finite"):
        validate_written_artifact(artifact_dir)


def test_written_artifact_rejects_duplicate_metrics_fields(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifact"
    write_validation_files(artifact_dir, metrics_data())
    (artifact_dir / "metrics.json").write_text(
        """
{
  "macro_precision": 0.95,
  "macro_precision": 0.96,
  "macro_recall": 0.95,
  "macro_f1": 0.95,
  "by_subtype": {
    "person": {"precision": 0.95, "recall": 0.95, "f1": 0.95},
    "address": {"precision": 0.95, "recall": 0.95, "f1": 0.95}
  }
}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate metrics field"):
        validate_written_artifact(artifact_dir)


def test_written_artifact_rejects_metrics_below_release_gate(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifact"
    metrics = metrics_data()
    metrics["macro_precision"] = 0.89
    write_validation_files(artifact_dir, metrics)

    with pytest.raises(ValueError, match="macro precision"):
        validate_written_artifact(artifact_dir)


def test_written_artifact_rejects_missing_metrics(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifact"
    write_validation_files(artifact_dir)

    with pytest.raises(ValueError, match="metrics"):
        validate_written_artifact(artifact_dir)


@pytest.mark.parametrize("model_card", (None, "", "No limitation disclosed."))
def test_written_artifact_rejects_missing_model_card_content(
    tmp_path: Path,
    model_card: str | None,
) -> None:
    artifact_dir = tmp_path / "artifact"
    write_validation_files(artifact_dir, metrics_data(), model_card)

    with pytest.raises(ValueError, match="model card"):
        validate_written_artifact(artifact_dir)


class _FakeTokenizer:
    def get_vocabulary(self) -> list[str]:
        return list(LOCAL_VOCABULARY)


class _FakeModel:
    def __init__(self) -> None:
        self.fit_inputs: dict[str, np.ndarray] | None = None
        self.fit_labels: np.ndarray | None = None
        self.fit_kwargs: dict[str, object] = {}
        self.predict_inputs: dict[str, np.ndarray] | None = None

    def fit(
        self,
        inputs: dict[str, np.ndarray],
        labels: np.ndarray,
        **kwargs: object,
    ) -> SimpleNamespace:
        self.fit_inputs = inputs
        self.fit_labels = labels
        self.fit_kwargs = kwargs
        return SimpleNamespace(history={"loss": [0.0]})

    def predict(
        self,
        inputs: dict[str, np.ndarray],
        batch_size: int,
        verbose: int,
    ) -> np.ndarray:
        self.predict_inputs = inputs
        return np.zeros((inputs["token_ids"].shape[0], 128, 5), dtype=np.float32)


class _Recorder:
    def __init__(self) -> None:
        self.configured_seeds: list[int] = []
        self.generated: list[tuple[str, int, int]] = []
        self.encoded: list[EncodedDataset] = []
        self.tokenizers: list[object] = []
        self.thresholds: list[float] = []
        self.events: list[str] = []
        self.export_metadata: list[tuple[str, int]] = []
        self.promotions: list[tuple[Path, Path]] = []


def passing_metrics() -> Metrics:
    subtype_metrics = EntityMetrics(0.95, 0.95, 0.95)
    return Metrics(
        macro_precision=0.95,
        macro_recall=0.95,
        macro_f1=0.95,
        by_subtype={
            "person": subtype_metrics,
            "address": subtype_metrics,
        },
    )


def training_dependencies(
    seed: int,
    recorder: _Recorder,
    model: _FakeModel,
    gate_error: Exception | None = None,
    load_error: Exception | None = None,
) -> training._TrainingDependencies:
    tokenizer = _FakeTokenizer()

    def configure(configured_seed: int) -> None:
        recorder.configured_seeds.append(configured_seed)

    def generate(split: str, count: int, split_seed: int) -> tuple[Example, ...]:
        recorder.generated.append((split, count, split_seed))
        return (Example("A", ()),)

    def create_tokenizer() -> _FakeTokenizer:
        recorder.tokenizers.append(tokenizer)
        return tokenizer

    def encode(
        examples: tuple[Example, ...],
        supplied_tokenizer: _FakeTokenizer,
    ) -> EncodedDataset:
        assert supplied_tokenizer is tokenizer
        shape = (len(examples), 128)
        result = EncodedDataset(
            token_ids=np.zeros(shape, dtype=np.int32),
            segment_ids=np.zeros(shape, dtype=np.int32),
            padding_mask=np.ones(shape, dtype=np.int32),
            label_ids=np.zeros(shape, dtype=np.int32),
            sample_weights=np.ones(shape, dtype=np.float32),
            token_to_bytes=tuple((TokenByteMapping(1, 0, 1, True),) for _ in examples),
        )
        recorder.encoded.append(result)
        return result

    def decode(
        probabilities: np.ndarray,
        token_to_bytes: tuple[TokenByteMapping, ...],
        threshold: float,
    ) -> tuple[()]:
        recorder.thresholds.append(threshold)
        return ()

    def calculate(
        expected: tuple[tuple[object, ...], ...],
        actual: tuple[tuple[object, ...], ...],
    ) -> Metrics:
        return passing_metrics()

    def gate(metrics: Metrics) -> None:
        recorder.events.append("gate")
        if gate_error is not None:
            raise gate_error

    def export(
        model_to_export: object,
        path: Path,
        vocabulary_sha256: str,
        vocabulary_size: int,
    ) -> None:
        recorder.events.append("export")
        recorder.export_metadata.append((vocabulary_sha256, vocabulary_size))
        path.mkdir()

    def verify(path: Path) -> SimpleNamespace:
        recorder.events.append("validate")
        if load_error is not None:
            raise load_error
        return SimpleNamespace(manifest=artifact_manifest(seed))

    def promote(source: Path, destination: Path) -> None:
        recorder.events.append("promote")
        recorder.promotions.append((source, destination))
        os.replace(source, destination)

    return training._TrainingDependencies(
        configure_determinism=configure,
        generate_examples=generate,
        create_tokenizer=create_tokenizer,
        encode_examples=encode,
        build_model=lambda: model,
        decode_token_predictions=decode,
        calculate_metrics=calculate,
        gate_metrics=gate,
        export_saved_model=export,
        verify_artifact=verify,
        promote=promote,
    )


def test_train_and_export_orchestrates_bounded_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = 42
    recorder = _Recorder()
    model = _FakeModel()
    dependencies = training_dependencies(seed, recorder, model)
    monkeypatch.setattr(training, "_DEPENDENCIES", dependencies)
    output_dir = tmp_path / "artifact"

    manifest = training.train_and_export(output_dir, seed)

    assert recorder.configured_seeds == [seed]
    assert recorder.generated == [
        ("train", 2_000, seed),
        ("validation", 400, seed + 1),
        ("test", 400, seed + 2),
    ]
    assert len(recorder.tokenizers) == 1
    assert len(recorder.encoded) == 3
    assert model.fit_inputs is not None
    assert model.fit_inputs["token_ids"] is recorder.encoded[0].token_ids
    assert model.fit_labels is recorder.encoded[0].label_ids
    assert model.fit_kwargs["sample_weight"] is recorder.encoded[0].sample_weights
    validation_data = model.fit_kwargs["validation_data"]
    assert isinstance(validation_data, tuple)
    assert validation_data[0]["token_ids"] is recorder.encoded[1].token_ids
    assert validation_data[1] is recorder.encoded[1].label_ids
    assert validation_data[2] is recorder.encoded[1].sample_weights
    assert model.predict_inputs is not None
    assert model.predict_inputs["token_ids"] is recorder.encoded[2].token_ids
    assert model.fit_kwargs["batch_size"] == 32
    assert model.fit_kwargs["epochs"] == 8
    callbacks = model.fit_kwargs["callbacks"]
    assert isinstance(callbacks, list)
    assert len(callbacks) == 1
    early_stopping = callbacks[0]
    assert isinstance(early_stopping, keras.callbacks.EarlyStopping)
    assert early_stopping.monitor == "val_loss"
    assert early_stopping.patience == 2
    assert early_stopping.restore_best_weights is True
    assert recorder.thresholds == [0.80]
    assert recorder.events.index("gate") < recorder.events.index("export")
    assert recorder.events.index("validate") < recorder.events.index("promote")
    assert recorder.export_metadata == [(VOCABULARY_SHA256, len(LOCAL_VOCABULARY))]
    source, destination = recorder.promotions[0]
    assert source.parent == output_dir.parent
    assert destination == output_dir
    assert not source.exists()
    assert output_dir.is_dir()
    assert (output_dir / "vocabulary.txt").read_bytes() == VOCABULARY_BYTES
    assert SYNTHETIC_RESULTS_LIMITATION in (output_dir / "model-card.md").read_text(
        encoding="utf-8"
    )
    assert "BERT Small" in (output_dir / "model-card.md").read_text(encoding="utf-8")
    assert manifest == artifact_manifest(seed)


def test_train_and_export_gates_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()
    dependencies = training_dependencies(
        42,
        recorder,
        _FakeModel(),
        gate_error=ValueError("macro recall below release threshold"),
    )
    monkeypatch.setattr(training, "_DEPENDENCIES", dependencies)
    output_dir = tmp_path / "artifact"

    with pytest.raises(ValueError, match="macro recall"):
        training.train_and_export(output_dir, 42)

    assert "export" not in recorder.events
    assert "promote" not in recorder.events
    assert not output_dir.exists()
    assert tuple(tmp_path.glob(".artifact.*")) == ()


def test_train_and_export_cleans_temporary_directory_on_validation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder()
    dependencies = training_dependencies(
        42,
        recorder,
        _FakeModel(),
        load_error=ValueError("invalid SavedModel"),
    )
    monkeypatch.setattr(training, "_DEPENDENCIES", dependencies)
    output_dir = tmp_path / "artifact"

    with pytest.raises(ValueError, match="invalid SavedModel"):
        training.train_and_export(output_dir, 42)

    assert "export" in recorder.events
    assert "validate" in recorder.events
    assert "promote" not in recorder.events
    assert not output_dir.exists()
    assert tuple(tmp_path.glob(".artifact.*")) == ()


def test_real_exporter_writer_and_loader_pair_without_preset_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    backbone = BertBackbone(
        vocabulary_size=len(LOCAL_VOCABULARY),
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        intermediate_dim=16,
        max_sequence_length=128,
    )
    model = build_model(backbone=backbone)
    manifest = artifact_manifest()
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()

    def fail(*_: object, **__: object) -> BertTokenizer:
        raise AssertionError("preset fetch attempted")

    monkeypatch.setattr(BertTokenizer, "from_preset", fail)

    training._write_artifact(
        artifact_dir,
        model,
        tokenizer,
        manifest,
        passing_metrics(),
        _export_saved_model,
    )
    loaded = verify_artifact(artifact_dir)
    encoded = encode_examples((Example("Meet Ada.", ()),), loaded.tokenizer)
    outputs = loaded.signature(
        **{name: tf.constant(value) for name, value in encoded.model_inputs().items()}
    )
    detected = InferenceEngine(loaded, 0.80).detect(b"Meet Ada.")

    assert (artifact_dir / "vocabulary.txt").read_bytes() == VOCABULARY_BYTES
    assert loaded.manifest == manifest
    assert outputs["logits"].shape == (1, 128, len(TAGS))
    assert outputs["logits"].dtype == tf.float32
    assert isinstance(detected, tuple)


def test_real_exporter_rejects_reordered_vocabulary_binding(
    tmp_path: Path,
) -> None:
    tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    backbone = BertBackbone(
        vocabulary_size=len(LOCAL_VOCABULARY),
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        intermediate_dim=16,
        max_sequence_length=128,
    )
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    training._write_artifact(
        artifact_dir,
        build_model(backbone=backbone),
        tokenizer,
        artifact_manifest(),
        passing_metrics(),
        _export_saved_model,
    )
    reordered = list(LOCAL_VOCABULARY)
    reordered[5], reordered[6] = reordered[6], reordered[5]
    vocabulary = ("\n".join(reordered) + "\n").encode()
    (artifact_dir / "vocabulary.txt").write_bytes(vocabulary)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["vocabulary_sha256"] = hashlib.sha256(vocabulary).hexdigest()
    (artifact_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum"):
        load_artifact(artifact_dir)


def test_real_exporter_canary_rejects_short_embedding_range(
    tmp_path: Path,
) -> None:
    tokenizer = create_tokenizer(vocabulary=LOCAL_VOCABULARY)
    backbone = BertBackbone(
        vocabulary_size=len(LOCAL_VOCABULARY) - 1,
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        intermediate_dim=16,
        max_sequence_length=128,
    )
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    training._write_artifact(
        artifact_dir,
        build_model(backbone=backbone),
        tokenizer,
        artifact_manifest(),
        passing_metrics(),
        _export_saved_model,
    )

    with pytest.raises(ValueError, match="canary"):
        load_artifact(artifact_dir)


def test_training_main_uses_documented_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, int]] = []
    monkeypatch.setattr(
        training,
        "train_and_export",
        lambda output, seed: calls.append((output, seed)),
    )

    training.main([])

    assert calls == [(Path("artifacts"), 20260802)]


def test_training_main_accepts_output_and_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, int]] = []
    monkeypatch.setattr(
        training,
        "train_and_export",
        lambda output, seed: calls.append((output, seed)),
    )
    output = tmp_path / "candidate"

    training.main(["--output", str(output), "--seed", "42"])

    assert calls == [(output, 42)]


@pytest.mark.parametrize("arguments", (["unexpected"], ["--unknown"]))
def test_training_main_rejects_undocumented_arguments(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        training.main(arguments)

    assert raised.value.code == 2


def test_training_main_propagates_metric_gate_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_: Path, __: int) -> ArtifactManifest:
        raise ValueError("macro recall below release threshold")

    monkeypatch.setattr(training, "train_and_export", fail)

    with pytest.raises(ValueError, match="macro recall"):
        training.main([])
