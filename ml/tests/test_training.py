from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tensorflow import keras

from piisser_ml import training
from piisser_ml.artifacts import VOCABULARY_SHA256
from piisser_ml.bio import TAGS
from piisser_ml.domain import ArtifactManifest, Example
from piisser_ml.metrics import EntityMetrics, Metrics

SYNTHETIC_RESULTS_LIMITATION = (
    "Evaluation uses synthetic data only; results do not establish performance "
    "on real-world personal data."
)


def artifact_manifest(seed: int = 20260802) -> ArtifactManifest:
    return ArtifactManifest(
        schema_version=1,
        window_size=512,
        overlap=128,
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

    def loader(_: Path) -> SimpleNamespace:
        return SimpleNamespace(manifest=manifest)

    training._validate_written_artifact(path, manifest, loader)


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


class _FakeModel:
    def __init__(self) -> None:
        self.fit_kwargs: dict[str, object] = {}

    def fit(
        self,
        characters: np.ndarray,
        labels: np.ndarray,
        **kwargs: object,
    ) -> SimpleNamespace:
        self.fit_kwargs = kwargs
        return SimpleNamespace(history={"loss": [0.0]})

    def predict(
        self,
        characters: np.ndarray,
        batch_size: int,
        verbose: int,
    ) -> np.ndarray:
        return np.zeros((characters.shape[0], 512, 5), dtype=np.float32)


class _Recorder:
    def __init__(self) -> None:
        self.configured_seeds: list[int] = []
        self.generated: list[tuple[str, int, int]] = []
        self.arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.thresholds: list[float] = []
        self.events: list[str] = []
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
    def configure(configured_seed: int) -> None:
        recorder.configured_seeds.append(configured_seed)

    def generate(split: str, count: int, split_seed: int) -> tuple[Example, ...]:
        recorder.generated.append((split, count, split_seed))
        return (Example("A", ()),)

    def arrays(
        examples: tuple[Example, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = (len(examples), 512)
        result = (
            np.zeros(shape, dtype=np.int32),
            np.zeros(shape, dtype=np.int32),
            np.ones(shape, dtype=np.float32),
        )
        recorder.arrays.append(result)
        return result

    def decode(
        tag_ids: np.ndarray,
        probabilities: np.ndarray,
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

    def export(model_to_export: object, path: Path) -> None:
        recorder.events.append("export")
        path.mkdir()

    def load(path: Path) -> SimpleNamespace:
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
        training_arrays=arrays,
        build_model=lambda: model,
        decode_bio=decode,
        calculate_metrics=calculate,
        gate_metrics=gate,
        export_saved_model=export,
        load_artifact=load,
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
    assert model.fit_kwargs["validation_data"] is recorder.arrays[1]
    assert model.fit_kwargs["epochs"] == 8
    callbacks = model.fit_kwargs["callbacks"]
    assert isinstance(callbacks, list)
    assert len(callbacks) == 1
    early_stopping = callbacks[0]
    assert isinstance(early_stopping, keras.callbacks.EarlyStopping)
    assert early_stopping.monitor == "val_loss"
    assert early_stopping.restore_best_weights is True
    assert recorder.thresholds == [0.80]
    assert recorder.events.index("gate") < recorder.events.index("export")
    assert recorder.events.index("validate") < recorder.events.index("promote")
    source, destination = recorder.promotions[0]
    assert source.parent == output_dir.parent
    assert destination == output_dir
    assert not source.exists()
    assert output_dir.is_dir()
    assert SYNTHETIC_RESULTS_LIMITATION in (output_dir / "model-card.md").read_text(
        encoding="utf-8"
    )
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
