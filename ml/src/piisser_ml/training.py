import json
import os
import random
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras

from piisser_ml.artifacts import VOCABULARY_SHA256, LoadedArtifact, load_artifact
from piisser_ml.bio import TAGS, decode_bio
from piisser_ml.domain import ArtifactManifest, DetectedSpan, Example, LabeledSpan
from piisser_ml.metrics import EntityMetrics, Metrics, calculate_metrics, gate_metrics
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.synthetic import generate_examples, training_arrays

_TRAINING_EXAMPLES = 2_000
_VALIDATION_EXAMPLES = 400
_TEST_EXAMPLES = 400
_BATCH_SIZE = 32
_MAX_EPOCHS = 8
_CONFIDENCE_THRESHOLD = 0.80
_SYNTHETIC_RESULTS_LIMITATION = (
    "Evaluation uses synthetic data only; results do not establish performance "
    "on real-world personal data."
)
_METRICS_FIELDS = frozenset(
    {"macro_precision", "macro_recall", "macro_f1", "by_subtype"}
)
_ENTITY_METRICS_FIELDS = frozenset({"precision", "recall", "f1"})


@dataclass(frozen=True, slots=True)
class _TrainingDependencies:
    configure_determinism: Callable[[int], None]
    generate_examples: Callable[[str, int, int], tuple[Example, ...]]
    training_arrays: Callable[
        [tuple[Example, ...]],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]
    build_model: Callable[[], keras.Model]
    decode_bio: Callable[
        [np.ndarray, np.ndarray, float],
        tuple[DetectedSpan, ...],
    ]
    calculate_metrics: Callable[
        [
            tuple[tuple[LabeledSpan, ...], ...],
            tuple[tuple[DetectedSpan, ...], ...],
        ],
        Metrics,
    ]
    gate_metrics: Callable[[Metrics], None]
    export_saved_model: Callable[[keras.Model, Path], None]
    load_artifact: Callable[[Path], LoadedArtifact]
    promote: Callable[[Path, Path], None]


def _configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _decode_predictions(
    examples: tuple[Example, ...],
    probabilities: np.ndarray,
    decoder: Callable[
        [np.ndarray, np.ndarray, float],
        tuple[DetectedSpan, ...],
    ],
) -> tuple[tuple[DetectedSpan, ...], ...]:
    predictions: list[tuple[DetectedSpan, ...]] = []
    for example, example_probabilities in zip(examples, probabilities, strict=True):
        text_length = len(example.text.encode("ascii"))
        relevant_probabilities = example_probabilities[:text_length]
        tag_ids = np.argmax(relevant_probabilities, axis=-1).astype(np.int32)
        predictions.append(
            decoder(
                tag_ids,
                relevant_probabilities,
                _CONFIDENCE_THRESHOLD,
            )
        )
    return tuple(predictions)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _strict_metrics_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate metrics field: {key}")
        result[key] = value
    return result


def _reject_non_finite_constant(_: str) -> None:
    raise ValueError("metrics values must be finite")


def _require_metrics_fields(
    value: object,
    expected: frozenset[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{context} metrics fields do not match")
    return value


def _metric_value(value: object, field: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} metrics value must be finite")
    return float(value)


def _read_metrics(path: Path) -> Metrics:
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_metrics_object,
            parse_constant=_reject_non_finite_constant,
        )
    except OSError as error:
        raise ValueError("metrics file is missing") from error

    root = _require_metrics_fields(data, _METRICS_FIELDS, "aggregate")
    raw_by_subtype = _require_metrics_fields(
        root["by_subtype"],
        frozenset({"person", "address"}),
        "subtype",
    )
    by_subtype = {}
    for sub_type in ("person", "address"):
        raw_metrics = _require_metrics_fields(
            raw_by_subtype[sub_type],
            _ENTITY_METRICS_FIELDS,
            sub_type,
        )
        by_subtype[sub_type] = EntityMetrics(
            precision=_metric_value(
                raw_metrics["precision"],
                f"{sub_type} precision",
            ),
            recall=_metric_value(raw_metrics["recall"], f"{sub_type} recall"),
            f1=_metric_value(raw_metrics["f1"], f"{sub_type} f1"),
        )

    metrics = Metrics(
        macro_precision=_metric_value(
            root["macro_precision"],
            "macro precision",
        ),
        macro_recall=_metric_value(root["macro_recall"], "macro recall"),
        macro_f1=_metric_value(root["macro_f1"], "macro f1"),
        by_subtype=by_subtype,
    )
    gate_metrics(metrics)
    return metrics


def _validate_written_artifact(
    path: Path,
    expected_manifest: ArtifactManifest,
    artifact_loader: Callable[[Path], LoadedArtifact],
) -> None:
    loaded = artifact_loader(path)
    if loaded.manifest != expected_manifest:
        raise ValueError("written manifest did not validate")
    _read_metrics(path / "metrics.json")
    try:
        model_card = (path / "model-card.md").read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("model card is missing") from error
    if not model_card.strip() or _SYNTHETIC_RESULTS_LIMITATION not in model_card:
        raise ValueError("model card must contain the synthetic-results limitation")


def _model_card(manifest: ArtifactManifest, metrics: Metrics) -> str:
    return (
        "# PiiSSer ML Model Card\n\n"
        "Character-level bidirectional LSTM for exact-span person and address "
        "detection.\n\n"
        "## Training\n\n"
        f"- Seed: {manifest.training_seed}\n"
        f"- Training examples: {_TRAINING_EXAMPLES}\n"
        f"- Validation examples: {_VALIDATION_EXAMPLES}\n"
        f"- Maximum epochs: {_MAX_EPOCHS}\n\n"
        "## Evaluation\n\n"
        f"- Test examples: {_TEST_EXAMPLES}\n"
        f"- Macro precision: {metrics.macro_precision:.6f}\n"
        f"- Macro recall: {metrics.macro_recall:.6f}\n"
        f"- Macro F1: {metrics.macro_f1:.6f}\n"
        f"- Person precision: {metrics.by_subtype['person'].precision:.6f}\n"
        f"- Person recall: {metrics.by_subtype['person'].recall:.6f}\n"
        f"- Address precision: {metrics.by_subtype['address'].precision:.6f}\n"
        f"- Address recall: {metrics.by_subtype['address'].recall:.6f}\n\n"
        "Metrics require exact subtype, start, and end matches. Predictions use "
        f"a {_CONFIDENCE_THRESHOLD:.2f} confidence threshold.\n\n"
        "## Limitations\n\n"
        f"{_SYNTHETIC_RESULTS_LIMITATION}\n"
    )


def _write_artifact(
    path: Path,
    model: keras.Model,
    manifest: ArtifactManifest,
    metrics: Metrics,
    exporter: Callable[[keras.Model, Path], None],
) -> None:
    exporter(model, path / "model")
    _write_json(path / "manifest.json", asdict(manifest))
    _write_json(path / "metrics.json", asdict(metrics))
    (path / "model-card.md").write_text(
        _model_card(manifest, metrics),
        encoding="utf-8",
    )


_DEPENDENCIES = _TrainingDependencies(
    configure_determinism=_configure_determinism,
    generate_examples=generate_examples,
    training_arrays=training_arrays,
    build_model=build_model,
    decode_bio=decode_bio,
    calculate_metrics=calculate_metrics,
    gate_metrics=gate_metrics,
    export_saved_model=_export_saved_model,
    load_artifact=load_artifact,
    promote=os.replace,
)


def train_and_export(output_dir: Path, seed: int) -> ArtifactManifest:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if output_dir.exists():
        raise FileExistsError(f"artifact destination already exists: {output_dir}")

    dependencies = _DEPENDENCIES
    dependencies.configure_determinism(seed)
    training_examples = dependencies.generate_examples(
        "train",
        _TRAINING_EXAMPLES,
        seed,
    )
    validation_examples = dependencies.generate_examples(
        "validation",
        _VALIDATION_EXAMPLES,
        seed + 1,
    )
    test_examples = dependencies.generate_examples(
        "test",
        _TEST_EXAMPLES,
        seed + 2,
    )
    training_data = dependencies.training_arrays(training_examples)
    validation_data = dependencies.training_arrays(validation_examples)
    test_characters, _, _ = dependencies.training_arrays(test_examples)

    model = dependencies.build_model()
    model.fit(
        training_data[0],
        training_data[1],
        sample_weight=training_data[2],
        validation_data=validation_data,
        batch_size=_BATCH_SIZE,
        epochs=_MAX_EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                restore_best_weights=True,
            )
        ],
        verbose=0,
    )

    logits = model.predict(test_characters, batch_size=_BATCH_SIZE, verbose=0)
    probabilities = tf.nn.softmax(logits, axis=-1).numpy()
    actual = _decode_predictions(
        test_examples,
        probabilities,
        dependencies.decode_bio,
    )
    expected = tuple(example.spans for example in test_examples)
    metrics = dependencies.calculate_metrics(expected, actual)
    dependencies.gate_metrics(metrics)

    manifest = ArtifactManifest(
        schema_version=1,
        window_size=512,
        overlap=128,
        vocabulary_sha256=VOCABULARY_SHA256,
        tags=TAGS,
        training_seed=seed,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            dir=output_dir.parent,
        )
    )
    try:
        _write_artifact(
            temporary_dir,
            model,
            manifest,
            metrics,
            dependencies.export_saved_model,
        )
        _validate_written_artifact(
            temporary_dir,
            manifest,
            dependencies.load_artifact,
        )
        dependencies.promote(temporary_dir, output_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return manifest
