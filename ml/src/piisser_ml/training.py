import json
import os
import random
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from piisser_ml.artifacts import VOCABULARY_SHA256, load_artifact
from piisser_ml.bio import TAGS, decode_bio
from piisser_ml.domain import ArtifactManifest, DetectedSpan, Example
from piisser_ml.metrics import Metrics, calculate_metrics, gate_metrics
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.synthetic import generate_examples, training_arrays

_TRAINING_EXAMPLES = 2_000
_VALIDATION_EXAMPLES = 400
_TEST_EXAMPLES = 400
_BATCH_SIZE = 32
_MAX_EPOCHS = 8
_CONFIDENCE_THRESHOLD = 0.80


def _configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _decode_predictions(
    examples: tuple[Example, ...],
    probabilities: np.ndarray,
) -> tuple[tuple[DetectedSpan, ...], ...]:
    predictions: list[tuple[DetectedSpan, ...]] = []
    for example, example_probabilities in zip(examples, probabilities, strict=True):
        text_length = len(example.text.encode("ascii"))
        relevant_probabilities = example_probabilities[:text_length]
        tag_ids = np.argmax(relevant_probabilities, axis=-1).astype(np.int32)
        predictions.append(
            decode_bio(
                tag_ids,
                relevant_probabilities,
                threshold=_CONFIDENCE_THRESHOLD,
            )
        )
    return tuple(predictions)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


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
        f"a {_CONFIDENCE_THRESHOLD:.2f} confidence threshold.\n"
    )


def _write_artifact(
    path: Path,
    model: keras.Model,
    manifest: ArtifactManifest,
    metrics: Metrics,
) -> None:
    _export_saved_model(model, path / "model")
    _write_json(path / "manifest.json", asdict(manifest))
    _write_json(path / "metrics.json", asdict(metrics))
    (path / "model-card.md").write_text(
        _model_card(manifest, metrics),
        encoding="utf-8",
    )


def train_and_export(output_dir: Path, seed: int) -> ArtifactManifest:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if output_dir.exists():
        raise FileExistsError(f"artifact destination already exists: {output_dir}")

    _configure_determinism(seed)
    training_examples = generate_examples("train", _TRAINING_EXAMPLES, seed)
    validation_examples = generate_examples(
        "validation",
        _VALIDATION_EXAMPLES,
        seed + 1,
    )
    test_examples = generate_examples("test", _TEST_EXAMPLES, seed + 2)
    training_data = training_arrays(training_examples)
    validation_data = training_arrays(validation_examples)
    test_characters, _, _ = training_arrays(test_examples)

    model = build_model()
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
    actual = _decode_predictions(test_examples, probabilities)
    expected = tuple(example.spans for example in test_examples)
    metrics = calculate_metrics(expected, actual)
    gate_metrics(metrics)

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
        _write_artifact(temporary_dir, model, manifest, metrics)
        loaded = load_artifact(temporary_dir)
        if loaded.manifest != manifest:
            raise ValueError("written manifest did not validate")
        os.replace(temporary_dir, output_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return manifest
