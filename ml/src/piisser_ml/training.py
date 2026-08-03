import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras_hub.models import BertTokenizer
from tensorflow import keras

from piisser_ml.artifacts import (
    SYNTHETIC_RESULTS_LIMITATION,
    LoadedArtifact,
    verify_artifact,
)
from piisser_ml.bio import TAGS
from piisser_ml.domain import (
    ENTITY_SUBTYPES,
    ArtifactManifest,
    DetectedSpan,
    Example,
    LabeledSpan,
)
from piisser_ml.metrics import Metrics, calculate_metrics, gate_metrics
from piisser_ml.model import _export_saved_model, build_model
from piisser_ml.synthetic import Split, generate_examples
from piisser_ml.tokenization import (
    PRESET,
    SEQUENCE_LENGTH,
    TOKEN_OVERLAP,
    EncodedDataset,
    TokenByteMapping,
    create_tokenizer,
    decode_token_predictions,
    encode_examples,
    tokenizer_vocabulary_bytes,
)

_TRAINING_EXAMPLES = 8_000
_VALIDATION_EXAMPLES = 1_600
_TEST_EXAMPLES = 1_600
_BATCH_SIZE = 32
_MAX_EPOCHS = 8
_CONFIDENCE_THRESHOLD = 0.80


@dataclass(frozen=True, slots=True)
class _TrainingDependencies:
    configure_determinism: Callable[[int], None]
    generate_examples: Callable[[Split, int, int], tuple[Example, ...]]
    create_tokenizer: Callable[[], BertTokenizer]
    encode_examples: Callable[
        [tuple[Example, ...], BertTokenizer],
        EncodedDataset,
    ]
    build_model: Callable[[], keras.Model]
    decode_token_predictions: Callable[
        [np.ndarray, tuple[TokenByteMapping, ...], float],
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
    export_saved_model: Callable[[keras.Model, Path, str, int], None]
    verify_artifact: Callable[[Path], LoadedArtifact]
    promote: Callable[[Path, Path], None]


def _configure_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _decode_predictions(
    encoded: EncodedDataset,
    probabilities: np.ndarray,
    decoder: Callable[
        [np.ndarray, tuple[TokenByteMapping, ...], float],
        tuple[DetectedSpan, ...],
    ],
) -> tuple[tuple[DetectedSpan, ...], ...]:
    predictions: list[tuple[DetectedSpan, ...]] = []
    for example_probabilities, token_to_bytes in zip(
        probabilities,
        encoded.token_to_bytes,
        strict=True,
    ):
        predictions.append(
            decoder(
                example_probabilities,
                token_to_bytes,
                _CONFIDENCE_THRESHOLD,
            )
        )
    return tuple(predictions)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_written_artifact(
    path: Path,
    expected_manifest: ArtifactManifest,
    artifact_verifier: Callable[[Path], LoadedArtifact],
) -> None:
    loaded = artifact_verifier(path)
    if loaded.manifest != expected_manifest:
        raise ValueError("written manifest did not validate")


def _model_card(manifest: ArtifactManifest, metrics: Metrics) -> str:
    subtype_metrics = "".join(
        f"- {sub_type.replace('_', ' ').title()} precision: "
        f"{metrics.by_subtype[sub_type].precision:.6f}\n"
        f"- {sub_type.replace('_', ' ').title()} recall: "
        f"{metrics.by_subtype[sub_type].recall:.6f}\n"
        for sub_type in ENTITY_SUBTYPES
    )
    return (
        "# PiiSSer ML Model Card\n\n"
        "BERT Small token classifier for exact-span kitchen-sink PII detection.\n\n"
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
        f"{subtype_metrics}\n"
        "Metrics require exact subtype, start, and end matches. Predictions use "
        f"a {_CONFIDENCE_THRESHOLD:.2f} confidence threshold.\n\n"
        "## Limitations\n\n"
        f"{SYNTHETIC_RESULTS_LIMITATION}\n"
    )


def _write_artifact(
    path: Path,
    model: keras.Model,
    tokenizer: BertTokenizer,
    manifest: ArtifactManifest,
    metrics: Metrics,
    exporter: Callable[[keras.Model, Path, str, int], None],
) -> None:
    vocabulary = tokenizer_vocabulary_bytes(tokenizer)
    if hashlib.sha256(vocabulary).hexdigest() != manifest.vocabulary_sha256:
        raise ValueError("manifest vocabulary checksum does not match tokenizer")
    exporter(
        model,
        path / "model",
        manifest.vocabulary_sha256,
        len(tokenizer.get_vocabulary()),
    )
    (path / "vocabulary.txt").write_bytes(vocabulary)
    _write_json(path / "manifest.json", asdict(manifest))
    _write_json(path / "metrics.json", asdict(metrics))
    (path / "model-card.md").write_text(
        _model_card(manifest, metrics),
        encoding="utf-8",
    )


_DEPENDENCIES = _TrainingDependencies(
    configure_determinism=_configure_determinism,
    generate_examples=generate_examples,
    create_tokenizer=create_tokenizer,
    encode_examples=encode_examples,
    build_model=build_model,
    decode_token_predictions=decode_token_predictions,
    calculate_metrics=calculate_metrics,
    gate_metrics=gate_metrics,
    export_saved_model=_export_saved_model,
    verify_artifact=verify_artifact,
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
    tokenizer = dependencies.create_tokenizer()
    training_data = dependencies.encode_examples(training_examples, tokenizer)
    validation_data = dependencies.encode_examples(validation_examples, tokenizer)
    test_data = dependencies.encode_examples(test_examples, tokenizer)

    model = dependencies.build_model()
    model.fit(
        training_data.model_inputs(),
        training_data.label_ids,
        sample_weight=training_data.sample_weights,
        validation_data=(
            validation_data.model_inputs(),
            validation_data.label_ids,
            validation_data.sample_weights,
        ),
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

    logits = model.predict(
        test_data.model_inputs(),
        batch_size=_BATCH_SIZE,
        verbose=0,
    )
    probabilities = tf.nn.softmax(logits, axis=-1).numpy()
    actual = _decode_predictions(
        test_data,
        probabilities,
        dependencies.decode_token_predictions,
    )
    expected = tuple(example.spans for example in test_examples)
    metrics = dependencies.calculate_metrics(expected, actual)
    dependencies.gate_metrics(metrics)

    vocabulary = tokenizer_vocabulary_bytes(tokenizer)
    manifest = ArtifactManifest(
        schema_version=3,
        preset=PRESET,
        sequence_length=SEQUENCE_LENGTH,
        token_overlap=TOKEN_OVERLAP,
        vocabulary_sha256=hashlib.sha256(vocabulary).hexdigest(),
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
            tokenizer,
            manifest,
            metrics,
            dependencies.export_saved_model,
        )
        _validate_written_artifact(
            temporary_dir,
            manifest,
            dependencies.verify_artifact,
        )
        dependencies.promote(temporary_dir, output_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="piisser-train")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=20260802)
    arguments = parser.parse_args(argv)
    train_and_export(arguments.output, arguments.seed)
