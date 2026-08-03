from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from keras_hub.models import BertTokenizer

from piisser_ml.bio import TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, ArtifactManifest, EntitySubtype
from piisser_ml.metrics import EntityMetrics, Metrics, gate_metrics
from piisser_ml.model_output import probabilities_from_outputs
from piisser_ml.tokenization import (
    PRESET,
    SEQUENCE_LENGTH,
    TOKEN_OVERLAP,
    create_tokenizer,
)

_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "preset",
        "sequence_length",
        "token_overlap",
        "vocabulary_sha256",
        "tags",
        "training_seed",
    }
)
_METRICS_FIELDS = frozenset(
    {"macro_precision", "macro_recall", "macro_f1", "by_subtype"}
)
_ENTITY_METRICS_FIELDS = frozenset({"precision", "recall", "f1"})
_MODEL_METADATA_FIELDS = frozenset({"vocabulary_sha256", "vocabulary_size"})
_METRIC_TOLERANCE = 1e-6
SYNTHETIC_RESULTS_LIMITATION = (
    "Evaluation uses synthetic data only; results do not establish performance "
    "on real-world personal data."
)


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    manifest: ArtifactManifest
    signature: tf.types.experimental.ConcreteFunction
    tokenizer: BertTokenizer


def _manifest_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest field: {key}")
        result[key] = value
    return result


def _require_integer(data: Mapping[str, Any], field: str) -> int:
    value = data[field]
    if type(value) is not int:
        raise ValueError(f"{field.replace('_', ' ')} must be an integer")
    return value


def _require_string(data: Mapping[str, Any], field: str) -> str:
    value = data[field]
    if type(value) is not str:
        raise ValueError(f"{field.replace('_', ' ')} must be a string")
    return value


def _read_manifest(path: Path) -> ArtifactManifest:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_manifest_object,
    )
    if not isinstance(data, dict):
        raise TypeError("manifest must be a JSON object")

    fields = set(data)
    unknown_fields = fields - _MANIFEST_FIELDS
    if unknown_fields:
        raise ValueError(
            f"unknown manifest fields: {', '.join(sorted(unknown_fields))}"
        )
    missing_fields = _MANIFEST_FIELDS - fields
    if missing_fields:
        raise ValueError(
            f"missing manifest fields: {', '.join(sorted(missing_fields))}"
        )

    schema_version = _require_integer(data, "schema_version")
    if schema_version != 3:
        raise ValueError("unsupported schema version")
    preset = _require_string(data, "preset")
    if preset != PRESET:
        raise ValueError("unsupported preset")
    sequence_length = _require_integer(data, "sequence_length")
    if sequence_length != SEQUENCE_LENGTH:
        raise ValueError("unsupported sequence length")
    token_overlap = _require_integer(data, "token_overlap")
    if token_overlap != TOKEN_OVERLAP:
        raise ValueError("unsupported token overlap")

    vocabulary_sha256 = _require_string(data, "vocabulary_sha256")
    if re.fullmatch(r"[0-9a-f]{64}", vocabulary_sha256) is None:
        raise ValueError("vocabulary checksum must be lowercase SHA-256")
    raw_tags = data["tags"]
    if not isinstance(raw_tags, list) or tuple(raw_tags) != TAGS:
        raise ValueError("artifact tags do not match")
    training_seed = _require_integer(data, "training_seed")
    if training_seed < 0:
        raise ValueError("training seed must be non-negative")

    return ArtifactManifest(
        schema_version=schema_version,
        preset=preset,
        sequence_length=sequence_length,
        token_overlap=token_overlap,
        vocabulary_sha256=vocabulary_sha256,
        tags=tuple(raw_tags),
        training_seed=training_seed,
    )


def _metadata_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate model metadata field: {key}")
        result[key] = value
    return result


def _read_model_metadata(saved_model: Any) -> tuple[str, int]:
    try:
        raw_metadata = saved_model.artifact_metadata().numpy()
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("SavedModel binding metadata is missing") from error
    try:
        metadata = json.loads(
            raw_metadata.decode("utf-8"),
            object_pairs_hook=_metadata_object,
        )
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("SavedModel binding metadata is malformed") from error
    if not isinstance(metadata, dict) or set(metadata) != _MODEL_METADATA_FIELDS:
        raise ValueError("SavedModel binding metadata fields do not match")

    vocabulary_sha256 = metadata["vocabulary_sha256"]
    vocabulary_size = metadata["vocabulary_size"]
    if (
        type(vocabulary_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", vocabulary_sha256) is None
        or type(vocabulary_size) is not int
        or vocabulary_size <= 0
    ):
        raise ValueError("SavedModel binding metadata is malformed")
    return vocabulary_sha256, vocabulary_size


def _validate_signature(
    signature: tf.types.experimental.ConcreteFunction,
) -> None:
    positional, keyword = signature.structured_input_signature
    input_names = {"token_ids", "segment_ids", "padding_mask"}
    if positional != () or set(keyword) != input_names:
        raise ValueError("serve signature inputs do not match")
    if any(
        keyword[name].shape != tf.TensorShape((None, SEQUENCE_LENGTH))
        or keyword[name].dtype != tf.int32
        for name in input_names
    ):
        raise ValueError("serve signature inputs are invalid")

    outputs = signature.structured_outputs
    if not isinstance(outputs, Mapping) or set(outputs) != {"logits"}:
        raise ValueError("serve signature must define exactly the logits output")
    logits = outputs["logits"]
    if (
        logits.shape != tf.TensorShape((None, SEQUENCE_LENGTH, len(TAGS)))
        or logits.dtype != tf.float32
    ):
        raise ValueError("serve signature logits output is invalid")


def _run_canary(
    signature: tf.types.experimental.ConcreteFunction,
    tokenizer: BertTokenizer,
    vocabulary: list[str],
) -> None:
    vocabulary_size = len(vocabulary)
    canary_ids = tuple(
        dict.fromkeys(
            (
                int(tokenizer.pad_token_id),
                vocabulary.index("[UNK]"),
                int(tokenizer.cls_token_id),
                int(tokenizer.sep_token_id),
                int(tokenizer.mask_token_id),
                vocabulary_size - 1,
            )
        )
    )
    token_ids = np.full(
        (1, SEQUENCE_LENGTH),
        int(tokenizer.pad_token_id),
        dtype=np.int32,
    )
    segment_ids = np.zeros((1, SEQUENCE_LENGTH), dtype=np.int32)
    padding_mask = np.zeros((1, SEQUENCE_LENGTH), dtype=np.int32)
    token_ids[0, : len(canary_ids)] = canary_ids
    padding_mask[0, : len(canary_ids)] = 1
    try:
        try:
            outputs = signature(
                token_ids=token_ids,
                segment_ids=segment_ids,
                padding_mask=padding_mask,
            )
        except Exception as error:
            raise ValueError("artifact canary execution failed") from error
        probabilities_from_outputs(outputs, 1)
    finally:
        token_ids.fill(0)
        segment_ids.fill(0)
        padding_mask.fill(0)


def load_artifact(path: Path) -> LoadedArtifact:
    manifest = _read_manifest(path / "manifest.json")
    vocabulary_path = path / "vocabulary.txt"
    try:
        vocabulary = vocabulary_path.read_bytes()
    except OSError as error:
        raise ValueError("vocabulary file is missing") from error
    if hashlib.sha256(vocabulary).hexdigest() != manifest.vocabulary_sha256:
        raise ValueError("vocabulary checksum mismatch")
    tokenizer = create_tokenizer(vocabulary=str(vocabulary_path))
    saved_model = tf.saved_model.load(str(path / "model"))
    if set(saved_model.signatures) != {"serve"}:
        raise ValueError(
            "SavedModel signature names must be exactly the serve signature"
        )
    signature = saved_model.signatures["serve"]
    _validate_signature(signature)
    model_vocabulary_sha256, model_vocabulary_size = _read_model_metadata(saved_model)
    if model_vocabulary_sha256 != manifest.vocabulary_sha256:
        raise ValueError("SavedModel vocabulary checksum mismatch")
    tokenizer_vocabulary = list(tokenizer.get_vocabulary())
    tokenizer_vocabulary_size = len(tokenizer_vocabulary)
    if model_vocabulary_size != tokenizer_vocabulary_size:
        raise ValueError("SavedModel vocabulary size mismatch")
    _run_canary(signature, tokenizer, tokenizer_vocabulary)
    return LoadedArtifact(
        manifest=manifest,
        signature=signature,
        tokenizer=tokenizer,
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
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
    ):
        raise ValueError(f"{field} metrics value must be finite")
    normalized = float(value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field} metrics value must be between 0 and 1")
    return normalized


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _validate_metric_consistency(metrics: Metrics) -> None:
    for sub_type in ENTITY_SUBTYPES:
        values = metrics.by_subtype[sub_type]
        if not isclose(
            values.f1,
            _f1(values.precision, values.recall),
            rel_tol=0.0,
            abs_tol=_METRIC_TOLERANCE,
        ):
            raise ValueError(f"{sub_type} F1 is inconsistent")
    for field in ("precision", "recall", "f1"):
        expected = (
            sum(
                getattr(metrics.by_subtype[sub_type], field)
                for sub_type in ENTITY_SUBTYPES
            )
            / len(ENTITY_SUBTYPES)
        )
        actual = getattr(metrics, f"macro_{field}")
        if not isclose(
            actual,
            expected,
            rel_tol=0.0,
            abs_tol=_METRIC_TOLERANCE,
        ):
            raise ValueError(f"macro {field} is inconsistent")


def load_metrics(path: Path) -> Metrics:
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
        frozenset(ENTITY_SUBTYPES),
        "subtype",
    )
    by_subtype: dict[EntitySubtype, EntityMetrics] = {}
    for sub_type in ENTITY_SUBTYPES:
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
    _validate_metric_consistency(metrics)
    gate_metrics(metrics)
    return metrics


def _validate_model_card(path: Path) -> None:
    try:
        model_card = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError("model card is missing") from error
    if not model_card.strip() or SYNTHETIC_RESULTS_LIMITATION not in model_card:
        raise ValueError("model card must contain the synthetic-results limitation")


def verify_artifact(path: Path) -> LoadedArtifact:
    loaded = load_artifact(path)
    load_metrics(path / "metrics.json")
    _validate_model_card(path / "model-card.md")
    return loaded


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m piisser_ml.artifacts")
    subparsers = parser.add_subparsers(required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("artifact_root", type=Path)
    arguments = parser.parse_args(argv)
    verify_artifact(arguments.artifact_root)


if __name__ == "__main__":
    main()
