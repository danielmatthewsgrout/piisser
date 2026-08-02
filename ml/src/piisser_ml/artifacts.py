from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorflow as tf

from piisser_ml.bio import TAGS
from piisser_ml.domain import ArtifactManifest

VOCABULARY_SHA256 = hashlib.sha256(bytes(range(128))).hexdigest()
_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "window_size",
        "overlap",
        "vocabulary_sha256",
        "tags",
        "training_seed",
    }
)


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    manifest: ArtifactManifest
    signature: tf.types.experimental.ConcreteFunction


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
    if schema_version != 1:
        raise ValueError("unsupported schema version")
    window_size = _require_integer(data, "window_size")
    if window_size != 512:
        raise ValueError("unsupported window size")
    overlap = _require_integer(data, "overlap")
    if overlap != 128:
        raise ValueError("unsupported overlap")

    vocabulary_sha256 = data["vocabulary_sha256"]
    if vocabulary_sha256 != VOCABULARY_SHA256:
        raise ValueError("vocabulary checksum mismatch")
    raw_tags = data["tags"]
    if not isinstance(raw_tags, list) or tuple(raw_tags) != TAGS:
        raise ValueError("artifact tags do not match")
    training_seed = _require_integer(data, "training_seed")

    return ArtifactManifest(
        schema_version=schema_version,
        window_size=window_size,
        overlap=overlap,
        vocabulary_sha256=vocabulary_sha256,
        tags=tuple(raw_tags),
        training_seed=training_seed,
    )


def _validate_signature(
    signature: tf.types.experimental.ConcreteFunction,
) -> None:
    positional, keyword = signature.structured_input_signature
    if positional != () or set(keyword) != {"characters"}:
        raise ValueError("serve signature must define a characters input")
    characters = keyword["characters"]
    if characters.shape != tf.TensorShape((None, 512)) or characters.dtype != tf.int32:
        raise ValueError("serve signature characters input is invalid")

    outputs = signature.structured_outputs
    if not isinstance(outputs, Mapping) or set(outputs) != {"logits"}:
        raise ValueError("serve signature must define logits output")
    logits = outputs["logits"]
    if (
        logits.shape != tf.TensorShape((None, 512, len(TAGS)))
        or logits.dtype != tf.float32
    ):
        raise ValueError("serve signature logits output is invalid")


def load_artifact(path: Path) -> LoadedArtifact:
    manifest = _read_manifest(path / "manifest.json")
    saved_model = tf.saved_model.load(str(path / "model"))
    if set(saved_model.signatures) != {"serve"}:
        raise ValueError(
            "SavedModel signature names must be exactly the serve signature"
        )
    signature = saved_model.signatures["serve"]
    _validate_signature(signature)
    return LoadedArtifact(manifest=manifest, signature=signature)
