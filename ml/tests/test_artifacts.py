import hashlib
import json
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import tensorflow as tf

import piisser_ml.artifacts as artifacts_module
from piisser_ml.artifacts import VOCABULARY_SHA256, load_artifact
from piisser_ml.bio import TAGS
from piisser_ml.domain import ArtifactManifest

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*unexpected keyword argument.*:DeprecationWarning"
)


class _ServingModule(tf.Module):
    @tf.function(
        input_signature=[tf.TensorSpec((None, 512), dtype=tf.int32, name="characters")],
        autograph=False,
    )
    def serve(self, characters: tf.Tensor) -> dict[str, tf.Tensor]:
        outside = tf.zeros_like(characters)
        return {"logits": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


class _WrongInputModule(tf.Module):
    @tf.function(
        input_signature=[tf.TensorSpec((None, 512), dtype=tf.int32, name="tokens")],
        autograph=False,
    )
    def serve(self, tokens: tf.Tensor) -> dict[str, tf.Tensor]:
        outside = tf.zeros_like(tokens)
        return {"logits": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


def manifest_data() -> dict[str, object]:
    return {
        "schema_version": 1,
        "window_size": 512,
        "overlap": 128,
        "vocabulary_sha256": VOCABULARY_SHA256,
        "tags": list(TAGS),
        "training_seed": 20260802,
    }


def write_manifest(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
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


def write_metrics(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def saved_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("saved-model") / "model"
    module = _ServingModule()
    tf.saved_model.save(module, path, signatures={"serve": module.serve})
    return path


@pytest.fixture
def artifact_dir(tmp_path: Path, saved_model_dir: Path) -> Path:
    shutil.copytree(saved_model_dir, tmp_path / "model")
    write_manifest(tmp_path / "manifest.json", manifest_data())
    return tmp_path


def test_vocabulary_checksum_covers_the_ascii_encoding_contract() -> None:
    assert VOCABULARY_SHA256 == hashlib.sha256(bytes(range(128))).hexdigest()


def test_load_artifact_returns_frozen_manifest_and_signature(
    artifact_dir: Path,
) -> None:
    loaded = load_artifact(artifact_dir)

    assert loaded.manifest == ArtifactManifest(
        schema_version=1,
        window_size=512,
        overlap=128,
        vocabulary_sha256=VOCABULARY_SHA256,
        tags=TAGS,
        training_seed=20260802,
    )
    with pytest.raises(FrozenInstanceError):
        loaded.manifest = loaded.manifest
    positional, keyword = loaded.signature.structured_input_signature
    assert positional == ()
    assert set(keyword) == {"characters"}
    outputs = loaded.signature(characters=tf.zeros((1, 512), dtype=tf.int32))
    assert set(outputs) == {"logits"}
    assert outputs["logits"].shape == (1, 512, len(TAGS))


def test_load_artifact_rejects_unknown_manifest_fields(
    artifact_dir: Path,
) -> None:
    data = manifest_data()
    data["unexpected"] = True
    write_manifest(artifact_dir / "manifest.json", data)

    with pytest.raises(ValueError, match="unknown manifest fields"):
        load_artifact(artifact_dir)


def test_load_artifact_rejects_missing_manifest_fields(
    artifact_dir: Path,
) -> None:
    data = manifest_data()
    del data["training_seed"]
    write_manifest(artifact_dir / "manifest.json", data)

    with pytest.raises(ValueError, match="missing manifest fields"):
        load_artifact(artifact_dir)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("schema_version", 2, "schema version"),
        ("window_size", 511, "window size"),
        ("overlap", 127, "overlap"),
        ("vocabulary_sha256", "0" * 64, "vocabulary checksum"),
        (
            "tags",
            ["O", "B-ADDRESS", "I-ADDRESS", "B-PERSON", "I-PERSON"],
            "tags",
        ),
        ("training_seed", True, "training seed"),
    ),
)
def test_load_artifact_rejects_invalid_manifest_values(
    artifact_dir: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    data = manifest_data()
    data[field] = value
    write_manifest(artifact_dir / "manifest.json", data)

    with pytest.raises(ValueError, match=message):
        load_artifact(artifact_dir)


def test_load_artifact_rejects_non_object_manifest(
    artifact_dir: Path,
) -> None:
    write_manifest(artifact_dir / "manifest.json", [])

    with pytest.raises(TypeError, match="JSON object"):
        load_artifact(artifact_dir)


def test_load_artifact_rejects_duplicate_manifest_fields(
    artifact_dir: Path,
) -> None:
    (artifact_dir / "manifest.json").write_text(
        f"""
{{
  "schema_version": 1,
  "window_size": 512,
  "overlap": 128,
  "vocabulary_sha256": "{VOCABULARY_SHA256}",
  "tags": ["O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS"],
  "training_seed": 1,
  "training_seed": 2
}}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate manifest field"):
        load_artifact(artifact_dir)


def test_load_artifact_rejects_missing_serve_signature(
    tmp_path: Path,
) -> None:
    module = _ServingModule()
    tf.saved_model.save(
        module,
        tmp_path / "model",
        signatures={"predict": module.serve},
    )
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="serve signature"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_extra_saved_model_signatures(
    tmp_path: Path,
) -> None:
    module = _ServingModule()
    tf.saved_model.save(
        module,
        tmp_path / "model",
        signatures={"serve": module.serve, "predict": module.serve},
    )
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="signature names"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_wrong_serve_input_name(
    tmp_path: Path,
) -> None:
    module = _WrongInputModule()
    tf.saved_model.save(
        module,
        tmp_path / "model",
        signatures={"serve": module.serve},
    )
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="characters input"):
        load_artifact(tmp_path)


def test_verify_artifact_loads_model_and_accepts_release_metrics(
    artifact_dir: Path,
) -> None:
    write_metrics(artifact_dir / "metrics.json", metrics_data())

    loaded = artifacts_module.verify_artifact(artifact_dir)

    assert loaded.manifest.training_seed == 20260802


def test_verify_artifact_rejects_metrics_below_release_gate(
    artifact_dir: Path,
) -> None:
    metrics = metrics_data()
    metrics["macro_precision"] = 0.89
    write_metrics(artifact_dir / "metrics.json", metrics)

    with pytest.raises(ValueError, match="macro precision"):
        artifacts_module.verify_artifact(artifact_dir)


def test_artifact_main_verifies_requested_root(artifact_dir: Path) -> None:
    write_metrics(artifact_dir / "metrics.json", metrics_data())

    artifacts_module.main(["verify", str(artifact_dir)])


@pytest.mark.parametrize("arguments", ([], ["unknown"]))
def test_artifact_main_requires_verify_subcommand(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        artifacts_module.main(arguments)

    assert raised.value.code == 2
