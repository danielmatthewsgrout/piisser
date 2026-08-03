import hashlib
import json
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import tensorflow as tf
from keras_hub.models import BertTokenizer

import piisser_ml.artifacts as artifacts_module
from piisser_ml.artifacts import load_artifact
from piisser_ml.bio import TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, ArtifactManifest

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*unexpected keyword argument.*:DeprecationWarning"
)

LOCAL_VOCABULARY = (
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "meet",
    "ada",
    "love",
    "##lace",
    ".",
)
VOCABULARY_BYTES = ("\n".join(LOCAL_VOCABULARY) + "\n").encode()
VOCABULARY_SHA256 = hashlib.sha256(VOCABULARY_BYTES).hexdigest()
SYNTHETIC_RESULTS_LIMITATION = (
    "Evaluation uses synthetic data only; results do not establish performance "
    "on real-world personal data."
)


def metadata_json(
    vocabulary_sha256: str = VOCABULARY_SHA256,
    vocabulary_size: int = len(LOCAL_VOCABULARY),
    **extra: object,
) -> str:
    return json.dumps(
        {
            "vocabulary_sha256": vocabulary_sha256,
            "vocabulary_size": vocabulary_size,
            **extra,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


class _ArtifactModule(tf.Module):
    def __init__(self, metadata: str = metadata_json()) -> None:
        super().__init__()
        self._metadata = metadata

    @tf.function(input_signature=[], autograph=False)
    def artifact_metadata(self) -> tf.Tensor:
        return tf.constant(self._metadata)


class _ServingModule(_ArtifactModule):
    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 128), dtype=tf.int32, name="token_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="segment_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="padding_mask"),
        ],
        autograph=False,
    )
    def serve(
        self,
        token_ids: tf.Tensor,
        segment_ids: tf.Tensor,
        padding_mask: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        del segment_ids, padding_mask
        outside = tf.zeros_like(token_ids)
        return {"logits": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


class _WrongInputModule(_ArtifactModule):
    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 128), dtype=tf.int32, name="token_ids"),
        ],
        autograph=False,
    )
    def serve(self, token_ids: tf.Tensor) -> dict[str, tf.Tensor]:
        outside = tf.zeros_like(token_ids)
        return {"logits": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


class _WrongOutputModule(_ArtifactModule):
    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 128), dtype=tf.int32, name="token_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="segment_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="padding_mask"),
        ],
        autograph=False,
    )
    def serve(
        self,
        token_ids: tf.Tensor,
        segment_ids: tf.Tensor,
        padding_mask: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        del segment_ids, padding_mask
        outside = tf.zeros_like(token_ids)
        return {"scores": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


class _EmbeddingRangeModule(_ArtifactModule):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = tf.Variable(
            tf.zeros((len(LOCAL_VOCABULARY) - 1, 1), dtype=tf.float32),
            trainable=False,
        )

    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 128), dtype=tf.int32, name="token_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="segment_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="padding_mask"),
        ],
        autograph=False,
    )
    def serve(
        self,
        token_ids: tf.Tensor,
        segment_ids: tf.Tensor,
        padding_mask: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        del segment_ids, padding_mask
        gathered = tf.gather(self.embedding, token_ids)
        outside = tf.cast(gathered[..., 0], tf.int32)
        return {"logits": tf.one_hot(outside, depth=len(TAGS), dtype=tf.float32)}


class _NonFiniteModule(_ArtifactModule):
    @tf.function(
        input_signature=[
            tf.TensorSpec((None, 128), dtype=tf.int32, name="token_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="segment_ids"),
            tf.TensorSpec((None, 128), dtype=tf.int32, name="padding_mask"),
        ],
        autograph=False,
    )
    def serve(
        self,
        token_ids: tf.Tensor,
        segment_ids: tf.Tensor,
        padding_mask: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        del segment_ids, padding_mask
        shape = tf.concat(
            (tf.shape(token_ids), tf.constant((len(TAGS),), dtype=tf.int32)),
            axis=0,
        )
        return {"logits": tf.fill(shape, tf.constant(float("nan"), tf.float32))}


def manifest_data() -> dict[str, object]:
    return {
        "schema_version": 3,
        "preset": "bert_small_en_uncased",
        "sequence_length": 128,
        "token_overlap": 32,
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
            sub_type: {"precision": 0.95, "recall": 0.95, "f1": 0.95}
            for sub_type in ENTITY_SUBTYPES
        },
    }


def write_metrics(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_load_metrics_requires_exact_subtype_keys(tmp_path: Path) -> None:
    data = metrics_data()
    data["by_subtype"].pop("url")
    write_metrics(tmp_path / "metrics.json", data)

    with pytest.raises(ValueError, match="subtype metrics fields"):
        artifacts_module.load_metrics(tmp_path / "metrics.json")


def write_model_artifact(path: Path, module: tf.Module) -> None:
    tf.saved_model.save(module, path / "model", signatures={"serve": module.serve})
    (path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
    write_manifest(path / "manifest.json", manifest_data())


@pytest.fixture(scope="module")
def saved_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("saved-model") / "model"
    module = _ServingModule()
    tf.saved_model.save(module, path, signatures={"serve": module.serve})
    return path


@pytest.fixture
def artifact_dir(tmp_path: Path, saved_model_dir: Path) -> Path:
    shutil.copytree(saved_model_dir, tmp_path / "model")
    (tmp_path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
    write_manifest(tmp_path / "manifest.json", manifest_data())
    (tmp_path / "model-card.md").write_text(
        SYNTHETIC_RESULTS_LIMITATION,
        encoding="utf-8",
    )
    return tmp_path


def test_load_artifact_returns_frozen_manifest_signature_and_local_tokenizer(
    artifact_dir: Path,
) -> None:
    loaded = load_artifact(artifact_dir)

    assert loaded.manifest == ArtifactManifest(
        schema_version=3,
        preset="bert_small_en_uncased",
        sequence_length=128,
        token_overlap=32,
        vocabulary_sha256=VOCABULARY_SHA256,
        tags=TAGS,
        training_seed=20260802,
    )
    with pytest.raises(FrozenInstanceError):
        loaded.manifest = loaded.manifest
    assert loaded.tokenizer.get_vocabulary() == list(LOCAL_VOCABULARY)
    positional, keyword = loaded.signature.structured_input_signature
    assert positional == ()
    assert set(keyword) == {"token_ids", "segment_ids", "padding_mask"}
    inputs = {
        name: tf.zeros((1, 128), dtype=tf.int32)
        for name in ("token_ids", "segment_ids", "padding_mask")
    }
    outputs = loaded.signature(**inputs)
    assert set(outputs) == {"logits"}
    assert outputs["logits"].shape == (1, 128, len(TAGS))


def test_load_artifact_never_fetches_a_preset(
    artifact_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: object, **__: object) -> BertTokenizer:
        raise AssertionError("production loading must not fetch a preset")

    monkeypatch.setattr(BertTokenizer, "from_preset", fail)

    loaded = load_artifact(artifact_dir)

    assert loaded.tokenizer.get_vocabulary() == list(LOCAL_VOCABULARY)


def test_load_artifact_rejects_missing_model_binding(tmp_path: Path) -> None:
    module = _ServingModule()
    module.artifact_metadata = None
    write_model_artifact(tmp_path, module)

    with pytest.raises(ValueError, match="metadata"):
        load_artifact(tmp_path)


@pytest.mark.parametrize(
    "metadata",
    (
        "not-json",
        json.dumps({"vocabulary_sha256": VOCABULARY_SHA256}),
        metadata_json(unexpected=True),
        metadata_json(vocabulary_size=True),
    ),
)
def test_load_artifact_rejects_malformed_model_binding(
    tmp_path: Path,
    metadata: str,
) -> None:
    write_model_artifact(tmp_path, _ServingModule(metadata=metadata))

    with pytest.raises(ValueError, match="metadata"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_model_vocabulary_checksum_mismatch(
    tmp_path: Path,
) -> None:
    write_model_artifact(
        tmp_path,
        _ServingModule(metadata=metadata_json(vocabulary_sha256="0" * 64)),
    )

    with pytest.raises(ValueError, match="checksum"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_model_vocabulary_size_mismatch(
    tmp_path: Path,
) -> None:
    write_model_artifact(
        tmp_path,
        _ServingModule(
            metadata=metadata_json(vocabulary_size=len(LOCAL_VOCABULARY) - 1)
        ),
    )

    with pytest.raises(ValueError, match="size"):
        load_artifact(tmp_path)


def test_load_artifact_canary_rejects_small_embedding_range(
    tmp_path: Path,
) -> None:
    write_model_artifact(tmp_path, _EmbeddingRangeModule())

    with pytest.raises(ValueError, match="canary"):
        load_artifact(tmp_path)


def test_load_artifact_canary_rejects_non_finite_logits(tmp_path: Path) -> None:
    write_model_artifact(tmp_path, _NonFiniteModule())

    with pytest.raises(ValueError, match="finite"):
        load_artifact(tmp_path)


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
        ("schema_version", 1, "schema version"),
        ("schema_version", True, "schema version"),
        ("preset", "bert_tiny_en_uncased", "preset"),
        ("preset", 2, "preset"),
        ("sequence_length", 127, "sequence length"),
        ("sequence_length", True, "sequence length"),
        ("token_overlap", 31, "token overlap"),
        ("token_overlap", True, "token overlap"),
        ("vocabulary_sha256", "A" * 64, "vocabulary checksum"),
        (
            "tags",
            ["O", "B-ADDRESS", "I-ADDRESS", "B-PERSON", "I-PERSON"],
            "tags",
        ),
        ("tags", "O", "tags"),
        ("training_seed", True, "training seed"),
        ("training_seed", -1, "training seed"),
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


def test_load_artifact_rejects_vocabulary_checksum_mismatch(
    artifact_dir: Path,
) -> None:
    (artifact_dir / "vocabulary.txt").write_bytes(VOCABULARY_BYTES + b"extra\n")

    with pytest.raises(ValueError, match="vocabulary checksum"):
        load_artifact(artifact_dir)


def test_load_artifact_rejects_missing_vocabulary(artifact_dir: Path) -> None:
    (artifact_dir / "vocabulary.txt").unlink()

    with pytest.raises(ValueError, match="vocabulary"):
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
  "schema_version": 3,
  "preset": "bert_small_en_uncased",
  "sequence_length": 128,
  "token_overlap": 32,
  "vocabulary_sha256": "{VOCABULARY_SHA256}",
  "tags": {json.dumps(list(TAGS))},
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
    (tmp_path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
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
    (tmp_path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="signature names"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_wrong_serve_inputs(tmp_path: Path) -> None:
    module = _WrongInputModule()
    tf.saved_model.save(
        module,
        tmp_path / "model",
        signatures={"serve": module.serve},
    )
    (tmp_path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="inputs"):
        load_artifact(tmp_path)


def test_load_artifact_rejects_wrong_serve_outputs(tmp_path: Path) -> None:
    module = _WrongOutputModule()
    tf.saved_model.save(
        module,
        tmp_path / "model",
        signatures={"serve": module.serve},
    )
    (tmp_path / "vocabulary.txt").write_bytes(VOCABULARY_BYTES)
    write_manifest(tmp_path / "manifest.json", manifest_data())

    with pytest.raises(ValueError, match="logits output"):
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


@pytest.mark.parametrize("value", (-0.01, 1.01))
def test_verify_artifact_rejects_metrics_outside_probability_range(
    artifact_dir: Path,
    value: float,
) -> None:
    metrics = metrics_data()
    metrics["by_subtype"]["person"]["precision"] = value
    write_metrics(artifact_dir / "metrics.json", metrics)

    with pytest.raises(ValueError, match="between 0 and 1"):
        artifacts_module.verify_artifact(artifact_dir)


def test_verify_artifact_rejects_inconsistent_subtype_f1(
    artifact_dir: Path,
) -> None:
    metrics = metrics_data()
    metrics["by_subtype"]["person"]["f1"] = 0.94
    write_metrics(artifact_dir / "metrics.json", metrics)

    with pytest.raises(ValueError, match="person F1"):
        artifacts_module.verify_artifact(artifact_dir)


def test_verify_artifact_rejects_inconsistent_macro_metrics(
    artifact_dir: Path,
) -> None:
    metrics = metrics_data()
    metrics["macro_recall"] = 0.94
    write_metrics(artifact_dir / "metrics.json", metrics)

    with pytest.raises(ValueError, match="macro recall"):
        artifacts_module.verify_artifact(artifact_dir)


@pytest.mark.parametrize("model_card", (None, "", "No limitation disclosed."))
def test_verify_artifact_rejects_invalid_model_card(
    artifact_dir: Path,
    model_card: str | None,
) -> None:
    write_metrics(artifact_dir / "metrics.json", metrics_data())
    path = artifact_dir / "model-card.md"
    if model_card is None:
        path.unlink()
    else:
        path.write_text(model_card, encoding="utf-8")

    with pytest.raises(ValueError, match="model card"):
        artifacts_module.verify_artifact(artifact_dir)


def test_artifact_main_verifies_requested_root(artifact_dir: Path) -> None:
    write_metrics(artifact_dir / "metrics.json", metrics_data())

    artifacts_module.main(["verify", str(artifact_dir)])


@pytest.mark.parametrize("arguments", ([], ["unknown"]))
def test_artifact_main_requires_verify_subcommand(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        artifacts_module.main(arguments)

    assert raised.value.code == 2
