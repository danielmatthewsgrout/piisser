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


def test_manifest_rejects_legacy_schema() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        ArtifactManifest(
            schema_version=1,
            preset="bert_small_en_uncased",
            sequence_length=128,
            token_overlap=32,
            vocabulary_sha256="a" * 64,
            tags=("O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS"),
            training_seed=20260802,
        )
