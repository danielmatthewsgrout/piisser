from piisser_ml.bio import TAGS, TAG_TO_ID
from piisser_ml.domain import ENTITY_SUBTYPES, ArtifactManifest


EXPECTED_SUBTYPES = (
    "person",
    "address",
    "email",
    "phone",
    "ip_address",
    "payment_card",
    "ssn",
    "date_of_birth",
    "passport",
    "drivers_license",
    "iban",
    "username",
    "url",
)


def test_entity_subtypes_match_kitchen_sink() -> None:
    assert ENTITY_SUBTYPES == EXPECTED_SUBTYPES


def test_bio_tags_cover_every_subtype() -> None:
    expected = ("O",)
    for sub_type in EXPECTED_SUBTYPES:
        expected += (f"B-{sub_type.upper()}", f"I-{sub_type.upper()}")
    assert TAGS == expected
    assert len(TAGS) == 27
    assert TAG_TO_ID["B-DATE_OF_BIRTH"] == TAGS.index("B-DATE_OF_BIRTH")


def test_manifest_requires_schema_version_3() -> None:
    tags = TAGS
    digest = "a" * 64
    ArtifactManifest(
        schema_version=3,
        preset="bert_small_en_uncased",
        sequence_length=128,
        token_overlap=32,
        vocabulary_sha256=digest,
        tags=tags,
        training_seed=1,
    )
    try:
        ArtifactManifest(
            schema_version=2,
            preset="bert_small_en_uncased",
            sequence_length=128,
            token_overlap=32,
            vocabulary_sha256=digest,
            tags=tags,
            training_seed=1,
        )
    except ValueError as exc:
        assert "schema_version" in str(exc)
    else:
        raise AssertionError("expected schema_version rejection")
