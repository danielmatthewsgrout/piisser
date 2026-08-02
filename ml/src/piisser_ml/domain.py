import re
from dataclasses import dataclass
from typing import Literal

EntitySubtype = Literal["person", "address"]
_ARTIFACT_TAGS = ("O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS")


@dataclass(frozen=True, slots=True)
class LabeledSpan:
    sub_type: EntitySubtype
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("span must be non-empty and ordered")


@dataclass(frozen=True, slots=True)
class DetectedSpan:
    sub_type: EntitySubtype
    start: int
    end: int
    confidence: float


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    spans: tuple[LabeledSpan, ...]


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    schema_version: int
    preset: str
    sequence_length: int
    token_overlap: int
    vocabulary_sha256: str
    tags: tuple[str, ...]
    training_seed: int

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 2:
            raise ValueError("schema_version must be 2")
        if self.preset != "bert_small_en_uncased":
            raise ValueError("preset must be bert_small_en_uncased")
        if type(self.sequence_length) is not int or self.sequence_length != 128:
            raise ValueError("sequence_length must be 128")
        if type(self.token_overlap) is not int or self.token_overlap != 32:
            raise ValueError("token_overlap must be 32")
        if (
            not isinstance(self.vocabulary_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.vocabulary_sha256) is None
        ):
            raise ValueError("vocabulary_sha256 must be a lowercase SHA-256")
        if type(self.tags) is not tuple or self.tags != _ARTIFACT_TAGS:
            raise ValueError("tags must match the production BIO tags")
        if type(self.training_seed) is not int or self.training_seed < 0:
            raise ValueError("training_seed must be a non-negative integer")
