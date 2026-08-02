from dataclasses import dataclass
from typing import Literal

EntitySubtype = Literal["person", "address"]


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
    window_size: int
    overlap: int
    vocabulary_sha256: str
    tags: tuple[str, ...]
    training_seed: int

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1")
