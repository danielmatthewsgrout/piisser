from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from random import Random
from string import Formatter
from typing import Literal

import numpy as np

from piisser_ml.bio import encode_bio
from piisser_ml.domain import EntitySubtype, Example, LabeledSpan

Split = Literal["train", "validation", "test"]

MAX_EXAMPLE_BYTES = 512

TRAIN_PERSONS = tuple(
    f"{first_name} {last_name}"
    for last_name in ("Archer", "Bennett", "Carter")
    for first_name in (
        "Amelia",
        "Benjamin",
        "Clara",
        "Daniel",
        "Evelyn",
        "Felix",
        "Grace",
        "Hugo",
        "Iris",
        "Julian",
    )
)

VALIDATION_PERSONS = tuple(
    f"{first_name} {last_name}"
    for last_name in ("Dalton", "Ellis", "Foster")
    for first_name in (
        "Keira",
        "Liam",
        "Maya",
        "Nolan",
        "Opal",
        "Peter",
        "Quinn",
        "Rosa",
        "Simon",
        "Tessa",
    )
)

TEST_PERSONS = tuple(
    f"{first_name} {last_name}"
    for last_name in ("Glover", "Hayes", "Irving")
    for first_name in (
        "Uma",
        "Victor",
        "Willow",
        "Xavier",
        "Yara",
        "Zane",
        "Audrey",
        "Blake",
        "Celeste",
        "Dominic",
    )
)

TRAIN_ADDRESSES = tuple(
    f"{number} {street}"
    for number in ("101", "203", "307")
    for street in (
        "Alder Lane",
        "Birch Road",
        "Cedar Avenue",
        "Dovetail Street",
        "Elm Court",
        "Fir Way",
        "Grove Place",
        "Hawthorn Drive",
        "Ivy Terrace",
        "Juniper Close",
    )
)

VALIDATION_ADDRESSES = tuple(
    f"{number} {street}"
    for number in ("409", "503", "607")
    for street in (
        "Kingfisher Lane",
        "Laurel Road",
        "Meadow Avenue",
        "Northgate Street",
        "Orchard Court",
        "Pine Way",
        "Quarry Place",
        "Rowan Drive",
        "Sycamore Terrace",
        "Thistle Close",
    )
)

TEST_ADDRESSES = tuple(
    f"{number} {street}"
    for number in ("709", "811", "907")
    for street in (
        "Union Lane",
        "Valley Road",
        "Willow Avenue",
        "Xenon Street",
        "Yew Court",
        "Zephyr Way",
        "Amber Place",
        "Beacon Drive",
        "Copper Terrace",
        "Driftwood Close",
    )
)

TRAIN_TEMPLATES = (
    "Please contact {person}.",
    "Send the package to {address}.",
    "{person} moved to {address}.",
    "Attendee: {person}\nDelivery: {address}",
)

VALIDATION_TEMPLATES = (
    "The booking belongs to {person}.",
    "Our destination is {address}.",
    "Recipient {person}; location {address}.",
)

TEST_TEMPLATES = (
    "Record holder {person}.",
    "Use this postal address: {address}.",
    "{person} can be reached by post at {address}.",
)

TRAIN_HARD_NEGATIVES = (
    "Main Street is closed.",
    "The address field is empty.",
    "Person count: 12.",
    "Ada is a programming language.",
)

VALIDATION_HARD_NEGATIVES = (
    "Oak Avenue is blocked.",
    "No destination was provided.",
    "Guest total: 12.",
    "Python is a programming language.",
)

TEST_HARD_NEGATIVES = (
    "River Road is under repair.",
    "The postal field is blank.",
    "Record count: 12.",
    "Ruby is a programming language.",
)


@dataclass(frozen=True, slots=True)
class _TemplatePartition:
    positive: tuple[str, ...]
    hard_negative: tuple[str, ...]


_PERSON_POOLS: dict[Split, tuple[str, ...]] = {
    "train": TRAIN_PERSONS,
    "validation": VALIDATION_PERSONS,
    "test": TEST_PERSONS,
}

_ADDRESS_POOLS: dict[Split, tuple[str, ...]] = {
    "train": TRAIN_ADDRESSES,
    "validation": VALIDATION_ADDRESSES,
    "test": TEST_ADDRESSES,
}

_TEMPLATE_PARTITIONS: dict[Split, _TemplatePartition] = {
    "train": _TemplatePartition(TRAIN_TEMPLATES, TRAIN_HARD_NEGATIVES),
    "validation": _TemplatePartition(
        VALIDATION_TEMPLATES,
        VALIDATION_HARD_NEGATIVES,
    ),
    "test": _TemplatePartition(TEST_TEMPLATES, TEST_HARD_NEGATIVES),
}

_FORMATTER = Formatter()


def _shuffled_cycle(values: tuple[str, ...], random: Random) -> Iterator[str]:
    while True:
        shuffled = list(values)
        random.shuffle(shuffled)
        yield from shuffled


def _render_template(
    template: str,
    people: Iterator[str],
    addresses: Iterator[str],
) -> Example:
    parts: list[str] = []
    spans: list[LabeledSpan] = []
    offset = 0

    for literal, field_name, _, _ in _FORMATTER.parse(template):
        parts.append(literal)
        offset += len(literal.encode("ascii"))
        if field_name is None:
            continue

        sub_type: EntitySubtype
        if field_name == "person":
            sub_type = "person"
            value = next(people)
        elif field_name == "address":
            sub_type = "address"
            value = next(addresses)
        else:
            raise ValueError(f"unknown template field: {field_name}")

        start = offset
        parts.append(value)
        offset += len(value.encode("ascii"))
        spans.append(LabeledSpan(sub_type, start, offset))

    return Example("".join(parts), tuple(spans))


def generate_examples(split: Split, count: int, seed: int) -> tuple[Example, ...]:
    if split not in _TEMPLATE_PARTITIONS:
        raise ValueError(f"unknown split: {split}")
    if count < 0:
        raise ValueError("count must be non-negative")

    partition = _TEMPLATE_PARTITIONS[split]
    schedule = _shuffled_cycle(
        partition.positive + partition.hard_negative,
        Random(seed),
    )
    people = _shuffled_cycle(_PERSON_POOLS[split], Random(seed + 1))
    addresses = _shuffled_cycle(_ADDRESS_POOLS[split], Random(seed + 2))
    examples: list[Example] = []

    for _ in range(count):
        pattern = next(schedule)
        if pattern in partition.hard_negative:
            examples.append(Example(pattern, ()))
        else:
            examples.append(_render_template(pattern, people, addresses))

    return tuple(examples)


def training_arrays(
    examples: Iterable[Example],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    items = tuple(examples)
    shape = (len(items), MAX_EXAMPLE_BYTES)
    characters = np.zeros(shape, dtype=np.int32)
    labels = np.zeros(shape, dtype=np.int32)
    sample_weights = np.zeros(shape, dtype=np.float32)

    for row, example in enumerate(items):
        encoded_text = example.text.encode("ascii")
        length = len(encoded_text)
        if length > MAX_EXAMPLE_BYTES:
            raise ValueError("example exceeds 512 bytes")

        characters[row, :length] = np.fromiter(
            (ord(character) + 1 for character in example.text),
            dtype=np.int32,
            count=length,
        )
        labels[row, :length] = encode_bio(example.text, example.spans)
        sample_weights[row, :length] = 1.0

    return characters, labels, sample_weights
