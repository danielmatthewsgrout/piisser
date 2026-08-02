from collections.abc import Iterator
from dataclasses import dataclass
from random import Random
from string import Formatter, ascii_uppercase
from typing import Literal

from piisser_ml.domain import EntitySubtype, Example, LabeledSpan

Split = Literal["train", "validation", "test"]
ExampleKind = Literal[
    "person_only",
    "address_only",
    "person_before_address",
    "address_before_person",
    "person_negative",
    "address_negative",
    "label_negative",
    "mixed_negative",
]

MAX_EXAMPLE_BYTES = 512

_EXAMPLE_KINDS: tuple[ExampleKind, ...] = (
    "person_only",
    "address_only",
    "person_before_address",
    "address_before_person",
    "person_negative",
    "address_negative",
    "label_negative",
    "mixed_negative",
)
_PERSON_ENDINGS = {
    "train": ("lden", "riar", "amille", "orian", "velyn", "elix"),
    "validation": ("ster", "eatrix", "edric", "ahlia", "mmett", "reya"),
    "test": ("rden", "lythe", "assian", "elphine", "verett", "iora"),
}
_PERSON_MIDDLES = {
    "train": ("Merit", "North", "Robin", "Vale", "Winter", "Young"),
    "validation": ("Bright", "Clover", "Dawn", "Ember", "Field", "Glen"),
    "test": ("Harbor", "Indigo", "Juniper", "Kindle", "Lumen", "Morrow"),
}
_PERSON_LAST_NAMES = {
    "train": (
        "Alder",
        "Bracken",
        "Cinder",
        "Dapple",
        "Everly",
        "Farrow",
        "Garner",
        "Hollis",
        "Ingram",
        "Jasper",
        "Kersey",
        "Linden",
    ),
    "validation": (
        "Marlow",
        "Nettle",
        "Ormond",
        "Pritchard",
        "Quill",
        "Redfern",
        "Sable",
        "Tolland",
        "Underwood",
        "Vesper",
        "Whitcomb",
        "Yardley",
    ),
    "test": (
        "Zephyr",
        "Bellamy",
        "Crowther",
        "Dunmore",
        "Easton",
        "Fairchild",
        "Goodwin",
        "Hartley",
        "Iverson",
        "Jarrow",
        "Kingsley",
        "Lockwood",
    ),
}
_ADDRESS_STEMS = {
    "train": ("Alder", "Birch", "Cedar", "Dovetail", "Elmwood", "Foxglove"),
    "validation": (
        "Granite",
        "Heather",
        "Ironwood",
        "Kingfisher",
        "Laurel",
        "Meadow",
    ),
    "test": (
        "Northstar",
        "Orchard",
        "Primrose",
        "Quarry",
        "Rowan",
        "Sycamore",
    ),
}
_ADDRESS_NUMBER_ENDINGS = {
    "train": ("", "2", "34", "567", "8", "90"),
    "validation": ("", "3", "45", "678", "9", "01"),
    "test": ("", "4", "56", "789", "0", "12"),
}
_ADDRESS_SUFFIXES = ("Lane", "Road", "Street", "Avenue", "Drive", "Court")
_ADDRESS_UNITS = ("", " Unit A", " Suite 2", " Apartment 3", " Floor 4", " Building B")
_CONTEXT_WORDS = {
    "train": ("alpha", "amber", "apricot", "aspen", "atlas", "acorn"),
    "validation": ("beta", "bronze", "basil", "brook", "beacon", "breeze"),
    "test": ("gamma", "gold", "ginger", "grove", "galaxy", "garnet"),
}
_NEGATIVE_NAMES = {
    "train": (
        "Copper Delta",
        "Forest Granite",
        "Harbor Indigo",
        "Jade Kernel",
        "Lunar Mosaic",
        "Noble Orbit",
        "Prairie Quartz",
        "Rustic Summit",
    ),
    "validation": (
        "Silver Timber",
        "Umber Violet",
        "Woven Xylem",
        "Yellow Zenith",
        "Autumn Brook",
        "Crystal Dune",
        "Echo Flint",
        "Golden Hollow",
    ),
    "test": (
        "Ivory Junction",
        "Kindred Lagoon",
        "Mellow Nectar",
        "Opal Plateau",
        "Quiet Ridge",
        "Saffron Tundra",
        "Urban Valley",
        "Winter Yonder",
    ),
}
_NEGATIVE_STREETS = {
    "train": (
        "Copper Lane",
        "Delta Road",
        "Forest Street",
        "Granite Avenue",
        "Harbor Drive",
        "Indigo Court",
        "Jade Way",
        "Kernel Terrace",
    ),
    "validation": (
        "Lunar Lane",
        "Mosaic Road",
        "Noble Street",
        "Orbit Avenue",
        "Prairie Drive",
        "Quartz Court",
        "Rustic Way",
        "Summit Terrace",
    ),
    "test": (
        "Timber Lane",
        "Umber Road",
        "Violet Street",
        "Woven Avenue",
        "Xylem Drive",
        "Yellow Court",
        "Zenith Way",
        "Autumn Terrace",
    ),
}


@dataclass(frozen=True, slots=True)
class _TemplatePartition:
    person_prefixes: tuple[str, ...]
    address_prefixes: tuple[str, ...]
    person_to_address_connectors: tuple[str, ...]
    address_to_person_connectors: tuple[str, ...]
    suffixes: tuple[str, ...]
    person_negatives: tuple[str, ...]
    address_negatives: tuple[str, ...]
    label_negatives: tuple[str, ...]
    mixed_negatives: tuple[str, ...]


def _build_person_pool(split: Split) -> tuple[str, ...]:
    endings = _PERSON_ENDINGS[split]
    middles = _PERSON_MIDDLES[split]
    last_names = _PERSON_LAST_NAMES[split]
    people: list[str] = []
    for initial_index, initial in enumerate(ascii_uppercase):
        for variant in range(2):
            first_name = initial + endings[(initial_index + variant) % len(endings)]
            token_count = 2 + (initial_index + variant) % 3
            last_name = last_names[(initial_index * 2 + variant) % len(last_names)]
            tokens: tuple[str, ...]
            if token_count == 2:
                tokens = (first_name, last_name)
            elif token_count == 3:
                tokens = (
                    first_name,
                    middles[(initial_index + variant) % len(middles)],
                    last_name,
                )
            else:
                tokens = (
                    first_name,
                    middles[(initial_index + variant) % len(middles)],
                    middles[(initial_index + variant + 2) % len(middles)],
                    last_name,
                )
            people.append(" ".join(tokens))
    return tuple(people)


def _build_address_pool(split: Split) -> tuple[str, ...]:
    addresses: list[str] = []
    for leading_digit in range(1, 10):
        for variant, ending in enumerate(_ADDRESS_NUMBER_ENDINGS[split]):
            number = f"{leading_digit}{ending}"
            street = _ADDRESS_STEMS[split][variant]
            suffix = _ADDRESS_SUFFIXES[variant]
            unit = _ADDRESS_UNITS[variant]
            addresses.append(f"{number} {street} {suffix}{unit}")
    return tuple(addresses)


def _connector(boundary: str, target: str, context_word: str) -> str:
    spacing = "" if boundary in {" ", "\n"} else " "
    return f"{boundary}{spacing}{target} {context_word} follows: "


def _build_partition(split: Split) -> _TemplatePartition:
    context_words = _CONTEXT_WORDS[split]
    person_prefixes = tuple(f"Person {word} record: " for word in context_words)
    address_prefixes = tuple(f"Address {word} record: " for word in context_words)
    boundaries = (".", ";", ",", " ", "\n")
    person_to_address = tuple(
        _connector(boundary, "address", context_words[index])
        for index, boundary in enumerate(boundaries)
    )
    address_to_person = tuple(
        _connector(boundary, "person", context_words[index + 1])
        for index, boundary in enumerate(boundaries)
    )
    suffixes = (
        f". {context_words[0]} filed",
        f"; {context_words[1]} archived",
        f", {context_words[2]} logged",
        f" {context_words[3]} noted",
        f"\n{context_words[4]} noted",
        "",
    )
    negative_names = _NEGATIVE_NAMES[split]
    negative_streets = _NEGATIVE_STREETS[split]
    person_negatives = tuple(
        f"Project {name} remains a category." for name in negative_names
    )
    address_negatives = tuple(
        f"Route {index + 11} {street} remains unavailable."
        for index, street in enumerate(negative_streets)
    )
    label_negatives = tuple(
        f"Person {context_words[index % 6]} field is empty; "
        f"address {context_words[(index + 2) % 6]} field is blank."
        for index in range(8)
    )
    mixed_negatives = tuple(
        f"Archive {negative_names[index]} references "
        f"{index + 21} {negative_streets[index]}."
        for index in range(8)
    )
    return _TemplatePartition(
        person_prefixes=person_prefixes,
        address_prefixes=address_prefixes,
        person_to_address_connectors=person_to_address,
        address_to_person_connectors=address_to_person,
        suffixes=suffixes,
        person_negatives=person_negatives,
        address_negatives=address_negatives,
        label_negatives=label_negatives,
        mixed_negatives=mixed_negatives,
    )


_PERSON_POOLS: dict[Split, tuple[str, ...]] = {
    split: _build_person_pool(split) for split in ("train", "validation", "test")
}
_ADDRESS_POOLS: dict[Split, tuple[str, ...]] = {
    split: _build_address_pool(split) for split in ("train", "validation", "test")
}
_TEMPLATE_PARTITIONS: dict[Split, _TemplatePartition] = {
    split: _build_partition(split) for split in ("train", "validation", "test")
}

_FORMATTER = Formatter()


def _shuffled_cycle[T](values: tuple[T, ...], random: Random) -> Iterator[T]:
    while True:
        shuffled = list(values)
        random.shuffle(shuffled)
        yield from shuffled


def _rotated_cycle[T](values: tuple[T, ...], random: Random) -> Iterator[T]:
    offset = random.randrange(len(values))
    while True:
        for index in range(len(values)):
            yield values[(offset + index) % len(values)]


def _single_entity_templates(
    prefixes: tuple[str, ...],
    suffixes: tuple[str, ...],
    field: str,
) -> tuple[str, ...]:
    return tuple(
        f"{prefixes[index // len(suffixes)]}{{{field}}}"
        f"{suffixes[index % len(suffixes)]}"
        for index in range(len(prefixes) * len(suffixes))
    )


def _paired_entity_templates(
    prefixes: tuple[str, ...],
    connectors: tuple[str, ...],
    suffixes: tuple[str, ...],
    first_field: str,
    second_field: str,
) -> tuple[str, ...]:
    combinations_per_prefix = len(connectors) * len(suffixes)
    return tuple(
        f"{prefixes[index // combinations_per_prefix]}{{{first_field}}}"
        f"{connectors[index % len(connectors)]}{{{second_field}}}"
        f"{suffixes[(index // len(connectors)) % len(suffixes)]}"
        for index in range(
            len(prefixes) * len(connectors) * len(suffixes),
        )
    )


def _templates_for_kind(
    partition: _TemplatePartition,
    kind: ExampleKind,
) -> tuple[str, ...]:
    if kind == "person_only":
        return _single_entity_templates(
            partition.person_prefixes,
            partition.suffixes,
            "person",
        )
    if kind == "address_only":
        return _single_entity_templates(
            partition.address_prefixes,
            partition.suffixes,
            "address",
        )
    if kind == "person_before_address":
        return _paired_entity_templates(
            partition.person_prefixes,
            partition.person_to_address_connectors,
            partition.suffixes,
            "person",
            "address",
        )
    if kind == "address_before_person":
        return _paired_entity_templates(
            partition.address_prefixes,
            partition.address_to_person_connectors,
            partition.suffixes,
            "address",
            "person",
        )
    if kind == "person_negative":
        return partition.person_negatives
    if kind == "address_negative":
        return partition.address_negatives
    if kind == "label_negative":
        return partition.label_negatives
    if kind == "mixed_negative":
        return partition.mixed_negatives
    raise ValueError(f"unknown example kind: {kind}")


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
    schedule = _shuffled_cycle(_EXAMPLE_KINDS, Random(seed))
    templates = {
        kind: _rotated_cycle(
            _templates_for_kind(partition, kind),
            Random(seed + index + 1),
        )
        for index, kind in enumerate(_EXAMPLE_KINDS)
    }
    people = _shuffled_cycle(_PERSON_POOLS[split], Random(seed + 1))
    addresses = _shuffled_cycle(_ADDRESS_POOLS[split], Random(seed + 2))
    examples: list[Example] = []

    for _ in range(count):
        kind = next(schedule)
        pattern = next(templates[kind])
        if kind.endswith("_negative"):
            examples.append(Example(pattern, ()))
        else:
            examples.append(_render_template(pattern, people, addresses))

    return tuple(examples)
