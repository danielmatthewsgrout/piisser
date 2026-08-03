from collections.abc import Iterator
from random import Random
from string import Formatter
from typing import Literal

from faker import Faker

from piisser_ml.domain import ENTITY_SUBTYPES, EntitySubtype, Example, LabeledSpan

Split = Literal["train", "validation", "test"]
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_SPLIT_SEEDS: dict[Split, int] = {"train": 11, "validation": 29, "test": 47}
_POOL_SIZE = 256
_MAX_POOL_ATTEMPTS = _POOL_SIZE * 100
_FORMATTER = Formatter()
_TEMPLATE_FAMILIES: dict[Split, tuple[str, ...]] = {
    "train": (
        "Orchard incident {id_token}: reporting party {person} used {email} from {ip_address}.",
        "Orchard billing\nRecipient {person}\nDelivery {address}\nPayment {payment_card}\nBirth date {date_of_birth}",
        "Orchard identity file for {username}\nTravel document {passport}; driving permit {drivers_license}; bank reference {iban}",
        "Orchard helpdesk entry: callback {phone}; account page {url}",
        "Orchard verification: social number {ssn}, residence {address}, login {username}.",
        "Orchard case {id_token}: {person} confirmed callback {phone} plus mailbox {email}.",
        "Orchard receipt: payment {payment_card} is registered to {person} at {address}.",
        "Orchard compliance review: travel document {passport}; birth date {date_of_birth}; network {ip_address}.",
    ),
    "validation": (
        "Harbor alert {id_token}: submitting customer {person} supplied {email} via {ip_address}.",
        "Harbor statement\nCustomer {person}\nDestination {address}\nCharge account {payment_card}\nRecorded birth {date_of_birth}",
        "Harbor screening record for {username}\nBorder credential {passport}; motor credential {drivers_license}; transfer account {iban}",
        "Harbor service memo: return number {phone}; public profile {url}",
        "Harbor screening: tax reference {ssn}, listed location {address}, handle {username}.",
        "Harbor request {id_token}: {person} verified return number {phone} alongside {email}.",
        "Harbor ledger: charge account {payment_card} is assigned to {person} at {address}.",
        "Harbor document check: border credential {passport}; recorded birth {date_of_birth}; source host {ip_address}.",
    ),
    "test": (
        "Summit notice {id_token}: named contact {person} registered {email} through {ip_address}.",
        "Summit account\nHolder {person}\nMailing point {address}\nSettlement card {payment_card}\nDeclared birthday {date_of_birth}",
        "Summit audit packet for {username}\nNational pass {passport}; road credential {drivers_license}; remittance code {iban}",
        "Summit assistance log: contact line {phone}; website listing {url}",
        "Summit audit: identity number {ssn}, service address {address}, user label {username}.",
        "Summit follow-up {id_token}: {person} acknowledged contact line {phone} with {email}.",
        "Summit transaction entry: settlement card {payment_card} belongs to {person} at {address}.",
        "Summit credential audit: national pass {passport}; declared birthday {date_of_birth}; client host {ip_address}.",
    ),
}
_SPLIT_WORDING: dict[Split, str] = {
    "train": "Orchard",
    "validation": "Harbor",
    "test": "Summit",
}


def _is_supported_ascii(text: str) -> bool:
    return all(
        character in "\t\n\r" or 0x20 <= ord(character) <= 0x7E
        for character in text
    )


def _token_separated(value: str, sub_type: EntitySubtype) -> str:
    if sub_type == "date_of_birth":
        return value.replace("-", "/")
    if sub_type == "payment_card":
        compact = "".join(character for character in value if character.isalnum())
        return " ".join(
            compact[index : index + 4] for index in range(0, len(compact), 4)
        )
    if sub_type in {"ssn", "drivers_license"}:
        return value.replace("-", " ")
    if sub_type == "passport":
        return f"{value[:2]} {value[2:]}"
    if sub_type == "iban":
        return " ".join(value[index : index + 4] for index in range(0, len(value), 4))
    if sub_type == "username" and all(character.isalnum() for character in value):
        midpoint = len(value) // 2
        return f"{value[:midpoint]}.{value[midpoint:]}"
    return value


def _provider(fake: Faker, sub_type: EntitySubtype, index: int) -> str:
    if sub_type == "person":
        return fake.name()
    if sub_type == "address":
        unit = f" Unit {fake.random_int(1, 999)}" if index % 2 else ""
        return f"{fake.building_number()} {fake.street_name()} {fake.street_suffix()}{unit}"
    if sub_type == "email":
        return fake.email()
    if sub_type == "phone":
        return fake.numerify("+1-###-###-####")
    if sub_type == "ip_address":
        return fake.ipv4() if index % 2 == 0 else fake.ipv6()
    if sub_type == "payment_card":
        return fake.credit_card_number()
    if sub_type == "ssn":
        return fake.ssn()
    if sub_type == "date_of_birth":
        return fake.date_of_birth().isoformat()
    if sub_type == "passport":
        return fake.bothify("??######").upper()
    if sub_type == "drivers_license":
        return fake.bothify("?##-###-####").upper()
    if sub_type == "iban":
        return fake.iban()
    if sub_type == "username":
        return fake.user_name()
    if sub_type == "url":
        return fake.url()
    raise ValueError(f"unknown entity subtype: {sub_type}")


def _build_pools() -> dict[Split, dict[EntitySubtype, tuple[str, ...]]]:
    pools: dict[Split, dict[EntitySubtype, tuple[str, ...]]] = {
        split: {} for split in _SPLITS
    }
    seen: dict[EntitySubtype, set[str]] = {
        sub_type: set() for sub_type in ENTITY_SUBTYPES
    }
    for sub_type_index, sub_type in enumerate(ENTITY_SUBTYPES):
        for split in _SPLITS:
            fake = Faker("en_US")
            fake.seed_instance(_SPLIT_SEEDS[split] + sub_type_index)
            values: list[str] = []
            attempts = 0
            while len(values) < _POOL_SIZE and attempts < _MAX_POOL_ATTEMPTS:
                attempts += 1
                value = _token_separated(
                    _provider(fake, sub_type, len(values)),
                    sub_type,
                )
                if (
                    value not in seen[sub_type]
                    and value not in values
                    and _is_supported_ascii(value)
                ):
                    values.append(value)
                    seen[sub_type].add(value)
            if len(values) != _POOL_SIZE:
                raise RuntimeError(
                    f"could not build unique ASCII pool for {split}/{sub_type} "
                    f"after {_MAX_POOL_ATTEMPTS} attempts"
                )
            pools[split][sub_type] = tuple(values)
    return pools


_POOLS = _build_pools()


def _shuffled_cycle[T](values: tuple[T, ...], random: Random) -> Iterator[T]:
    while True:
        shuffled = list(values)
        random.shuffle(shuffled)
        yield from shuffled


def _render_template(
    template: str,
    values: dict[EntitySubtype, Iterator[str]],
    id_token: str,
) -> Example:
    parts: list[str] = []
    spans: list[LabeledSpan] = []
    offset = 0
    for literal, field_name, _, _ in _FORMATTER.parse(template):
        parts.append(literal)
        offset += len(literal.encode("ascii"))
        if field_name is None:
            continue
        if field_name == "id_token":
            parts.append(id_token)
            offset += len(id_token.encode("ascii"))
            continue
        sub_type = field_name
        if sub_type not in ENTITY_SUBTYPES:
            raise ValueError(f"unknown template field: {field_name}")
        value = next(values[sub_type])
        start = offset
        parts.append(value)
        offset += len(value.encode("ascii"))
        spans.append(LabeledSpan(sub_type, start, offset))
    return Example("".join(parts), tuple(spans))


def _free_prose(
    fake: Faker,
    values: dict[EntitySubtype, Iterator[str]],
    random: Random,
) -> Example:
    text = " ".join(fake.sentences(nb=random.randint(1, 3)))
    sub_types = random.sample(ENTITY_SUBTYPES, random.randint(1, 4))
    words = text.split()
    positions = sorted(random.sample(range(len(words) + 1), len(sub_types)))
    separators = (". ", "; ", ", ", " ", "\n")
    parts: list[str] = []
    spans: list[LabeledSpan] = []
    offset = 0
    insertions = dict(zip(positions, sub_types, strict=True))
    for position in range(len(words) + 1):
        if position in insertions:
            if parts:
                separator = random.choice(separators)
                parts.append(separator)
                offset += len(separator.encode("ascii"))
            value = next(values[insertions[position]])
            start = offset
            parts.append(value)
            offset += len(value.encode("ascii"))
            spans.append(LabeledSpan(insertions[position], start, offset))
            if position < len(words):
                separator = random.choice(separators)
                parts.append(separator)
                offset += len(separator.encode("ascii"))
        if position < len(words):
            parts.append(words[position])
            offset += len(words[position].encode("ascii"))
            if position + 1 < len(words) and position + 1 not in insertions:
                parts.append(" ")
                offset += 1
    return Example("".join(parts), tuple(spans))


def _negative_pool(split: Split) -> tuple[str, ...]:
    word = _SPLIT_WORDING[split]
    return tuple(
        (
            f"{word} project Person field is empty; address is pending, "
            f"card reference 4111-1111-1111-{index:04d} is invalid."
        )
        for index in range(64)
    )


def generate_examples(split: Split, count: int, seed: int) -> tuple[Example, ...]:
    if split not in _POOLS:
        raise ValueError(f"unknown split: {split}")
    if count < 0:
        raise ValueError("count must be non-negative")

    random = Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(_SPLIT_SEEDS[split] + seed)
    values = {
        sub_type: _shuffled_cycle(
            _POOLS[split][sub_type],
            Random(seed + index + 1),
        )
        for index, sub_type in enumerate(ENTITY_SUBTYPES)
    }
    schedule = _shuffled_cycle(
        ("single", "template", "prose", "negative"),
        random,
    )
    templates = _shuffled_cycle(_TEMPLATE_FAMILIES[split], Random(seed + 101))
    sub_types = _shuffled_cycle(ENTITY_SUBTYPES, Random(seed + 151))
    negatives = _shuffled_cycle(_negative_pool(split), Random(seed + 201))
    examples: list[Example] = []

    for index in range(count):
        kind = next(schedule)
        if kind == "negative":
            examples.append(Example(next(negatives), ()))
        elif kind == "single":
            sub_type = next(sub_types)
            examples.append(
                _render_template(
                    f"{_SPLIT_WORDING[split]} record: {{{sub_type}}}.",
                    values,
                    f"{_SPLIT_WORDING[split]}-{index:05d}",
                )
            )
        elif kind == "template":
            examples.append(
                _render_template(
                    next(templates),
                    values,
                    f"{_SPLIT_WORDING[split]}-{index:05d}",
                )
            )
        else:
            examples.append(_free_prose(fake, values, random))
    return tuple(examples)
