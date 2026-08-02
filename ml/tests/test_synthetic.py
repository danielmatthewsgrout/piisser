from itertools import combinations, pairwise
from string import ascii_uppercase

import piisser_ml.synthetic as synthetic_module
from piisser_ml.bio import TAGS
from piisser_ml.domain import Example, LabeledSpan
from piisser_ml.synthetic import generate_examples
from piisser_ml.tokenization import pretokenize_ascii

SPLITS = ("train", "validation", "test")
BOUNDARY_CATEGORIES = {"period", "semicolon", "comma", "space", "newline", "eos"}
UNIT_FORMS = {"Unit", "Suite", "Apartment", "Floor"}


def test_synthetic_module_omits_obsolete_example_byte_limit() -> None:
    assert not hasattr(synthetic_module, "MAX_EXAMPLE_BYTES")


def entity_values(examples: tuple[Example, ...]) -> dict[str, set[str]]:
    values = {"person": set(), "address": set()}
    for example in examples:
        for span in example.spans:
            values[span.sub_type].add(example.text[span.start : span.end])
    return values


def template_signature(example: Example) -> str:
    parts: list[str] = []
    cursor = 0
    for span in sorted(example.spans, key=lambda item: item.start):
        parts.extend((example.text[cursor : span.start], f"{{{span.sub_type}}}"))
        cursor = span.end
    parts.append(example.text[cursor:])
    return "".join(parts)


def boundary_category(example: Example, span: LabeledSpan) -> str:
    if span.end == len(example.text):
        return "eos"
    return {
        ".": "period",
        ";": "semicolon",
        ",": "comma",
        " ": "space",
        "\n": "newline",
    }[example.text[span.end]]


def normalized_tokens(text: str) -> tuple[str, ...]:
    return tuple(token.strip(".,;:") for token in text.split())


def test_generation_is_reproducible() -> None:
    first = generate_examples("train", 20, 20260802)
    second = generate_examples("train", 20, 20260802)
    assert first == second
    assert len(first) == 20


def test_splits_do_not_share_entity_values() -> None:
    generated = {
        "train": entity_values(generate_examples("train", 600, 1)),
        "validation": entity_values(generate_examples("validation", 600, 2)),
        "test": entity_values(generate_examples("test", 600, 3)),
    }

    for values in generated.values():
        assert len(values["person"]) >= 30
        assert len(values["address"]) >= 30

    for left, right in pairwise(("train", "validation", "test")):
        assert generated[left]["person"].isdisjoint(generated[right]["person"])
        assert generated[left]["address"].isdisjoint(generated[right]["address"])
    assert generated["train"]["person"].isdisjoint(generated["test"]["person"])
    assert generated["train"]["address"].isdisjoint(generated["test"]["address"])


def test_split_context_signatures_are_varied_and_exact_disjoint() -> None:
    signatures = {}
    for split in SPLITS:
        examples = generate_examples(split, 1_200, 10)
        signatures[split] = {
            template_signature(example) for example in examples if example.spans
        }
        assert len(signatures[split]) >= 200

    for left, right in combinations(SPLITS, 2):
        assert signatures[left].isdisjoint(signatures[right])


def test_person_pools_cover_initial_token_and_length_categories() -> None:
    for split in SPLITS:
        values = entity_values(generate_examples(split, 1_200, 12))["person"]
        token_counts = {len(value.split()) for value in values}
        lengths = {len(value) for value in values}

        assert {value[0] for value in values} == set(ascii_uppercase)
        assert {2, 3, 4} <= token_counts
        assert max(lengths) - min(lengths) >= 8


def test_address_pools_cover_digit_suffix_and_unit_categories() -> None:
    for split in SPLITS:
        values = entity_values(generate_examples(split, 1_200, 13))["address"]
        tokens = [value.split() for value in values]

        assert {parts[0][0] for parts in tokens} == set("123456789")
        assert {len(parts[0]) for parts in tokens} == {1, 2, 3, 4}
        assert len({parts[2] for parts in tokens}) >= 6
        assert UNIT_FORMS <= {token for parts in tokens for token in parts}


def test_every_split_covers_entity_orders_and_boundary_categories() -> None:
    expected_orders = {
        ("person",),
        ("address",),
        ("person", "address"),
        ("address", "person"),
    }
    for split in SPLITS:
        examples = generate_examples(split, 1_200, 14)
        orders = {
            tuple(span.sub_type for span in example.spans)
            for example in examples
            if example.spans
        }
        boundaries = {"person": set(), "address": set()}
        for example in examples:
            for span in example.spans:
                boundaries[span.sub_type].add(boundary_category(example, span))

        assert orders == expected_orders
        assert boundaries["person"] == BOUNDARY_CATEGORIES
        assert boundaries["address"] == BOUNDARY_CATEGORIES


def test_splits_do_not_share_generated_text() -> None:
    generated_text = {
        split: {example.text for example in generate_examples(split, 200, 11)}
        for split in SPLITS
    }
    assert generated_text["train"].isdisjoint(generated_text["validation"])
    assert generated_text["train"].isdisjoint(generated_text["test"])
    assert generated_text["validation"].isdisjoint(generated_text["test"])


def test_generated_text_is_supported_ascii() -> None:
    for example in generate_examples("train", 200, 4):
        assert len(example.text.encode("ascii")) <= 512
        assert all(
            character in "\t\n\r" or 0x20 <= ord(character) <= 0x7E
            for character in example.text
        )


def test_generated_spans_are_valid_and_non_overlapping() -> None:
    for example in generate_examples("validation", 300, 5):
        previous_end = 0
        for span in sorted(example.spans, key=lambda item: item.start):
            assert 0 <= span.start < span.end <= len(example.text)
            assert span.start >= previous_end
            assert example.text[span.start : span.end]
            previous_end = span.end


def test_generation_represents_every_bio_tag() -> None:
    represented = {"O"}
    for example in generate_examples("test", 200, 6):
        tokens = pretokenize_ascii(example.text)
        for span in example.spans:
            subtype = span.sub_type.upper()
            represented.add(f"B-{subtype}")
            entity_tokens = [
                token
                for token in tokens
                if span.start <= token.start and token.end <= span.end
            ]
            if len(entity_tokens) > 1:
                represented.add(f"I-{subtype}")
    assert represented == set(TAGS)


def test_hard_negatives_are_varied_shape_matched_and_exact_disjoint() -> None:
    generated = {}
    for split in SPLITS:
        negatives = {
            example.text
            for example in generate_examples(split, 1_200, 7)
            if not example.spans
        }
        tokenized = [normalized_tokens(text) for text in negatives]
        assert len(negatives) >= 24
        assert any(
            left.istitle() and left.isalpha() and right.istitle() and right.isalpha()
            for tokens in tokenized
            for left, right in pairwise(tokens)
        )
        assert any(
            left.isdigit() and right.istitle() and right.isalpha()
            for tokens in tokenized
            for left, right in pairwise(tokens)
        )
        generated[split] = negatives

    for left, right in combinations(SPLITS, 2):
        assert generated[left].isdisjoint(generated[right])
