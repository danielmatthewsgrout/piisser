from itertools import combinations
from collections import namedtuple
import re

from piisser_ml.bio import TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, Example
from piisser_ml import synthetic
from piisser_ml.synthetic import generate_examples

SPLITS = ("train", "validation", "test")
AsciiToken = namedtuple("AsciiToken", ("start", "end"))
ASCII_TOKEN_PATTERN = re.compile(
    rb"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\s]"
)


def pretokenize_ascii(text: str) -> tuple[AsciiToken, ...]:
    return tuple(
        AsciiToken(match.start(), match.end())
        for match in ASCII_TOKEN_PATTERN.finditer(text.encode("ascii"))
    )


def entity_values(examples: tuple[Example, ...]) -> dict[str, set[str]]:
    values = {sub_type: set() for sub_type in ENTITY_SUBTYPES}
    for example in examples:
        for span in example.spans:
            values[span.sub_type].add(example.text[span.start : span.end])
    return values


def test_generation_is_reproducible() -> None:
    assert generate_examples("train", 40, 20260803) == generate_examples(
        "train", 40, 20260803
    )


def test_all_subtypes_appear() -> None:
    values = entity_values(generate_examples("train", 2_000, 1))
    for sub_type in ENTITY_SUBTYPES:
        assert len(values[sub_type]) >= 20, sub_type


def test_splits_do_not_share_entity_values() -> None:
    generated = {
        split: entity_values(generate_examples(split, 1_500, index + 1))
        for index, split in enumerate(SPLITS)
    }
    for left, right in combinations(SPLITS, 2):
        for sub_type in ENTITY_SUBTYPES:
            assert generated[left][sub_type].isdisjoint(generated[right][sub_type])


def test_splits_do_not_share_generated_text() -> None:
    texts = {
        split: {example.text for example in generate_examples(split, 300, 11)}
        for split in SPLITS
    }
    for left, right in combinations(SPLITS, 2):
        assert texts[left].isdisjoint(texts[right])


def test_template_boilerplate_is_partitioned_by_split() -> None:
    templates_by_split = synthetic._TEMPLATE_FAMILIES
    for left, right in combinations(SPLITS, 2):
        assert set(templates_by_split[left]).isdisjoint(templates_by_split[right])


def test_generated_text_is_supported_ascii() -> None:
    for example in generate_examples("train", 400, 4):
        assert all(
            character in "\t\n\r" or 0x20 <= ord(character) <= 0x7E
            for character in example.text
        )


def test_generated_spans_are_valid_and_non_overlapping() -> None:
    for example in generate_examples("validation", 500, 5):
        previous_end = 0
        for span in sorted(example.spans, key=lambda item: item.start):
            assert 0 <= span.start < span.end <= len(example.text)
            assert span.start >= previous_end
            previous_end = span.end


def test_free_prose_entities_have_token_boundaries() -> None:
    for example in generate_examples("validation", 800, 29):
        for span in example.spans:
            before = example.text[span.start - 1 : span.start]
            after = example.text[span.end : span.end + 1]
            assert not before or before.isspace() or before in ".,;:!?()"
            assert not after or after.isspace() or after in ".,;:!?()"


def test_generation_represents_every_bio_tag() -> None:
    represented = {"O"}
    for example in generate_examples("test", 800, 6):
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


def test_includes_template_and_free_prose_shapes() -> None:
    examples = generate_examples("train", 800, 9)
    texts = [example.text for example in examples if example.spans]
    assert any(
        marker in text
        for text in texts
        for marker in ("Orchard incident", "Orchard billing", "Orchard identity")
    )
    assert any("\n" in text for text in texts)
    assert any(len(example.spans) >= 3 for example in examples)


def test_hard_negatives_exist_and_are_disjoint() -> None:
    generated = {}
    for split in SPLITS:
        negatives = {
            example.text
            for example in generate_examples(split, 1_200, 7)
            if not example.spans
        }
        assert len(negatives) >= 24
        generated[split] = negatives
    for left, right in combinations(SPLITS, 2):
        assert generated[left].isdisjoint(generated[right])
