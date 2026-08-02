from itertools import pairwise

import numpy as np

from piisser_ml.bio import TAGS, encode_bio
from piisser_ml.domain import Example, LabeledSpan
from piisser_ml.synthetic import generate_examples, training_arrays

EXPECTED_TEMPLATES = {
    "train": {
        "Please contact {person}.",
        "Send the package to {address}.",
        "{person} moved to {address}.",
        "Attendee: {person}\nDelivery: {address}",
    },
    "validation": {
        "The booking belongs to {person}.",
        "Our destination is {address}.",
        "Recipient {person}; location {address}.",
    },
    "test": {
        "Record holder {person}.",
        "Use this postal address: {address}.",
        "{person} can be reached by post at {address}.",
    },
}

HARD_NEGATIVES = {
    "Main Street is closed.",
    "The address field is empty.",
    "Person count: 12.",
    "Ada is a programming language.",
}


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


def test_splits_use_separate_positive_template_partitions() -> None:
    signatures = {}
    for split in ("train", "validation", "test"):
        examples = generate_examples(split, 200, 10)
        signatures[split] = {
            template_signature(example) for example in examples if example.spans
        }
        assert signatures[split] == EXPECTED_TEMPLATES[split]

    assert signatures["train"].isdisjoint(signatures["validation"])
    assert signatures["train"].isdisjoint(signatures["test"])
    assert signatures["validation"].isdisjoint(signatures["test"])


def test_splits_do_not_share_generated_text() -> None:
    generated_text = {
        split: {example.text for example in generate_examples(split, 200, 11)}
        for split in ("train", "validation", "test")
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
    represented = set()
    for example in generate_examples("test", 200, 6):
        represented.update(int(tag) for tag in encode_bio(example.text, example.spans))
    assert represented == set(range(len(TAGS)))


def test_hard_negatives_have_no_spans() -> None:
    examples = generate_examples("train", 200, 7)
    negatives = {example.text for example in examples if not example.spans}
    assert HARD_NEGATIVES <= negatives


def test_training_arrays_encode_and_pad_examples() -> None:
    examples = (
        Example(
            "Ada at 12 Main.",
            (
                LabeledSpan("person", 0, 3),
                LabeledSpan("address", 7, 14),
            ),
        ),
        Example("No details.", ()),
    )

    characters, labels, sample_weights = training_arrays(examples)

    assert characters.shape == labels.shape == sample_weights.shape == (2, 512)
    assert characters.dtype == labels.dtype == np.int32
    assert sample_weights.dtype == np.float32

    first_length = len(examples[0].text)
    np.testing.assert_array_equal(
        characters[0, :first_length],
        np.array(
            [ord(character) + 1 for character in examples[0].text], dtype=np.int32
        ),
    )
    np.testing.assert_array_equal(
        labels[0, :first_length],
        encode_bio(examples[0].text, examples[0].spans),
    )
    np.testing.assert_array_equal(sample_weights[0, :first_length], 1.0)
    np.testing.assert_array_equal(characters[0, first_length:], 0)
    np.testing.assert_array_equal(labels[0, first_length:], 0)
    np.testing.assert_array_equal(sample_weights[0, first_length:], 0.0)


def test_training_arrays_support_empty_input() -> None:
    characters, labels, sample_weights = training_arrays(())
    assert characters.shape == labels.shape == sample_weights.shape == (0, 512)
    assert characters.dtype == labels.dtype == np.int32
    assert sample_weights.dtype == np.float32
