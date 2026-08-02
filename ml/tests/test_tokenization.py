import numpy as np
import pytest

from piisser_ml.bio import TAG_TO_ID, TAGS
from piisser_ml.domain import DetectedSpan, Example, LabeledSpan
from piisser_ml.tokenization import (
    PRESET,
    SEQUENCE_LENGTH,
    create_tokenizer,
    decode_token_predictions,
    encode_examples,
    pretokenize_ascii,
)

LOCAL_VOCABULARY = (
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "contact",
    "send",
    "love",
    "##lace",
    "o'neill",
    "##-smith",
    "at",
    "to",
    "12",
    "main",
    "king",
    "##-fisher",
    "street",
    "road",
    "unit",
    "a",
    ".",
    ",",
)


@pytest.fixture(scope="module")
def tokenizer():
    return create_tokenizer(vocabulary=LOCAL_VOCABULARY)


def test_pretokenize_ascii_preserves_offsets_and_internal_joiners() -> None:
    text = "Contact O'Neill-Smith, at 12 King-Fisher Road."

    tokens = pretokenize_ascii(text)

    assert tuple(token.text for token in tokens) == (
        "Contact",
        "O'Neill-Smith",
        ",",
        "at",
        "12",
        "King-Fisher",
        "Road",
        ".",
    )
    encoded = text.encode("ascii")
    assert all(
        encoded[token.start : token.end].decode("ascii") == token.text
        for token in tokens
    )


def test_create_tokenizer_disables_presplitting(tokenizer) -> None:
    assert PRESET == "bert_small_en_uncased"
    assert SEQUENCE_LENGTH == 128
    assert tokenizer.split is False
    assert tokenizer.lowercase is True


def test_encode_examples_assigns_labels_only_to_first_subwords(tokenizer) -> None:
    example = Example(
        "Contact Lovelace at 12 Main Street.",
        (
            LabeledSpan("person", 8, 16),
            LabeledSpan("address", 20, 34),
        ),
    )

    encoded = encode_examples((example,), tokenizer)

    assert encoded.token_ids.shape == (1, 128)
    assert encoded.segment_ids.shape == (1, 128)
    assert encoded.padding_mask.shape == (1, 128)
    assert encoded.label_ids.shape == (1, 128)
    assert encoded.sample_weights.shape == (1, 128)
    assert encoded.token_ids.dtype == np.int32
    assert encoded.sample_weights.dtype == np.float32
    assert encoded.token_ids[0, 0] == tokenizer.cls_token_id
    assert encoded.token_ids[0, 9] == tokenizer.sep_token_id
    np.testing.assert_array_equal(encoded.padding_mask[0, :10], 1)
    np.testing.assert_array_equal(encoded.padding_mask[0, 10:], 0)
    np.testing.assert_array_equal(encoded.segment_ids, 0)
    np.testing.assert_array_equal(
        np.flatnonzero(encoded.sample_weights[0]),
        (1, 2, 4, 5, 6, 7, 8),
    )
    assert encoded.label_ids[0, 2] == TAG_TO_ID["B-PERSON"]
    assert encoded.label_ids[0, 3] == TAG_TO_ID["O"]
    assert encoded.label_ids[0, 5] == TAG_TO_ID["B-ADDRESS"]
    assert encoded.label_ids[0, 6] == TAG_TO_ID["I-ADDRESS"]
    assert encoded.label_ids[0, 7] == TAG_TO_ID["I-ADDRESS"]
    assert encoded.max_sequence_tokens == 10

    lovelace_mappings = tuple(
        mapping for mapping in encoded.token_to_bytes[0] if mapping.byte_start == 8
    )
    assert tuple(mapping.token_position for mapping in lovelace_mappings) == (2, 3)
    assert tuple(mapping.is_first_subword for mapping in lovelace_mappings) == (
        True,
        False,
    )
    assert all(mapping.byte_end == 16 for mapping in lovelace_mappings)


def test_token_labels_round_trip_exact_person_and_address_bytes(tokenizer) -> None:
    text = "Send O'Neill-Smith to 12 King-Fisher Road."
    example = Example(
        text,
        (
            LabeledSpan("person", 5, 18),
            LabeledSpan("address", 22, 41),
        ),
    )
    encoded = encode_examples((example,), tokenizer)
    probabilities = np.eye(len(TAGS), dtype=np.float32)[encoded.label_ids[0]]

    detected = decode_token_predictions(
        probabilities,
        encoded.token_to_bytes[0],
        threshold=0.80,
    )

    assert detected == (
        DetectedSpan("person", 5, 18, 1.0),
        DetectedSpan("address", 22, 41, 1.0),
    )
    raw = text.encode("ascii")
    assert tuple(raw[span.start : span.end].decode("ascii") for span in detected) == (
        "O'Neill-Smith",
        "12 King-Fisher Road",
    )


def test_encode_examples_rejects_overlong_training_example(tokenizer) -> None:
    example = Example("Lovelace Lovelace", ())

    with pytest.raises(ValueError, match="exceeds 5"):
        encode_examples((example,), tokenizer, sequence_length=5)


def test_encode_examples_rejects_entity_boundary_inside_pretoken(tokenizer) -> None:
    example = Example("Lovelace", (LabeledSpan("person", 1, 8),))

    with pytest.raises(ValueError, match="align"):
        encode_examples((example,), tokenizer)


def test_encode_examples_supports_empty_input(tokenizer) -> None:
    encoded = encode_examples((), tokenizer)

    assert encoded.token_ids.shape == (0, 128)
    assert encoded.label_ids.shape == (0, 128)
    assert encoded.token_to_bytes == ()
    assert encoded.max_sequence_tokens == 0
