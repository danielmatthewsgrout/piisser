import numpy as np
import pytest

import piisser_ml.tokenization as tokenization_module
from piisser_ml.bio import TAG_TO_ID, TAGS
from piisser_ml.domain import ENTITY_SUBTYPES, DetectedSpan, Example, LabeledSpan
from piisser_ml.tokenization import (
    PRESET,
    SEQUENCE_LENGTH,
    EncodedDataset,
    TokenByteMapping,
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


def decode_tags(
    tags: tuple[str, ...],
    confidences: tuple[float, ...],
    offsets: tuple[tuple[int, int], ...],
    threshold: float = 0.80,
) -> tuple[DetectedSpan, ...]:
    probabilities = np.empty((len(tags), len(TAGS)), dtype=np.float32)
    for row, (tag, confidence) in enumerate(zip(tags, confidences, strict=True)):
        probabilities[row] = (1.0 - confidence) / (len(TAGS) - 1)
        probabilities[row, TAG_TO_ID[tag]] = confidence
    mappings = tuple(
        TokenByteMapping(index, start, end, True)
        for index, (start, end) in enumerate(offsets)
    )
    return decode_token_predictions(probabilities, mappings, threshold=threshold)


class RecordingTokenizer:
    pad_token_id = 0
    unk_token_id = 1
    cls_token_id = 2
    sep_token_id = 3
    split = False

    def __init__(self, pieces: dict[str, tuple[int, ...]]) -> None:
        self.pieces = pieces
        self.batch_sizes: list[int] = []

    def __call__(self, values):
        rows = values.numpy().tolist()
        self.batch_sizes.append(len(rows))
        return [
            list(self.pieces.get(row[0].decode("ascii"), (self.unk_token_id,)))
            for row in rows
        ]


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


def test_build_token_windows_uses_whole_pretokens_and_bounded_overlap() -> None:
    tokenizer = RecordingTokenizer(
        {
            "aa": (10, 11),
            "b": (12,),
            "cc": (13, 14),
            "d": (15,),
            "ee": (16, 17),
        }
    )

    encoded = tokenization_module.build_token_windows(
        "aa b cc d ee",
        tokenizer,
        sequence_length=8,
        token_overlap=3,
    )

    assert len(encoded.windows) == 2
    assert tuple(
        mapping.global_token_index for mapping in encoded.windows[0].first_subwords
    ) == (0, 1, 2, 3)
    assert tuple(
        mapping.global_token_index for mapping in encoded.windows[1].first_subwords
    ) == (2, 3, 4)
    assert encoded.windows[0].token_ids == (2, 10, 11, 12, 13, 14, 15, 3)
    assert encoded.windows[0].padding_mask == (1,) * 8
    assert encoded.windows[1].token_ids == (2, 13, 14, 15, 16, 17, 3, 0)
    assert encoded.windows[1].padding_mask == (1, 1, 1, 1, 1, 1, 1, 0)
    assert encoded.windows[0].segment_ids == (0,) * 8


def test_build_token_windows_always_advances_past_unknown_pretoken() -> None:
    tokenizer = RecordingTokenizer({"long": (10, 11), "known": (12,)})

    encoded = tokenization_module.build_token_windows(
        "mystery long known",
        tokenizer,
        sequence_length=4,
        token_overlap=2,
    )

    assert tuple(
        tuple(mapping.global_token_index for mapping in window.first_subwords)
        for window in encoded.windows
    ) == ((0,), (1,), (2,))
    assert encoded.windows[0].token_ids == (2, 1, 3, 0)


def test_build_token_windows_bounds_tokenizer_batches() -> None:
    tokenizer = RecordingTokenizer({"a": (5,)})
    text = " ".join("a" for _ in range(10))

    encoded = tokenization_module.build_token_windows(
        text,
        tokenizer,
        tokenizer_batch_size=3,
    )

    assert tokenizer.batch_sizes == [3, 3, 3, 1]
    assert len(encoded.original_tokens) == 10
    assert all(len(window.token_ids) == 128 for window in encoded.windows)


def test_build_token_windows_rejects_one_overlong_pretoken() -> None:
    tokenizer = RecordingTokenizer({"overlong": tuple(range(10, 17))})

    with pytest.raises(ValueError, match="pretoken"):
        tokenization_module.build_token_windows(
            "overlong",
            tokenizer,
            sequence_length=8,
            token_overlap=3,
        )


def test_build_token_windows_returns_no_rows_for_whitespace() -> None:
    tokenizer = RecordingTokenizer({})

    encoded = tokenization_module.build_token_windows(" \t\r\n", tokenizer)

    assert encoded.original_tokens == ()
    assert encoded.windows == ()
    assert tokenizer.batch_sizes == []


def test_merge_token_probabilities_averages_repeated_global_tokens() -> None:
    tokenizer = RecordingTokenizer(
        {
            "aa": (10, 11),
            "b": (12,),
            "cc": (13, 14),
            "d": (15,),
            "ee": (16, 17),
        }
    )
    encoded = tokenization_module.build_token_windows(
        "aa b cc d ee",
        tokenizer,
        sequence_length=8,
        token_overlap=3,
    )
    values = []
    for window_index, window in enumerate(encoded.windows):
        probabilities = np.zeros((8, len(TAGS)), dtype=np.float32)
        for mapping in window.first_subwords:
            probabilities[mapping.token_position, 0] = float(window_index + 1)
        values.append(probabilities)

    merged = tokenization_module.merge_token_probabilities(
        encoded,
        tuple(values),
    )

    np.testing.assert_array_equal(merged[:, 0], (1.0, 1.0, 1.5, 1.5, 2.0))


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


def test_decoder_repairs_leading_inside_tag() -> None:
    assert decode_tags(("I-PERSON",), (0.90,), ((4, 7),)) == (
        DetectedSpan("person", 4, 7, pytest.approx(0.90)),
    )


def test_decoder_supports_every_entity_subtype() -> None:
    for sub_type in ENTITY_SUBTYPES:
        assert decode_tags(
            (f"B-{sub_type.upper()}",),
            (0.90,),
            ((4, 7),),
        ) == (DetectedSpan(sub_type, 4, 7, pytest.approx(0.90)),)


def test_decoder_repairs_subtype_changing_inside_tag() -> None:
    assert decode_tags(
        ("B-PERSON", "I-ADDRESS"),
        (0.90, 0.85),
        ((0, 3), (4, 8)),
    ) == (
        DetectedSpan("person", 0, 3, pytest.approx(0.90)),
        DetectedSpan("address", 4, 8, pytest.approx(0.85)),
    )


def test_decoder_joins_non_contiguous_offsets() -> None:
    assert decode_tags(
        ("B-ADDRESS", "I-ADDRESS"),
        (0.90, 0.90),
        ((0, 2), (5, 8)),
    ) == (DetectedSpan("address", 0, 8, pytest.approx(0.90)),)


def test_decoder_uses_arithmetic_mean_entity_confidence() -> None:
    assert decode_tags(
        ("B-PERSON", "I-PERSON"),
        (0.90, 0.70),
        ((0, 3), (4, 7)),
    ) == (DetectedSpan("person", 0, 7, pytest.approx(0.80)),)


def test_decoder_accepts_confidence_exactly_at_threshold() -> None:
    assert decode_tags(("B-PERSON",), (0.80,), ((0, 3),)) == (
        DetectedSpan("person", 0, 3, pytest.approx(0.80)),
    )


def test_decoder_rejects_confidence_below_threshold() -> None:
    assert decode_tags(("B-PERSON",), (0.79,), ((0, 3),)) == ()


def test_decoder_rejects_nearest_float32_below_threshold() -> None:
    nearest_below = float(
        np.nextafter(
            np.float32(0.80),
            np.float32(-np.inf),
        )
    )

    assert decode_tags(("B-PERSON",), (nearest_below,), ((0, 3),)) == ()


def test_decoder_clears_current_span_when_entity_limit_raises() -> None:
    decoder = tokenization_module.TokenPredictionDecoder(
        threshold=0.80,
        max_entities=2,
    )
    probability = np.zeros(len(TAGS), dtype=np.float32)
    probability[TAG_TO_ID["B-PERSON"]] = 1.0
    decoder.consume(probability, 0, 1)
    decoder.consume(probability, 2, 3)
    decoder.consume(probability, 4, 5)

    with pytest.raises(tokenization_module.OutputComplexityError):
        decoder.finish()

    assert decoder._current_sub_type is None
    assert decoder._confidence_sum == 0.0
    assert decoder._tag_count == 0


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


def test_encoded_dataset_omits_obsolete_sequence_token_state() -> None:
    assert "max_sequence_tokens" not in EncodedDataset.__dataclass_fields__
