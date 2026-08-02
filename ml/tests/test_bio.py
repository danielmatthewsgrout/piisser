import numpy as np
import pytest

from piisser_ml.bio import TAG_TO_ID, TAGS, decode_bio, encode_bio
from piisser_ml.domain import DetectedSpan, LabeledSpan


def one_hot(tag_ids: np.ndarray, tag_count: int) -> np.ndarray:
    return np.eye(tag_count, dtype=np.float32)[tag_ids]


def test_bio_round_trip_uses_exact_offsets() -> None:
    text = "Meet Ada Lovelace at 12 Main Street."
    spans = (
        LabeledSpan("person", 5, 17),
        LabeledSpan("address", 21, 35),
    )
    tags = encode_bio(text, spans)
    probabilities = one_hot(tags, len(TAGS))
    assert decode_bio(tags, probabilities, 0.80) == (
        DetectedSpan("person", 5, 17, 1.0),
        DetectedSpan("address", 21, 35, 1.0),
    )


def test_encode_uses_utf8_byte_offsets() -> None:
    tags = encode_bio("éAda", (LabeledSpan("person", 2, 5),))
    assert tags.tolist() == [
        TAG_TO_ID["O"],
        TAG_TO_ID["O"],
        TAG_TO_ID["B-PERSON"],
        TAG_TO_ID["I-PERSON"],
        TAG_TO_ID["I-PERSON"],
    ]


def test_encode_sorts_spans_by_offset() -> None:
    tags = encode_bio(
        "abcdef",
        (LabeledSpan("person", 3, 6), LabeledSpan("address", 0, 2)),
    )
    assert tags.tolist() == [
        TAG_TO_ID["B-ADDRESS"],
        TAG_TO_ID["I-ADDRESS"],
        TAG_TO_ID["O"],
        TAG_TO_ID["B-PERSON"],
        TAG_TO_ID["I-PERSON"],
        TAG_TO_ID["I-PERSON"],
    ]


def test_encode_rejects_overlapping_spans() -> None:
    with pytest.raises(ValueError, match="overlap"):
        encode_bio(
            "abcdef",
            (LabeledSpan("person", 0, 4), LabeledSpan("address", 3, 6)),
        )


@pytest.mark.parametrize(
    "span",
    (
        LabeledSpan("person", 0, 7),
        LabeledSpan("address", 6, 7),
    ),
)
def test_encode_rejects_out_of_bounds_spans(span: LabeledSpan) -> None:
    with pytest.raises(ValueError, match="bounds"):
        encode_bio("abcdef", (span,))


def test_decode_repairs_leading_inside_tag() -> None:
    tags = np.array([TAG_TO_ID["I-PERSON"], TAG_TO_ID["I-PERSON"]])
    probabilities = one_hot(tags, len(TAGS))
    assert decode_bio(tags, probabilities, 0.80) == (
        DetectedSpan("person", 0, 2, 1.0),
    )


def test_decode_repairs_inside_tag_after_different_subtype() -> None:
    tags = np.array([TAG_TO_ID["B-PERSON"], TAG_TO_ID["I-ADDRESS"]])
    probabilities = one_hot(tags, len(TAGS))
    assert decode_bio(tags, probabilities, 0.80) == (
        DetectedSpan("person", 0, 1, 1.0),
        DetectedSpan("address", 1, 2, 1.0),
    )


def test_decode_uses_mean_selected_tag_probability() -> None:
    tags = np.array([TAG_TO_ID["B-PERSON"], TAG_TO_ID["I-PERSON"]])
    probabilities = one_hot(tags, len(TAGS)).astype(np.float64)
    probabilities[0, TAG_TO_ID["B-PERSON"]] = 0.5
    assert decode_bio(tags, probabilities, 0.75) == (
        DetectedSpan("person", 0, 2, 0.75),
    )


def test_decode_drops_spans_below_threshold() -> None:
    tags = np.array([TAG_TO_ID["B-ADDRESS"], TAG_TO_ID["I-ADDRESS"]])
    probabilities = one_hot(tags, len(TAGS)).astype(np.float64)
    probabilities[0, TAG_TO_ID["B-ADDRESS"]] = 0.5
    assert decode_bio(tags, probabilities, 0.76) == ()
