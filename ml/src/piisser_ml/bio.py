import numpy as np

from piisser_ml.domain import DetectedSpan, EntitySubtype, LabeledSpan

TAGS = ("O", "B-PERSON", "I-PERSON", "B-ADDRESS", "I-ADDRESS")
TAG_TO_ID = {tag: index for index, tag in enumerate(TAGS)}

_TAG_DETAILS: tuple[tuple[str, EntitySubtype] | None, ...] = (
    None,
    ("B", "person"),
    ("I", "person"),
    ("B", "address"),
    ("I", "address"),
)


def encode_bio(text: str, spans: tuple[LabeledSpan, ...]) -> np.ndarray:
    byte_length = len(text.encode("utf-8"))
    tag_ids = np.full(byte_length, TAG_TO_ID["O"], dtype=np.int32)
    previous_end = 0

    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        if span.start < 0 or span.end <= span.start or span.end > byte_length:
            raise ValueError("span is out of bounds")
        if span.start < previous_end:
            raise ValueError("spans overlap")

        tag_name = span.sub_type.upper()
        tag_ids[span.start] = TAG_TO_ID[f"B-{tag_name}"]
        tag_ids[span.start + 1 : span.end] = TAG_TO_ID[f"I-{tag_name}"]
        previous_end = span.end

    return tag_ids


def decode_bio(
    tag_ids: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> tuple[DetectedSpan, ...]:
    if tag_ids.ndim != 1 or probabilities.shape != (tag_ids.size, len(TAGS)):
        raise ValueError("tag and probability shape mismatch")

    detected: list[DetectedSpan] = []
    current_sub_type: EntitySubtype | None = None
    current_start = 0
    confidence_sum = 0.0
    tag_count = 0

    for offset, raw_tag_id in enumerate(tag_ids):
        tag_id = int(raw_tag_id)
        if tag_id < 0 or tag_id >= len(TAGS):
            raise ValueError("unknown tag id")
        details = _TAG_DETAILS[tag_id]

        if details is None:
            if current_sub_type is not None:
                confidence = confidence_sum / tag_count
                if confidence >= threshold:
                    detected.append(
                        DetectedSpan(
                            current_sub_type,
                            current_start,
                            offset,
                            confidence,
                        )
                    )
            current_sub_type = None
            confidence_sum = 0.0
            tag_count = 0
            continue

        prefix, sub_type = details
        if prefix == "B" or current_sub_type != sub_type:
            if current_sub_type is not None:
                confidence = confidence_sum / tag_count
                if confidence >= threshold:
                    detected.append(
                        DetectedSpan(
                            current_sub_type,
                            current_start,
                            offset,
                            confidence,
                        )
                    )
            current_sub_type = sub_type
            current_start = offset
            confidence_sum = 0.0
            tag_count = 0

        confidence_sum += float(probabilities[offset, tag_id])
        tag_count += 1

    if current_sub_type is not None:
        confidence = confidence_sum / tag_count
        if confidence >= threshold:
            detected.append(
                DetectedSpan(
                    current_sub_type,
                    current_start,
                    tag_ids.size,
                    confidence,
                )
            )

    return tuple(detected)
