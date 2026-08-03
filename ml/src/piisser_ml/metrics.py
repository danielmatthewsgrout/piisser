from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from piisser_ml.domain import ENTITY_SUBTYPES, DetectedSpan, EntitySubtype, LabeledSpan

_SUBTYPES: tuple[EntitySubtype, ...] = ENTITY_SUBTYPES


@dataclass(frozen=True, slots=True)
class EntityMetrics:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class Metrics:
    macro_precision: float
    macro_recall: float
    macro_f1: float
    by_subtype: dict[EntitySubtype, EntityMetrics]


def _score(
    true_positives: int, false_positives: int, false_negatives: int
) -> EntityMetrics:
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EntityMetrics(precision, recall, f1)


def calculate_metrics(
    expected: Sequence[Sequence[LabeledSpan]],
    actual: Sequence[Sequence[DetectedSpan]],
) -> Metrics:
    if len(expected) != len(actual):
        raise ValueError("expected and actual example counts must match")

    by_subtype: dict[EntitySubtype, EntityMetrics] = {}
    for sub_type in _SUBTYPES:
        true_positives = 0
        false_positives = 0
        false_negatives = 0

        for expected_spans, actual_spans in zip(expected, actual, strict=True):
            expected_counts = Counter(
                (span.start, span.end)
                for span in expected_spans
                if span.sub_type == sub_type
            )
            actual_counts = Counter(
                (span.start, span.end)
                for span in actual_spans
                if span.sub_type == sub_type
            )
            matches = sum((expected_counts & actual_counts).values())
            true_positives += matches
            false_positives += sum(actual_counts.values()) - matches
            false_negatives += sum(expected_counts.values()) - matches

        by_subtype[sub_type] = _score(
            true_positives,
            false_positives,
            false_negatives,
        )

    return Metrics(
        macro_precision=sum(item.precision for item in by_subtype.values())
        / len(_SUBTYPES),
        macro_recall=sum(item.recall for item in by_subtype.values()) / len(_SUBTYPES),
        macro_f1=sum(item.f1 for item in by_subtype.values()) / len(_SUBTYPES),
        by_subtype=by_subtype,
    )


def _require_threshold(name: str, value: float, threshold: float) -> None:
    if not isfinite(value) or value < threshold:
        raise ValueError(f"{name} below release threshold {threshold:.2f}")


def gate_metrics(metrics: Metrics) -> None:
    _require_threshold("macro precision", metrics.macro_precision, 0.90)
    _require_threshold("macro recall", metrics.macro_recall, 0.85)
    _require_threshold("macro f1", metrics.macro_f1, 0.88)
    for sub_type in _SUBTYPES:
        subtype_metrics = metrics.by_subtype.get(sub_type)
        if subtype_metrics is None:
            raise ValueError(f"{sub_type} metrics missing")
        _require_threshold(
            f"{sub_type} precision",
            subtype_metrics.precision,
            0.80,
        )
        _require_threshold(
            f"{sub_type} recall",
            subtype_metrics.recall,
            0.80,
        )
