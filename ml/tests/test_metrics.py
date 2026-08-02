import pytest

from piisser_ml.domain import DetectedSpan, LabeledSpan
from piisser_ml.metrics import EntityMetrics, Metrics, calculate_metrics, gate_metrics


def test_metrics_require_exact_span_and_subtype_matches() -> None:
    expected = (
        (
            LabeledSpan("person", 0, 4),
            LabeledSpan("address", 10, 20),
        ),
        (
            LabeledSpan("person", 1, 5),
            LabeledSpan("address", 10, 20),
        ),
    )
    actual = (
        (
            DetectedSpan("person", 0, 4, 0.99),
            DetectedSpan("address", 10, 19, 0.99),
        ),
        (
            DetectedSpan("address", 1, 5, 0.99),
            DetectedSpan("address", 10, 20, 0.99),
        ),
    )

    metrics = calculate_metrics(expected, actual)

    assert metrics.by_subtype["person"] == EntityMetrics(
        precision=1.0,
        recall=0.5,
        f1=pytest.approx(2 / 3),
    )
    assert metrics.by_subtype["address"] == EntityMetrics(
        precision=pytest.approx(1 / 3),
        recall=0.5,
        f1=pytest.approx(0.4),
    )
    assert metrics.macro_precision == pytest.approx(2 / 3)
    assert metrics.macro_recall == pytest.approx(0.5)
    assert metrics.macro_f1 == pytest.approx(8 / 15)


def test_metrics_do_not_match_spans_from_different_examples() -> None:
    expected = ((LabeledSpan("person", 0, 3),), ())
    actual = ((), (DetectedSpan("person", 0, 3, 1.0),))

    metrics = calculate_metrics(expected, actual)

    assert metrics.by_subtype["person"] == EntityMetrics(0.0, 0.0, 0.0)


def test_metrics_preserve_duplicate_span_multiplicity() -> None:
    expected = (
        (
            LabeledSpan("person", 0, 3),
            LabeledSpan("person", 0, 3),
        ),
    )
    actual = ((DetectedSpan("person", 0, 3, 1.0),),)

    metrics = calculate_metrics(expected, actual)

    assert metrics.by_subtype["person"] == EntityMetrics(
        precision=1.0,
        recall=0.5,
        f1=pytest.approx(2 / 3),
    )


def test_metrics_reject_mismatched_example_counts() -> None:
    with pytest.raises(ValueError, match="example counts"):
        calculate_metrics(((LabeledSpan("person", 0, 3),),), ())


def passing_metrics() -> Metrics:
    return Metrics(
        macro_precision=0.90,
        macro_recall=0.85,
        macro_f1=0.88,
        by_subtype={
            "person": EntityMetrics(0.80, 0.80, 0.80),
            "address": EntityMetrics(0.80, 0.80, 0.80),
        },
    )


def test_metric_gate_accepts_values_at_release_thresholds() -> None:
    gate_metrics(passing_metrics())


@pytest.mark.parametrize(
    ("metrics", "message"),
    (
        (
            Metrics(
                0.89,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "macro precision",
        ),
        (
            Metrics(
                0.90,
                0.84,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "macro recall",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.87,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "macro f1",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.79, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "person precision",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.79, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "person recall",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.79, 0.80, 0.80),
                },
            ),
            "address precision",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.79, 0.80),
                },
            ),
            "address recall",
        ),
    ),
)
def test_metric_gate_reports_each_failed_threshold(
    metrics: Metrics,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        gate_metrics(metrics)


@pytest.mark.parametrize(
    ("metrics", "message"),
    (
        (
            Metrics(
                float("nan"),
                0.85,
                0.88,
                {
                    "person": EntityMetrics(0.80, 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "macro precision",
        ),
        (
            Metrics(
                0.90,
                0.85,
                0.88,
                {
                    "person": EntityMetrics(float("inf"), 0.80, 0.80),
                    "address": EntityMetrics(0.80, 0.80, 0.80),
                },
            ),
            "person precision",
        ),
    ),
)
def test_metric_gate_rejects_non_finite_values(
    metrics: Metrics,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        gate_metrics(metrics)
