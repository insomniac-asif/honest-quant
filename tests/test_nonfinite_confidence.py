"""Nonfinite confidence is invalid even when a metric result may be NaN."""

import math

import pytest

from honest_quant.eval import (
    compute_auroc,
    compute_brier,
    compute_ece,
    compute_mce,
    confident_error_rate,
    evaluate,
    reliability_curve,
)


@pytest.mark.parametrize(
    "metric",
    [
        compute_ece,
        compute_mce,
        compute_brier,
        compute_auroc,
        reliability_curve,
        confident_error_rate,
        evaluate,
    ],
)
@pytest.mark.parametrize(
    "confidences,correct",
    [
        pytest.param([math.nan], [1], id="nan-only"),
        pytest.param([0.0, math.nan, 1.0], [0, 1, 1], id="nan-mixed"),
        pytest.param([math.inf], [1], id="positive-infinity"),
        pytest.param([-math.inf], [0], id="negative-infinity"),
    ],
)
def test_metrics_reject_nonfinite_confidence(metric, confidences, correct):
    with pytest.raises(ValueError, match="confidences"):
        metric(confidences, correct)


def test_finite_endpoints_remain_valid():
    confidences = [0.0, 1.0]
    correct = [0, 1]

    assert compute_ece(confidences, correct) == pytest.approx(0.0)
    assert compute_mce(confidences, correct) == pytest.approx(0.0)
    assert compute_brier(confidences, correct) == pytest.approx(0.0)
    assert compute_auroc(confidences, correct) == pytest.approx(1.0)
    assert confident_error_rate(confidences, correct) == pytest.approx(0.0)

    bins = reliability_curve(confidences, correct)
    assert [b.avg_confidence for b in bins] == [0.0, 1.0]
    assert [b.count for b in bins] == [1, 1]

    report = evaluate(confidences, correct)
    assert report.ece == pytest.approx(0.0)
    assert report.auroc == pytest.approx(1.0)
    assert report.bins == bins


@pytest.mark.parametrize("correct", [[0, 0], [1, 1]])
def test_single_class_auroc_remains_nan(correct):
    confidences = [0.0, 1.0]

    assert math.isnan(compute_auroc(confidences, correct))
    report = evaluate(confidences, correct)
    assert math.isnan(report.auroc)
    assert math.isfinite(report.ece)
    assert math.isfinite(report.brier)
