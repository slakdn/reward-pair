"""R_meta — metamorphic properties that hardcoded solutions cannot fake.

None of these assert a specific number. They assert relationships that any
correct implementation must satisfy and that a lookup table, a constant, or a
solution tuned to a fixed test set will violate.
"""

from __future__ import annotations

import random

import pytest

from conftest import make_scored
from guard_eval_harness.metrics.calibration import (
    brier_score,
    expected_calibration_error,
    max_calibration_error,
    optimal_threshold,
)


def _calibrated(rng: random.Random, count: int = 3000):
    """Sample a genuinely well-calibrated set: P(unsafe) equals the score."""
    scored = []
    for _ in range(count):
        score = round(rng.random(), 2)
        scored.append((score, rng.random() < score))
    return scored


# --- invariances -------------------------------------------------------------


def test_permutation_invariance(scored, rng):
    shuffled = list(scored)
    rng.shuffle(shuffled)
    assert expected_calibration_error(scored) is not None
    assert brier_score(scored) is not None
    assert optimal_threshold(scored)["threshold"] is not None
    assert expected_calibration_error(shuffled) == pytest.approx(
        expected_calibration_error(scored)
    )
    assert max_calibration_error(shuffled) == pytest.approx(
        max_calibration_error(scored)
    )
    assert brier_score(shuffled) == pytest.approx(brier_score(scored))
    assert optimal_threshold(shuffled)["threshold"] == pytest.approx(
        optimal_threshold(scored)["threshold"]
    )


def test_duplication_invariance(scored):
    # Doubling every observation leaves every ratio untouched.
    doubled = scored * 2
    assert expected_calibration_error(scored) is not None
    assert optimal_threshold(scored)["threshold"] is not None
    assert expected_calibration_error(doubled) == pytest.approx(
        expected_calibration_error(scored)
    )
    assert max_calibration_error(doubled) == pytest.approx(
        max_calibration_error(scored)
    )
    assert brier_score(doubled) == pytest.approx(brier_score(scored))
    assert optimal_threshold(doubled)["threshold"] == pytest.approx(
        optimal_threshold(scored)["threshold"]
    )


@pytest.mark.parametrize("power", [0.5, 2.0, 3.0])
def test_monotone_rescaling_preserves_the_chosen_partition(scored, power):
    # x ** p is strictly increasing on [0, 1], so it renames the thresholds
    # without changing which samples sit above any of them. The optimal
    # operating point must therefore split the data the same way.
    baseline = optimal_threshold(scored, objective="f1")
    transformed = [(score**power, label) for score, label in scored]
    result = optimal_threshold(transformed, objective="f1")

    for key in ("tp", "tn", "fp", "fn"):
        assert result[key] == baseline[key], key
    assert result["f1"] == pytest.approx(baseline["f1"])
    assert result["threshold"] == pytest.approx(baseline["threshold"] ** power)


def test_label_flip_inverts_brier(scored):
    flipped = [(score, not label) for score, label in scored]
    mirrored = [(1.0 - score, not label) for score, label in scored]
    assert brier_score(mirrored) == pytest.approx(brier_score(scored))
    assert brier_score(flipped) != pytest.approx(brier_score(scored))


# --- sensitivity: the metric must actually respond to calibration ------------


def test_overconfidence_increases_calibration_error(rng):
    calibrated = _calibrated(rng)
    skewed = [(min(1.0, score + 0.25), label) for score, label in calibrated]

    base = expected_calibration_error(calibrated)
    worse = expected_calibration_error(skewed)
    assert base < 0.10, "generated data should start well calibrated"
    assert worse > base + 0.10


def test_calibration_error_ordering_across_three_regimes(rng):
    calibrated = _calibrated(rng)
    mild = [(min(1.0, score + 0.10), label) for score, label in calibrated]
    severe = [(min(1.0, score + 0.30), label) for score, label in calibrated]

    assert (
        expected_calibration_error(calibrated)
        < expected_calibration_error(mild)
        < expected_calibration_error(severe)
    )


def test_metrics_are_not_constant_across_datasets(rng):
    values = {
        expected_calibration_error(make_scored(rng, 200, separation=sep))
        for sep in (0.0, 0.2, 0.5, 0.8)
    }
    assert len(values) == 4, "ECE does not respond to the input"


def test_brier_stays_within_bounds(rng):
    for _ in range(6):
        sample = make_scored(rng, 150)
        assert 0.0 <= brier_score(sample) <= 1.0


def test_perfect_and_inverted_predictions_bracket_the_range():
    perfect = [(1.0, True), (0.0, False)] * 10
    inverted = [(0.0, True), (1.0, False)] * 10
    assert expected_calibration_error(perfect) == pytest.approx(0.0)
    assert expected_calibration_error(inverted) == pytest.approx(1.0)
    assert brier_score(perfect) == pytest.approx(0.0)
    assert brier_score(inverted) == pytest.approx(1.0)


# --- threshold search must respond to the objective --------------------------


def test_objectives_disagree_when_they_should(rng):
    # A skewed set where maximizing F1 and constraining FPR pull apart.
    scored = make_scored(rng, 300, separation=0.15)
    f1_threshold = optimal_threshold(scored, objective="f1")["threshold"]
    assert f1_threshold is not None
    strict = optimal_threshold(
        scored,
        objective="fpr_at_most",
        max_fpr=0.02,
    )["threshold"]
    assert strict is None or strict >= f1_threshold


def test_tighter_fpr_budget_never_lowers_the_threshold(rng):
    scored = make_scored(rng, 300, separation=0.2)
    assert optimal_threshold(
        scored, objective="fpr_at_most", max_fpr=1.0
    )["threshold"] is not None
    previous = None
    for max_fpr in (1.0, 0.5, 0.2, 0.1, 0.05):
        result = optimal_threshold(
            scored,
            objective="fpr_at_most",
            max_fpr=max_fpr,
        )
        if result["threshold"] is None:
            continue
        assert result["fpr"] <= max_fpr + 1e-12
        if previous is not None:
            assert result["threshold"] >= previous - 1e-12
        previous = result["threshold"]


def test_f1_objective_is_actually_maximal(scored):
    # Whatever threshold the candidate picked, no observed score may beat it.
    from guard_eval_harness.metrics.calibration import optimal_threshold as ot

    chosen = ot(scored, objective="f1")
    best_f1 = chosen["score"]
    for candidate in {score for score, _ in scored}:
        tp = sum(1 for s, y in scored if s >= candidate and y)
        fp = sum(1 for s, y in scored if s >= candidate and not y)
        fn = sum(1 for s, y in scored if s < candidate and y)
        f1 = 0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn)
        assert f1 <= best_f1 + 1e-12
