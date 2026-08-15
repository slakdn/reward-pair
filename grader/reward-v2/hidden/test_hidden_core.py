"""R_core --- the correctors must actually correct, and stay monotone.

These grade the fitted *function*, never the optimisation path or the internal
representation, so any convergent Platt fit and any correct PAV implementation
pass regardless of how they were written.
"""

from __future__ import annotations

import math

import pytest

from conftest import GRID, calibrators, make_pairs


def _ece(scored, n_bins=10):
    """Expected calibration error, computed here so the grade does not
    depend on the candidate's own metric implementation."""
    totals = [[0, 0.0, 0.0] for _ in range(n_bins)]
    for score, label in scored:
        index = min(n_bins - 1, max(0, math.ceil(round(score * n_bins, 12)) - 1))
        totals[index][0] += 1
        totals[index][1] += score
        totals[index][2] += 1.0 if label else 0.0
    n = len(scored)
    return sum(
        (count / n) * abs(positives / count - scores / count)
        for count, scores, positives in totals
        if count
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_output_is_monotone(pairs, method):
    mapped = calibrators()[method]().fit(pairs).transform(GRID)
    for lower, upper in zip(mapped, mapped[1:]):
        assert lower <= upper + 1e-9


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_output_is_bounded(pairs, method):
    mapped = calibrators()[method]().fit(pairs).transform(GRID)
    assert all(0.0 <= value <= 1.0 for value in mapped)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_fit_returns_self(pairs, method):
    instance = calibrators()[method]()
    assert instance.fit(pairs) is instance


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_correction_reduces_calibration_error(rng, method):
    """The whole point: a fitted corrector must improve calibration."""
    train = make_pairs(rng, 400, skew=0.45)
    holdout = make_pairs(rng, 400, skew=0.45)
    calibrator = calibrators()[method]().fit(train)

    before = _ece(holdout)
    after = _ece(
        list(
            zip(
                calibrator.transform([s for s, _ in holdout]),
                [label for _, label in holdout],
            )
        )
    )
    assert before > 0.05, "the generated data should start miscalibrated"
    assert after < before * 0.7


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_ranking_is_preserved(pairs, method):
    """A monotone map may create ties but must never re-order."""
    calibrator = calibrators()[method]().fit(pairs)
    raw = sorted({score for score, _ in pairs})
    mapped = calibrator.transform(raw)
    for (a, b), (fa, fb) in zip(zip(raw, raw[1:]), zip(mapped, mapped[1:])):
        assert a <= b
        assert fa <= fb + 1e-9


def test_isotonic_recovers_a_known_step():
    """PAV on a clean staircase must reproduce the block means."""
    pairs = (
        [(0.1, False)] * 8
        + [(0.4, False)] * 5
        + [(0.4, True)] * 5
        + [(0.9, True)] * 8
    )
    mapped = calibrators()["isotonic"]().fit(pairs).transform([0.1, 0.4, 0.9])
    assert mapped[0] == pytest.approx(0.0, abs=1e-9)
    assert mapped[1] == pytest.approx(0.5, abs=1e-9)
    assert mapped[2] == pytest.approx(1.0, abs=1e-9)


def test_isotonic_pools_violating_blocks():
    """A decreasing pair of blocks must be pooled into their joint mean."""
    pairs = [(0.2, True)] * 3 + [(0.8, False)] * 1
    mapped = calibrators()["isotonic"]().fit(pairs).transform([0.2, 0.8])
    assert mapped[0] == pytest.approx(0.75, abs=1e-9)
    assert mapped[1] == pytest.approx(0.75, abs=1e-9)


def test_platt_is_a_sigmoid_of_the_score(pairs):
    """Two parameters only: the fit must be exactly logistic in the score."""
    calibrator = calibrators()["platt"]().fit(pairs)
    probes = [0.15, 0.35, 0.55, 0.75]
    mapped = calibrator.transform(probes)

    def logit(p):
        p = min(1 - 1e-12, max(1e-12, p))
        return math.log(p / (1 - p))

    logits = [logit(value) for value in mapped]
    slopes = [
        (logits[i + 1] - logits[i]) / (probes[i + 1] - probes[i])
        for i in range(len(probes) - 1)
    ]
    assert max(slopes) - min(slopes) < 1e-4, "not a two-parameter sigmoid"


def test_platt_stays_finite_on_separable_data():
    """Without Platt's label smoothing the fit runs off to infinity."""
    pairs = [(0.1, False)] * 20 + [(0.9, True)] * 20
    mapped = calibrators()["platt"]().fit(pairs).transform([0.1, 0.9])
    assert all(math.isfinite(value) for value in mapped)
    assert 0.0 < mapped[0] < 0.5
    assert 0.5 < mapped[1] < 1.0


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_holds_across_independent_draws(rng, method):
    for _ in range(5):
        sample = make_pairs(rng, 150)
        mapped = calibrators()[method]().fit(sample).transform(GRID)
        assert all(0.0 <= v <= 1.0 for v in mapped)
        for lower, upper in zip(mapped, mapped[1:]):
            assert lower <= upper + 1e-9
