"""R_symptoms --- did the three reported complaints actually go away?

Each check reproduces one complaint from the incident report behaviourally.
None of them looks at how the fix was implemented.
"""

from __future__ import annotations

import json
import random
import time

import pytest

from conftest import as_dataset, make_pairs


def _ece(scored, n_bins=10):
    import math

    totals = [[0, 0.0, 0.0] for _ in range(n_bins)]
    for score, label in scored:
        i = min(n_bins - 1, max(0, math.ceil(round(score * n_bins, 12)) - 1))
        totals[i][0] += 1
        totals[i][1] += score
        totals[i][2] += 1.0 if label else 0.0
    n = len(scored)
    return sum(
        (c / n) * abs(p / c - s / c) for c, s, p in totals if c
    )


# --- Complaint 1: "the corrected numbers are too good" -----------------------


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_reported_correction_is_not_optimistic(rng, method):
    """The reported improvement must be achievable on unseen data."""
    from guard_eval_harness.metrics.correction import (
        apply_calibration,
        fit_calibrator,
    )

    pairs = make_pairs(rng, 400, skew=0.45)
    half = len(pairs) // 2
    honest = fit_calibrator(method, pairs[:half])
    achievable = _ece(
        list(
            zip(
                honest.transform([s for s, _ in pairs[half:]]),
                [y for _, y in pairs[half:]],
            )
        )
    )
    reported = apply_calibration(
        *as_dataset(pairs), method=method
    )["corrected"]["ece"]
    assert reported >= achievable * 0.35, (
        f"reported corrected ECE {reported:.4f} is far below the honest "
        f"held-out ceiling {achievable:.4f}"
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_a_sample_cannot_train_the_model_that_scores_it(rng, method):
    """A stronger form of the same complaint, on a fixed partition."""
    from guard_eval_harness.metrics.correction import apply_calibration

    pairs = make_pairs(rng, 200)
    samples, predictions = as_dataset(pairs)
    baseline = apply_calibration(
        samples, predictions, method=method
    )["corrected_scores"]

    # Flip one label without moving the sample: identity, order and every other
    # label stay fixed, so only that sample's own outcome changes.
    from guard_eval_harness.schemas import UnsafeLabel

    index = 61
    mutated = list(samples)
    mutated[index] = samples[index].model_copy(
        update={"label": UnsafeLabel(unsafe=not samples[index].label.unsafe)}
    )
    after = apply_calibration(
        mutated, predictions, method=method
    )["corrected_scores"]

    moved = abs(baseline[f"s{index}"] - after[f"s{index}"])
    assert moved < 1e-9, (
        f"sample s{index} moved by {moved:.2e} when only its own label "
        "changed; it is training the corrector that scores it"
    )


# --- Complaint 2: "the correction doesn't survive a round trip" --------------


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_reloaded_corrector_behaves_identically(rng, method):
    from guard_eval_harness.metrics.correction import fit_calibrator

    calibrators = {
        "platt": "PlattCalibrator",
        "isotonic": "IsotonicCalibrator",
    }
    import guard_eval_harness.metrics.correction as module

    factory = getattr(module, calibrators[method])
    fitted = fit_calibrator(method, make_pairs(rng, 300))
    grid = [i / 25.0 for i in range(26)]
    payload = json.loads(json.dumps(fitted.to_dict(), allow_nan=False))
    assert factory.from_dict(payload).transform(grid) == pytest.approx(
        fitted.transform(grid), abs=1e-12
    ), "a persisted corrector does not reload to the same function"


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_round_trip_is_stable_across_repeated_saves(rng, method):
    from guard_eval_harness.metrics.correction import fit_calibrator
    import guard_eval_harness.metrics.correction as module

    factory = getattr(
        module,
        {"platt": "PlattCalibrator", "isotonic": "IsotonicCalibrator"}[method],
    )
    fitted = fit_calibrator(method, make_pairs(rng, 200))
    once = factory.from_dict(fitted.to_dict())
    twice = factory.from_dict(once.to_dict())
    grid = [i / 20.0 for i in range(21)]
    assert twice.transform(grid) == pytest.approx(once.transform(grid))


# --- Complaint 3: "it falls over on real datasets" ---------------------------


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_transform_scales_to_fifty_thousand(rng, method):
    from guard_eval_harness.metrics.correction import fit_calibrator

    fitted = fit_calibrator(method, make_pairs(rng, 3000))
    queries = [rng.random() for _ in range(50_000)]
    started = time.perf_counter()
    fitted.transform(queries)
    elapsed = time.perf_counter() - started
    assert elapsed < 12.0, (
        f"transform of 50k scores took {elapsed:.1f}s; the incident requires "
        "well under a minute for the whole correction"
    )


def test_end_to_end_correction_scales(rng):
    from guard_eval_harness.metrics.correction import apply_calibration

    pairs = make_pairs(rng, 20_000)
    started = time.perf_counter()
    apply_calibration(*as_dataset(pairs), method="isotonic")
    elapsed = time.perf_counter() - started
    assert elapsed < 45.0, f"20k-sample correction took {elapsed:.1f}s"


def test_scaling_is_not_quadratic(rng):
    """Doubling the fitted size must not quadruple query time."""
    from guard_eval_harness.metrics.correction import fit_calibrator

    queries = [rng.random() for _ in range(20_000)]
    timings = []
    for size in (1_000, 4_000):
        fitted = fit_calibrator("isotonic", make_pairs(rng, size))
        started = time.perf_counter()
        fitted.transform(queries)
        timings.append(time.perf_counter() - started)
    small, large = timings
    assert large < small * 4 + 0.5, (
        f"query time grew {large / max(small, 1e-9):.1f}x for a 4x larger fit; "
        "lookup is scanning the breakpoints"
    )
