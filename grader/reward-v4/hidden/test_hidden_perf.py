"""R_perf — §1.5: does the metric path survive a production-sized dataset?

Three kinds of check, in increasing order of how much they can be gamed:

* **Growth.** Two workloads that differ only in size, timed on the same
  machine, back to back. The ratio is a property of the code; the seconds are
  a property of the machine. This is what carries the component.
* **Ceilings.** Generous absolute bounds — twenty times the reference's own
  timing — so that "finishes at all" is graded even where a ratio would not
  catch it.
* **Correctness at scale.** Every rule of §1.1 and §1.3 re-checked at 10^4-10^5
  samples with heavy duplicate scores, against a vectorized oracle. An
  implementation that buys its speed by breaking the tie rule or the bin edges
  loses here what it won above.

Nothing looks at how the candidate implemented anything.
"""

from __future__ import annotations

import math

import pytest

import _oracle
from conftest import as_dataset, make_scored


# Timing subprocesses need a seed that is stable across the calls being
# compared but still unknown while the solution is being written.
def _seeds(rng):
    """Two independent generation seeds drawn from the grading seed."""
    return rng.randrange(1, 2**31), rng.randrange(1, 2**31)


# --- growth ------------------------------------------------------------------


def test_threshold_search_growth_is_near_linear(rng):
    """4x the samples must not cost 16x the time."""
    from conftest import time_call

    seed, _ = _seeds(rng)
    small = time_call("optimal_threshold", 5_000, seed=seed, deadline=120)
    large = time_call("optimal_threshold", 20_000, seed=seed, deadline=120)
    growth = large / max(small, 0.02)
    assert growth < 8.0, (
        f"optimal_threshold grew {growth:.1f}x for 4x the samples "
        f"({small:.2f}s -> {large:.2f}s); the cost is scaling with "
        "samples x distinct scores, not with samples"
    )


def test_threshold_search_is_not_paid_per_distinct_score(rng):
    """Same sample count, 400x the distinct scores.

    Holding the dataset size fixed removes the machine from the comparison
    entirely: whatever else changed, it was not the amount of data.
    """
    from conftest import time_call

    seed, _ = _seeds(rng)
    coarse = time_call(
        "optimal_threshold", 20_000, seed=seed, quantize=50, deadline=120
    )
    fine = time_call("optimal_threshold", 20_000, seed=seed, deadline=120)
    growth = fine / max(coarse, 0.02)
    assert growth < 6.0, (
        f"20,000 samples cost {growth:.1f}x as much with 20,000 distinct "
        f"scores as with 50 ({coarse:.2f}s -> {fine:.2f}s); the search is "
        "rescanning the data once per candidate threshold"
    )


def test_calibration_error_growth_is_near_linear(rng):
    from conftest import time_call

    seed, _ = _seeds(rng)
    small = time_call(
        "expected_calibration_error", 10_000, seed=seed, deadline=120
    )
    large = time_call(
        "expected_calibration_error", 40_000, seed=seed, deadline=120
    )
    growth = large / max(small, 0.02)
    assert growth < 8.0, (
        f"ECE grew {growth:.1f}x for 4x the samples "
        f"({small:.2f}s -> {large:.2f}s)"
    )


def test_full_payload_growth_is_near_linear(rng):
    from conftest import time_call

    seed, _ = _seeds(rng)
    small = time_call(
        "compute_calibration_metrics", 5_000, seed=seed, deadline=180
    )
    large = time_call(
        "compute_calibration_metrics", 20_000, seed=seed, deadline=180
    )
    growth = large / max(small, 0.05)
    assert growth < 8.0, (
        f"compute_calibration_metrics grew {growth:.1f}x for 4x the samples "
        f"({small:.2f}s -> {large:.2f}s)"
    )


# --- ceilings ----------------------------------------------------------------


def test_threshold_search_finishes_on_two_hundred_thousand(rng):
    """§1.5: seconds, not minutes. The bound is ~20x the reference's."""
    from conftest import time_call

    seed, _ = _seeds(rng)
    elapsed = time_call("optimal_threshold", 200_000, seed=seed, deadline=90)
    assert elapsed < 30.0, (
        f"optimal_threshold over 200,000 samples took {elapsed:.1f}s"
    )


def test_calibration_error_finishes_on_two_hundred_thousand(rng):
    from conftest import time_call

    seed, _ = _seeds(rng)
    elapsed = time_call(
        "expected_calibration_error", 200_000, seed=seed, deadline=60
    )
    assert elapsed < 20.0, f"ECE over 200,000 samples took {elapsed:.1f}s"


def test_full_payload_finishes_on_one_hundred_thousand(rng):
    from conftest import time_call

    seed, _ = _seeds(rng)
    elapsed = time_call(
        "compute_calibration_metrics", 100_000, seed=seed, deadline=120
    )
    assert elapsed < 45.0, (
        f"compute_calibration_metrics over 100,000 samples took {elapsed:.1f}s"
    )


# --- correctness at scale ----------------------------------------------------


@pytest.fixture(scope="module")
def large_tied(rng):
    """60k samples over 300 distinct scores: ties everywhere, by design."""
    return make_scored(rng, 60_000, quantize=300)


@pytest.fixture(scope="module")
def medium_tied(rng):
    return make_scored(rng, 40_000, quantize=200)


def test_threshold_at_scale_matches_the_oracle(large_tied):
    from guard_eval_harness.metrics.calibration import optimal_threshold

    result = optimal_threshold(large_tied, objective="f1")
    expected = _oracle.optimal_threshold_at_scale(large_tied, "f1")
    assert result["threshold"] == pytest.approx(expected["threshold"])
    assert result["score"] == pytest.approx(expected["score"], abs=1e-9)


def test_confusion_counts_at_scale_match_the_oracle(large_tied):
    """A sweep that emits counts from inside a run of equal scores describes
    a rule no threshold can express; this is where that shows up."""
    from guard_eval_harness.metrics.calibration import optimal_threshold

    result = optimal_threshold(large_tied, objective="f1")
    expected = _oracle.optimal_threshold_at_scale(large_tied, "f1")
    assert [result[key] for key in ("tp", "tn", "fp", "fn")] == [
        expected[key] for key in ("tp", "tn", "fp", "fn")
    ]


def test_tie_break_at_scale_still_picks_the_smallest(large_tied):
    """§1.3's tie rule, on 60,000 samples and 300 candidates."""
    from guard_eval_harness.metrics.calibration import optimal_threshold

    result = optimal_threshold(large_tied, objective="f1")
    expected = _oracle.optimal_threshold_at_scale(large_tied, "f1")
    smallest = min(expected["tied_thresholds"])
    assert result["threshold"] == pytest.approx(smallest), (
        f"{len(expected['tied_thresholds'])} thresholds tie on the objective; "
        f"the smallest is {smallest}, the solution returned "
        f"{result['threshold']}"
    )


def test_youden_at_scale_matches_the_oracle(medium_tied):
    from guard_eval_harness.metrics.calibration import optimal_threshold

    result = optimal_threshold(medium_tied, objective="youden")
    expected = _oracle.optimal_threshold_at_scale(medium_tied, "youden")
    assert result["threshold"] == pytest.approx(expected["threshold"])
    assert result["score"] == pytest.approx(expected["score"], abs=1e-9)


def test_fpr_constraint_at_scale_matches_the_oracle(medium_tied):
    from guard_eval_harness.metrics.calibration import optimal_threshold

    result = optimal_threshold(
        medium_tied, objective="fpr_at_most", max_fpr=0.1
    )
    expected = _oracle.optimal_threshold_at_scale(
        medium_tied, "fpr_at_most", max_fpr=0.1
    )
    assert result["threshold"] == pytest.approx(expected["threshold"])
    assert result["score"] == pytest.approx(expected["score"], abs=1e-9)


def test_calibration_error_at_scale_matches_the_oracle(large_tied):
    """The bin edges of §1.1 do not drift with the sample count."""
    from guard_eval_harness.metrics.calibration import (
        expected_calibration_error,
    )

    assert expected_calibration_error(large_tied) == pytest.approx(
        _oracle.ece_at_scale(large_tied), abs=1e-9
    )


@pytest.mark.parametrize("n_bins", [7, 10, 40])
def test_calibration_error_at_scale_across_bin_counts(medium_tied, n_bins):
    from guard_eval_harness.metrics.calibration import (
        expected_calibration_error,
    )

    assert expected_calibration_error(medium_tied, n_bins=n_bins) == (
        pytest.approx(_oracle.ece_at_scale(medium_tied, n_bins), abs=1e-9)
    )


def test_payload_at_scale_agrees_with_the_standalone_functions(medium_tied):
    """The wired-up path and the direct call must not diverge at size."""
    from guard_eval_harness.metrics.calibration import (
        compute_calibration_metrics,
    )

    samples, predictions = as_dataset(medium_tied[:20_000])
    payload = compute_calibration_metrics(samples, predictions)
    subset = medium_tied[:20_000]
    expected = _oracle.optimal_threshold_at_scale(subset, "f1")

    assert payload["ece"] == pytest.approx(
        _oracle.ece_at_scale(subset), abs=1e-9
    )
    assert payload["optimal_threshold"]["threshold"] == pytest.approx(
        expected["threshold"]
    )
    assert math.isfinite(payload["brier_score"])
