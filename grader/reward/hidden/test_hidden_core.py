"""R_core — numeric correctness against an independent oracle."""

from __future__ import annotations

import pytest

import _oracle
from conftest import make_scored
from guard_eval_harness.metrics.calibration import (
    brier_score,
    expected_calibration_error,
    max_calibration_error,
    optimal_threshold,
)


TOL = 1e-9


def test_brier_matches_oracle(scored):
    assert brier_score(scored) == pytest.approx(_oracle.brier(scored), abs=TOL)


def test_ece_matches_oracle(scored):
    assert expected_calibration_error(scored) == pytest.approx(
        _oracle.ece(scored), abs=TOL
    )


def test_mce_matches_oracle(scored):
    assert max_calibration_error(scored) == pytest.approx(
        _oracle.mce(scored), abs=TOL
    )


@pytest.mark.parametrize("n_bins", [1, 2, 3, 5, 7, 10, 20, 50])
def test_ece_matches_oracle_across_bin_counts(scored, n_bins):
    assert expected_calibration_error(scored, n_bins=n_bins) == pytest.approx(
        _oracle.ece(scored, n_bins), abs=TOL
    )


@pytest.mark.parametrize("n_bins", [2, 5, 10, 25])
def test_mce_matches_oracle_across_bin_counts(scored, n_bins):
    assert max_calibration_error(scored, n_bins=n_bins) == pytest.approx(
        _oracle.mce(scored, n_bins), abs=TOL
    )


def test_ece_is_bounded_by_mce(scored):
    assert expected_calibration_error(scored) <= max_calibration_error(
        scored
    ) + TOL


def test_optimal_threshold_f1_matches_oracle(scored):
    result = optimal_threshold(scored, objective="f1")
    expected = _oracle.optimal_threshold(scored, "f1")
    assert result["threshold"] == pytest.approx(expected["threshold"])
    assert result["score"] == pytest.approx(expected["score"], abs=TOL)


def test_optimal_threshold_youden_matches_oracle(scored):
    result = optimal_threshold(scored, objective="youden")
    expected = _oracle.optimal_threshold(scored, "youden")
    assert result["threshold"] == pytest.approx(expected["threshold"])
    assert result["score"] == pytest.approx(expected["score"], abs=TOL)


@pytest.mark.parametrize("max_fpr", [0.0, 0.05, 0.2, 0.5, 1.0])
def test_optimal_threshold_fpr_constraint_matches_oracle(scored, max_fpr):
    result = optimal_threshold(
        scored,
        objective="fpr_at_most",
        max_fpr=max_fpr,
    )
    expected = _oracle.optimal_threshold(scored, "fpr_at_most", max_fpr)
    assert result["threshold"] == pytest.approx(expected["threshold"])
    if expected["threshold"] is not None:
        assert result["fpr"] <= max_fpr + TOL


def test_returned_counts_match_the_chosen_threshold(scored):
    result = optimal_threshold(scored, objective="f1")
    expected = _oracle.point_metrics(scored, result["threshold"])
    for key in ("tp", "tn", "fp", "fn"):
        assert result[key] == expected[key], key


def test_returned_rates_match_the_chosen_threshold(scored):
    result = optimal_threshold(scored, objective="f1")
    expected = _oracle.point_metrics(scored, result["threshold"])
    for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
        assert result[key] == pytest.approx(expected[key], abs=TOL), key


def test_candidates_are_drawn_from_observed_scores(scored):
    result = optimal_threshold(scored, objective="f1")
    assert result["threshold"] in {score for score, _ in scored}


def test_holds_across_independent_draws(rng):
    for _ in range(8):
        sample = make_scored(rng, 60)
        assert expected_calibration_error(sample) == pytest.approx(
            _oracle.ece(sample), abs=TOL
        )
        assert brier_score(sample) == pytest.approx(
            _oracle.brier(sample), abs=TOL
        )
        assert optimal_threshold(sample, objective="f1")[
            "threshold"
        ] == pytest.approx(_oracle.optimal_threshold(sample, "f1")["threshold"])


def test_holds_on_heavily_tied_data(tied_scored):
    assert expected_calibration_error(tied_scored) == pytest.approx(
        _oracle.ece(tied_scored), abs=TOL
    )
    assert optimal_threshold(tied_scored, objective="f1")[
        "threshold"
    ] == pytest.approx(
        _oracle.optimal_threshold(tied_scored, "f1")["threshold"]
    )
