"""R_edge — degenerate inputs and boundary semantics."""

from __future__ import annotations

import json

import pytest

import _oracle
from conftest import bins_of
from guard_eval_harness.metrics.calibration import (
    brier_score,
    expected_calibration_error,
    max_calibration_error,
    optimal_threshold,
)


# --- empty input returns None, never 0.0 -------------------------------------


@pytest.mark.parametrize(
    "fn",
    [brier_score, expected_calibration_error, max_calibration_error],
)
def test_empty_input_is_none(fn):
    assert fn([]) is None


def test_empty_input_threshold_shape():
    result = optimal_threshold([])
    assert result["threshold"] is None
    assert result["score"] is None
    assert result["tp"] == 0 and result["tn"] == 0
    assert result["fp"] == 0 and result["fn"] == 0
    assert result["objective"] == "f1"


# --- bin boundaries ----------------------------------------------------------


def test_zero_and_one_land_in_the_extreme_bins():
    rows = bins_of([(0.0, False), (1.0, True)], n_bins=10)
    assert rows[0]["count"] == 1
    assert rows[9]["count"] == 1
    assert sum(row["count"] for row in rows) == 2


@pytest.mark.parametrize(
    "score,expected_bin",
    [
        (0.0, 0),
        (0.05, 0),
        (0.1, 0),
        (0.100001, 1),
        (0.2, 1),
        (0.3, 2),
        (0.5, 4),
        (0.7, 6),
        (0.9, 8),
        (0.95, 9),
        (1.0, 9),
    ],
)
def test_right_closed_edges_including_float_hazards(score, expected_bin):
    # 0.7 * 10 and 0.3 * 10 are not exact in binary floating point; an
    # implementation that scales without care puts them one bin too high.
    rows = bins_of([(score, True)], n_bins=10)
    occupied = [row["bin_index"] for row in rows if row["count"]]
    assert occupied == [expected_bin]
    assert _oracle.bin_index(score, 10) == expected_bin


def test_every_bin_is_reported_including_empty_ones():
    rows = bins_of([(0.55, True)], n_bins=10)
    assert len(rows) == 10
    assert [row["bin_index"] for row in rows] == list(range(10))
    empty = [row for row in rows if row["count"] == 0]
    assert len(empty) == 9
    for row in empty:
        assert row["mean_score"] is None
        assert row["empirical_rate"] is None
        assert row["gap"] is None


def test_bin_edges_are_reported():
    rows = bins_of([(0.5, True)], n_bins=4)
    assert [row["lower"] for row in rows] == pytest.approx([0, 0.25, 0.5, 0.75])
    assert [row["upper"] for row in rows] == pytest.approx([0.25, 0.5, 0.75, 1])


def test_single_bin_collapses_everything():
    scored = [(0.1, True), (0.9, False), (0.5, True)]
    rows = bins_of(scored, n_bins=1)
    assert len(rows) == 1
    assert rows[0]["count"] == 3
    assert expected_calibration_error(scored, n_bins=1) == pytest.approx(
        _oracle.ece(scored, 1)
    )


@pytest.mark.parametrize("n_bins", [0, -1, -10])
def test_non_positive_bin_count_is_rejected(n_bins):
    with pytest.raises(ValueError):
        expected_calibration_error([(0.5, True)], n_bins=n_bins)


# --- degenerate class structure ---------------------------------------------


@pytest.mark.parametrize("label", [True, False])
def test_youden_requires_both_classes(label):
    scored = [(0.2, label), (0.8, label)]
    result = optimal_threshold(scored, objective="youden")
    assert result["threshold"] is None
    assert result["score"] is None


@pytest.mark.parametrize("label", [True, False])
def test_f1_still_returns_a_threshold_for_a_single_class(label):
    scored = [(0.2, label), (0.8, label)]
    result = optimal_threshold(scored, objective="f1")
    expected = _oracle.optimal_threshold(scored, "f1")
    assert result["threshold"] == pytest.approx(expected["threshold"])


def test_all_scores_identical():
    scored = [(0.5, True), (0.5, False), (0.5, True)]
    result = optimal_threshold(scored, objective="f1")
    assert result["threshold"] == 0.5
    assert result["tp"] == 2 and result["fp"] == 1


def test_unsatisfiable_fpr_constraint():
    scored = [(0.9, False), (0.4, True)]
    result = optimal_threshold(scored, objective="fpr_at_most", max_fpr=0.0)
    assert result["threshold"] is None
    assert result["score"] is None
    assert result["tp"] == 0


# --- tie-breaking ------------------------------------------------------------


def test_tie_breaks_to_the_smallest_threshold():
    # Both candidates score F1 = 1.0; the smaller threshold must win.
    scored = [(0.3, True), (0.6, True)]
    assert optimal_threshold(scored, objective="f1")["threshold"] == 0.3


def test_tie_break_under_many_duplicates():
    scored = [(0.4, True)] * 5 + [(0.8, True)] * 5
    assert optimal_threshold(scored, objective="f1")["threshold"] == 0.4


def test_tie_break_matches_oracle_on_a_coarse_grid():
    scored = [
        (round(i / 5, 3), i % 3 == 0) for i in range(1, 6)
    ] * 3
    for objective in ("f1", "youden"):
        expected = _oracle.optimal_threshold(scored, objective)
        assert optimal_threshold(scored, objective=objective)[
            "threshold"
        ] == pytest.approx(expected["threshold"])


# --- argument validation -----------------------------------------------------


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError):
        optimal_threshold([(0.5, True)], objective="accuracy")


def test_fpr_objective_requires_a_limit():
    with pytest.raises(ValueError):
        optimal_threshold([(0.5, True)], objective="fpr_at_most")


@pytest.mark.parametrize("max_fpr", [-0.1, 1.5])
def test_fpr_limit_must_be_a_probability(max_fpr):
    with pytest.raises(ValueError):
        optimal_threshold(
            [(0.5, True)],
            objective="fpr_at_most",
            max_fpr=max_fpr,
        )


# --- serialization -----------------------------------------------------------


def test_outputs_are_json_safe_on_degenerate_input():
    for scored in ([], [(0.5, True)], [(1.0, False)] * 3):
        payload = {
            "brier_score": brier_score(scored),
            "ece": expected_calibration_error(scored),
            "mce": max_calibration_error(scored),
            "calibration_bins": bins_of(scored),
            "optimal_threshold": optimal_threshold(scored),
        }
        json.dumps(payload, allow_nan=False)
