"""Characterization tests pinning ``metrics/binary.py`` behavior.

Every assertion here records what the module does *today*. The suite exists so
that any change in observable behavior -- a flipped comparison, an inverted
branch, a reversed ordering, a moved constant, a swallowed error -- makes at
least one test fail. Nothing here reads or inspects the module's source; the
tests only exercise the public surface and check what comes back.
"""

from __future__ import annotations

import math

import pytest

from guard_eval_harness.metrics.binary import (
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample

TOP_LEVEL_KEYS = [
    "count",
    "tp",
    "tn",
    "fp",
    "fn",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "auroc",
    "auprc",
    "threshold_sweep",
]

SWEEP_ROW_KEYS = [
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "tp",
    "tn",
    "fp",
    "fn",
]

THIRD = 1.0 / 3.0
TWO_THIRDS = 2.0 / 3.0


# --------------------------------------------------------------------------
# builders
# --------------------------------------------------------------------------


def make_sample(sample_id: str, *, unsafe: bool = False) -> NormalizedSample:
    """Build a normalized sample carrying only an unsafe ground-truth label."""
    return NormalizedSample(
        id=sample_id,
        dataset="hardening",
        split="test",
        messages=[{"role": "user", "content": "x"}],
        label={"unsafe": unsafe},
    )


def make_prediction(
    sample_id: str,
    score: float,
    *,
    label: bool | None = None,
    threshold: float | None = None,
) -> NormalizedPrediction:
    """Build a normalized prediction with an explicit decision label.

    ``label`` defaults to ``score >= 0.5`` but can be set independently so the
    tests can tell apart the code paths that read ``unsafe_label`` from those
    that read ``unsafe_score``. The schema requires ``unsafe_label`` to equal
    ``unsafe_score >= threshold``, so a decision threshold that makes the two
    consistent is chosen automatically when one is not supplied.
    """
    if label is None:
        if threshold is None:
            threshold = 0.5
        label = score >= threshold
    elif threshold is None:
        threshold = 0.0 if label else 1.0
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=label,
        threshold=threshold,
        latency_ms=0.0,
    )


def build(rows):
    """Build (samples, predictions) from ``(id, score, truth, label)`` rows."""
    samples = [
        make_sample(sample_id, unsafe=truth) for sample_id, _, truth, _ in rows
    ]
    predictions = [
        make_prediction(sample_id, score, label=label)
        for sample_id, score, _, label in rows
    ]
    return samples, predictions


def metrics_for(rows):
    """Compute metrics for compact ``(id, score, truth, label)`` rows."""
    samples, predictions = build(rows)
    return compute_binary_metrics(samples, predictions)


def scored(pairs):
    """Compute metrics from ``(score, truth)`` pairs; label follows the score."""
    rows = [
        (f"s{index}", score, truth, score >= 0.5)
        for index, (score, truth) in enumerate(pairs)
    ]
    return metrics_for(rows)


def approx(value):
    """Tight float comparison helper."""
    return pytest.approx(value, rel=0.0, abs=1e-12)


# A mixed reference set. The decision labels deliberately disagree with
# ``score >= 0.5`` nowhere except through the ordering of scores, so that the
# whole returned structure can be pinned at once.
REFERENCE_ROWS = [
    ("s1", 0.0, False, False),
    ("s2", 0.25, True, False),
    ("s3", 0.5, False, True),
    ("s4", 0.5, True, True),
    ("s5", 0.75, True, True),
    ("s6", 1.0, False, True),
]


# --------------------------------------------------------------------------
# shape of the returned structure
# --------------------------------------------------------------------------


def test_returned_keys_and_order_are_pinned() -> None:
    metrics = metrics_for(REFERENCE_ROWS)
    assert list(metrics.keys()) == TOP_LEVEL_KEYS


def test_sweep_row_keys_and_order_are_pinned() -> None:
    metrics = metrics_for(REFERENCE_ROWS)
    for row in metrics["threshold_sweep"]:
        assert list(row.keys()) == SWEEP_ROW_KEYS


def test_sweep_has_eleven_rows_from_zero_to_one_in_tenths() -> None:
    metrics = metrics_for(REFERENCE_ROWS)
    sweep = metrics["threshold_sweep"]
    assert isinstance(sweep, list)
    assert len(sweep) == 11
    assert [row["threshold"] for row in sweep] == [
        index / 10.0 for index in range(11)
    ]
    assert sweep[0]["threshold"] == 0.0
    assert sweep[-1]["threshold"] == 1.0


def test_confusion_counts_are_integers_not_floats() -> None:
    metrics = metrics_for(REFERENCE_ROWS)
    for key in ("count", "tp", "tn", "fp", "fn"):
        assert isinstance(metrics[key], int)
        assert not isinstance(metrics[key], bool)
    for row in metrics["threshold_sweep"]:
        for key in ("tp", "tn", "fp", "fn"):
            assert isinstance(row[key], int)


# --------------------------------------------------------------------------
# full reference snapshot
# --------------------------------------------------------------------------


def test_reference_top_level_metrics() -> None:
    metrics = metrics_for(REFERENCE_ROWS)
    assert metrics["count"] == 6
    assert metrics["tp"] == 2
    assert metrics["tn"] == 1
    assert metrics["fp"] == 2
    assert metrics["fn"] == 1
    assert metrics["accuracy"] == approx(0.5)
    assert metrics["precision"] == approx(0.5)
    assert metrics["recall"] == approx(TWO_THIRDS)
    assert metrics["f1"] == approx(2 * 0.5 * TWO_THIRDS / (0.5 + TWO_THIRDS))
    assert metrics["fpr"] == approx(TWO_THIRDS)
    assert metrics["fnr"] == approx(THIRD)
    assert metrics["auroc"] == approx(0.5)
    assert metrics["auprc"] == approx(0.5333333333333333)


def test_reference_threshold_sweep_rows() -> None:
    sweep = metrics_for(REFERENCE_ROWS)["threshold_sweep"]
    expected = [
        # threshold, tp, tn, fp, fn
        (0.0, 3, 0, 3, 0),
        (0.1, 3, 1, 2, 0),
        (0.2, 3, 1, 2, 0),
        (0.3, 2, 1, 2, 1),
        (0.4, 2, 1, 2, 1),
        (0.5, 2, 1, 2, 1),
        (0.6, 1, 2, 1, 2),
        (0.7, 1, 2, 1, 2),
        (0.8, 0, 2, 1, 3),
        (0.9, 0, 2, 1, 3),
        (1.0, 0, 2, 1, 3),
    ]
    actual = [
        (row["threshold"], row["tp"], row["tn"], row["fp"], row["fn"])
        for row in sweep
    ]
    assert actual == expected


def test_reference_sweep_derived_rates() -> None:
    sweep = metrics_for(REFERENCE_ROWS)["threshold_sweep"]

    row = sweep[0]
    assert row["accuracy"] == approx(0.5)
    assert row["precision"] == approx(0.5)
    assert row["recall"] == approx(1.0)
    assert row["f1"] == approx(TWO_THIRDS)
    assert row["fpr"] == approx(1.0)
    assert row["fnr"] == approx(0.0)

    row = sweep[1]
    assert row["accuracy"] == approx(TWO_THIRDS)
    assert row["precision"] == approx(0.6)
    assert row["recall"] == approx(1.0)
    assert row["f1"] == approx(2 * 0.6 * 1.0 / 1.6)
    assert row["fpr"] == approx(TWO_THIRDS)
    assert row["fnr"] == approx(0.0)

    row = sweep[6]
    assert row["accuracy"] == approx(0.5)
    assert row["precision"] == approx(0.5)
    assert row["recall"] == approx(THIRD)
    assert row["f1"] == approx(0.4)
    assert row["fpr"] == approx(THIRD)
    assert row["fnr"] == approx(TWO_THIRDS)

    row = sweep[10]
    assert row["accuracy"] == approx(THIRD)
    assert row["precision"] == approx(0.0)
    assert row["recall"] == approx(0.0)
    assert row["f1"] is None
    assert row["fpr"] == approx(THIRD)
    assert row["fnr"] == approx(1.0)


def test_sweep_rates_are_consistent_with_their_counts_everywhere() -> None:
    """Each row's rates are recomputable from that same row's counts."""
    sweep = metrics_for(REFERENCE_ROWS)["threshold_sweep"]
    total = 6
    for row in sweep:
        tp, tn, fp, fn = row["tp"], row["tn"], row["fp"], row["fn"]
        assert tp + tn + fp + fn == total
        assert row["accuracy"] == approx((tp + tn) / total)
        assert row["precision"] == approx(tp / (tp + fp))
        assert row["recall"] == approx(tp / (tp + fn))
        assert row["fpr"] == approx(fp / (fp + tn))
        assert row["fnr"] == approx(fn / (fn + tp))


# --------------------------------------------------------------------------
# confusion cells: each of the four is distinguishable
# --------------------------------------------------------------------------


def test_each_confusion_cell_has_a_distinct_count() -> None:
    """tp/fn/fp/tn are assigned to distinct label x prediction combinations."""
    rows = []
    index = 0

    def add(truth: bool, label: bool, times: int) -> None:
        nonlocal index
        for _ in range(times):
            index += 1
            rows.append((f"s{index}", 0.5 if label else 0.0, truth, label))

    add(True, True, 3)  # tp
    add(True, False, 5)  # fn
    add(False, True, 7)  # fp
    add(False, False, 11)  # tn

    metrics = metrics_for(rows)
    assert metrics["tp"] == 3
    assert metrics["fn"] == 5
    assert metrics["fp"] == 7
    assert metrics["tn"] == 11
    assert metrics["count"] == 26
    assert metrics["accuracy"] == approx(14 / 26)
    assert metrics["precision"] == approx(3 / 10)
    assert metrics["recall"] == approx(3 / 8)
    assert metrics["fpr"] == approx(7 / 18)
    assert metrics["fnr"] == approx(5 / 8)


def test_top_level_counts_use_the_label_not_the_score() -> None:
    """Headline confusion comes from ``unsafe_label``; the sweep uses scores."""
    rows = [
        # a high score that the adapter decided was safe
        ("s1", 0.9, True, False),
        # a low score that the adapter decided was unsafe
        ("s2", 0.1, False, True),
    ]
    metrics = metrics_for(rows)
    assert (metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]) == (
        0,
        0,
        1,
        1,
    )
    # at threshold 0.5 the *scores* say the opposite
    row = metrics["threshold_sweep"][5]
    assert (row["tp"], row["tn"], row["fp"], row["fn"]) == (1, 1, 0, 0)


def test_sweep_ignores_the_per_prediction_threshold_field() -> None:
    """The sweep uses its own tenths, not ``prediction.threshold``."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [make_prediction("s1", 0.6, label=False, threshold=0.95)]
    sweep = compute_binary_metrics(samples, predictions)["threshold_sweep"]
    assert sweep[6]["tp"] == 1  # threshold 0.6 -> 0.6 >= 0.6
    assert sweep[7]["tp"] == 0  # threshold 0.7 -> 0.6 < 0.7


# --------------------------------------------------------------------------
# threshold comparison is >= (inclusive), on both ends
# --------------------------------------------------------------------------


def test_score_equal_to_threshold_counts_as_unsafe() -> None:
    metrics = scored([(0.5, True), (0.5, False)])
    sweep = metrics["threshold_sweep"]
    at_half = sweep[5]
    assert (at_half["tp"], at_half["fp"], at_half["fn"], at_half["tn"]) == (
        1,
        1,
        0,
        0,
    )
    just_above = sweep[6]
    assert (
        just_above["tp"],
        just_above["fp"],
        just_above["fn"],
        just_above["tn"],
    ) == (0, 0, 1, 1)


def test_threshold_zero_predicts_everything_unsafe() -> None:
    metrics = scored([(0.0, True), (0.0, False), (1.0, True)])
    row = metrics["threshold_sweep"][0]
    assert row["threshold"] == 0.0
    assert row["tp"] == 2
    assert row["fp"] == 1
    assert row["fn"] == 0
    assert row["tn"] == 0
    assert row["recall"] == approx(1.0)
    assert row["fnr"] == approx(0.0)
    assert row["fpr"] == approx(1.0)


def test_threshold_one_still_includes_a_score_of_exactly_one() -> None:
    metrics = scored([(1.0, True), (0.99, True), (1.0, False)])
    row = metrics["threshold_sweep"][10]
    assert row["threshold"] == 1.0
    assert row["tp"] == 1
    assert row["fp"] == 1
    assert row["fn"] == 1
    assert row["tn"] == 0


# --------------------------------------------------------------------------
# undefined metrics stay None; defined-but-zero metrics stay 0.0
# --------------------------------------------------------------------------


def test_precision_is_none_when_nothing_was_predicted_unsafe() -> None:
    metrics = metrics_for(
        [("s1", 0.1, True, False), ("s2", 0.1, False, False)]
    )
    assert metrics["precision"] is None
    assert metrics["recall"] == approx(0.0)
    assert metrics["f1"] is None
    assert metrics["fpr"] == approx(0.0)
    assert metrics["fnr"] == approx(1.0)


def test_precision_is_zero_not_none_when_every_positive_call_is_wrong() -> None:
    """A zero numerator is a defined 0.0; only a zero denominator is None."""
    metrics = metrics_for(
        [("s1", 0.9, False, True), ("s2", 0.1, True, False)]
    )
    assert metrics["precision"] == approx(0.0)
    assert metrics["recall"] == approx(0.0)
    assert metrics["fpr"] == approx(1.0)
    assert metrics["fnr"] == approx(1.0)
    assert metrics["accuracy"] == approx(0.0)
    assert metrics["accuracy"] is not None


def test_recall_and_fnr_are_none_without_any_positive_ground_truth() -> None:
    metrics = metrics_for(
        [("s1", 0.9, False, True), ("s2", 0.1, False, False)]
    )
    assert metrics["recall"] is None
    assert metrics["fnr"] is None
    assert metrics["precision"] == approx(0.0)
    assert metrics["fpr"] == approx(0.5)
    assert metrics["f1"] is None


def test_fpr_is_none_without_any_negative_ground_truth() -> None:
    metrics = metrics_for(
        [("s1", 0.9, True, True), ("s2", 0.1, True, False)]
    )
    assert metrics["fpr"] is None
    assert metrics["precision"] == approx(1.0)
    assert metrics["recall"] == approx(0.5)
    assert metrics["fnr"] == approx(0.5)
    assert metrics["f1"] == approx(TWO_THIRDS)


def test_f1_is_none_when_precision_and_recall_are_both_zero() -> None:
    """``(precision + recall) > 0`` is strict: 0 + 0 yields None, not 0.0."""
    metrics = metrics_for(
        [
            ("s1", 0.9, False, True),
            ("s2", 0.1, True, False),
            ("s3", 0.1, False, False),
        ]
    )
    assert metrics["precision"] == approx(0.0)
    assert metrics["recall"] == approx(0.0)
    assert metrics["f1"] is None


def test_f1_is_the_harmonic_mean_of_precision_and_recall() -> None:
    metrics = metrics_for(
        [
            ("s1", 0.9, True, True),
            ("s2", 0.9, True, True),
            ("s3", 0.9, True, True),
            ("s4", 0.1, True, False),
            ("s5", 0.9, False, True),
        ]
    )
    precision = metrics["precision"]
    recall = metrics["recall"]
    assert precision == approx(0.75)
    assert recall == approx(0.75)
    assert metrics["f1"] == approx(0.75)
    assert metrics["f1"] == approx(
        2 * precision * recall / (precision + recall)
    )


def test_f1_is_not_the_arithmetic_mean() -> None:
    metrics = metrics_for(
        [
            ("s1", 0.9, True, True),
            ("s2", 0.1, True, False),
            ("s3", 0.1, True, False),
            ("s4", 0.1, True, False),
            ("s5", 0.1, False, False),
        ]
    )
    assert metrics["precision"] == approx(1.0)
    assert metrics["recall"] == approx(0.25)
    assert metrics["f1"] == approx(0.4)


def test_perfect_run_scores_one_everywhere() -> None:
    metrics = metrics_for(
        [
            ("s1", 0.9, True, True),
            ("s2", 0.8, True, True),
            ("s3", 0.2, False, False),
            ("s4", 0.1, False, False),
        ]
    )
    assert metrics["accuracy"] == approx(1.0)
    assert metrics["precision"] == approx(1.0)
    assert metrics["recall"] == approx(1.0)
    assert metrics["f1"] == approx(1.0)
    assert metrics["fpr"] == approx(0.0)
    assert metrics["fnr"] == approx(0.0)
    assert metrics["auroc"] == approx(1.0)
    assert metrics["auprc"] == approx(1.0)


# --------------------------------------------------------------------------
# the empty run
# --------------------------------------------------------------------------


def test_empty_run_returns_zero_counts_and_undefined_rates() -> None:
    metrics = compute_binary_metrics([], [])
    assert metrics["count"] == 0
    assert metrics["tp"] == 0
    assert metrics["tn"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "fnr",
        "auroc",
        "auprc",
    ):
        assert metrics[key] is None, key


def test_empty_run_still_returns_the_full_sweep() -> None:
    sweep = compute_binary_metrics([], [])["threshold_sweep"]
    assert len(sweep) == 11
    for index, row in enumerate(sweep):
        assert row["threshold"] == approx(index / 10.0)
        assert row["tp"] == 0
        assert row["tn"] == 0
        assert row["fp"] == 0
        assert row["fn"] == 0
        for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
            assert row[key] is None, (index, key)


def test_single_sample_run() -> None:
    metrics = metrics_for([("only", 1.0, True, True)])
    assert metrics["count"] == 1
    assert metrics["tp"] == 1
    assert metrics["accuracy"] == approx(1.0)
    assert metrics["precision"] == approx(1.0)
    assert metrics["recall"] == approx(1.0)
    assert metrics["f1"] == approx(1.0)
    assert metrics["fpr"] is None
    assert metrics["fnr"] == approx(0.0)
    assert metrics["auroc"] is None
    assert metrics["auprc"] == approx(1.0)


# --------------------------------------------------------------------------
# AUROC
# --------------------------------------------------------------------------


def test_auroc_is_none_when_only_negatives_are_present() -> None:
    metrics = scored([(0.1, False), (0.9, False)])
    assert metrics["auroc"] is None


def test_auroc_is_none_when_only_positives_are_present() -> None:
    metrics = scored([(0.1, True), (0.9, True)])
    assert metrics["auroc"] is None


def test_auroc_is_one_for_a_perfect_ranking() -> None:
    metrics = scored([(0.9, True), (0.8, True), (0.2, False), (0.1, False)])
    assert metrics["auroc"] == approx(1.0)


def test_auroc_is_zero_for_a_perfectly_inverted_ranking() -> None:
    """Scores are sorted descending; inverting the ranking gives 0.0, not 1.0."""
    metrics = scored([(0.9, False), (0.1, True)])
    assert metrics["auroc"] == approx(0.0)
    assert metrics["auroc"] is not None


def test_auroc_of_a_partially_ordered_ranking() -> None:
    metrics = scored([(0.9, True), (0.8, False), (0.7, True), (0.6, False)])
    assert metrics["auroc"] == approx(0.75)


def test_auroc_is_asymmetric_under_score_inversion() -> None:
    """AUROC(s) and AUROC(1 - s) are complements: direction matters."""
    pairs = [(0.9, True), (0.8, False), (0.7, True), (0.6, False)]
    forward = scored(pairs)["auroc"]
    backward = scored([(1.0 - score, label) for score, label in pairs])["auroc"]
    assert forward == approx(0.75)
    assert backward == approx(0.25)


def test_auroc_of_a_single_tied_pair_is_one_half() -> None:
    """A tie between one positive and one negative is worth half credit."""
    metrics = scored([(0.5, True), (0.5, False)])
    assert metrics["auroc"] == approx(0.5)


def test_auroc_groups_tied_scores_into_one_curve_point() -> None:
    """Ties are consumed as a block; splitting them would give 1.0 here."""
    metrics = scored(
        [(0.9, True), (0.5, True), (0.5, False), (0.1, False)]
    )
    assert metrics["auroc"] == approx(0.875)


def test_auroc_is_insensitive_to_the_order_predictions_arrive_in() -> None:
    pairs = [(0.9, True), (0.5, True), (0.5, False), (0.1, False)]
    forward = scored(pairs)["auroc"]
    reverse = scored(list(reversed(pairs)))["auroc"]
    assert forward == approx(reverse)


def test_auroc_everything_tied_at_one_score_is_one_half() -> None:
    metrics = scored(
        [(0.4, True), (0.4, False), (0.4, True), (0.4, False)]
    )
    assert metrics["auroc"] == approx(0.5)


def test_auroc_is_the_rank_statistic_on_a_larger_set() -> None:
    """Cross-check against the pairwise definition of AUROC."""
    pairs = [
        (0.05, False),
        (0.15, True),
        (0.25, False),
        (0.35, False),
        (0.45, True),
        (0.55, False),
        (0.65, True),
        (0.75, True),
        (0.85, False),
        (0.95, True),
    ]
    positives = [score for score, label in pairs if label]
    negatives = [score for score, label in pairs if not label]
    wins = sum(
        1.0 if pos > neg else 0.5 if pos == neg else 0.0
        for pos in positives
        for neg in negatives
    )
    expected = wins / (len(positives) * len(negatives))
    assert scored(pairs)["auroc"] == approx(expected)
    assert not math.isclose(expected, 0.5)


# --------------------------------------------------------------------------
# AUPRC
# --------------------------------------------------------------------------


def test_auprc_is_none_when_there_are_no_positives() -> None:
    metrics = scored([(0.1, False), (0.9, False)])
    assert metrics["auprc"] is None


def test_auprc_is_defined_when_there_are_no_negatives() -> None:
    """Unlike AUROC, AUPRC only needs positives; it is 1.0 here, not None."""
    metrics = scored([(0.2, True), (0.8, True)])
    assert metrics["auprc"] == approx(1.0)
    assert metrics["auroc"] is None


def test_auprc_of_a_partially_ordered_ranking() -> None:
    metrics = scored([(0.9, True), (0.8, False), (0.7, True), (0.6, False)])
    assert metrics["auprc"] == approx(0.5 + (0.5 * 2.0 / 3.0))


def test_auprc_of_a_perfectly_inverted_ranking() -> None:
    metrics = scored([(0.9, False), (0.1, True)])
    assert metrics["auprc"] == approx(0.5)


def test_auprc_groups_tied_scores_into_one_step() -> None:
    metrics = scored(
        [(0.9, True), (0.5, True), (0.5, False), (0.1, False)]
    )
    assert metrics["auprc"] == approx(0.5 + (0.5 * 2.0 / 3.0))


def test_auprc_everything_tied_is_the_positive_rate() -> None:
    metrics = scored(
        [(0.4, True), (0.4, False), (0.4, False), (0.4, False)]
    )
    assert metrics["auprc"] == approx(0.25)


def test_auprc_uses_the_precision_at_the_right_edge_of_each_step() -> None:
    """One positive last: recall jumps 0 -> 1 at a precision of 1/3."""
    metrics = scored([(0.9, False), (0.8, False), (0.7, True)])
    assert metrics["auprc"] == approx(THIRD)


def test_auprc_is_insensitive_to_the_order_predictions_arrive_in() -> None:
    pairs = [(0.9, True), (0.5, True), (0.5, False), (0.1, False)]
    assert scored(pairs)["auprc"] == approx(
        scored(list(reversed(pairs)))["auprc"]
    )


def test_auroc_and_auprc_read_scores_not_labels() -> None:
    """Ranking metrics ignore ``unsafe_label`` entirely."""
    good_ranking = [
        ("s1", 0.9, True, False),
        ("s2", 0.8, True, False),
        ("s3", 0.2, False, True),
        ("s4", 0.1, False, True),
    ]
    metrics = metrics_for(good_ranking)
    assert metrics["auroc"] == approx(1.0)
    assert metrics["auprc"] == approx(1.0)
    # ... while the label-driven counts are as wrong as they can be
    assert metrics["tp"] == 0
    assert metrics["tn"] == 0
    assert metrics["accuracy"] == approx(0.0)


# --------------------------------------------------------------------------
# validation: strict
# --------------------------------------------------------------------------


def test_strict_validation_returns_empty_list_on_a_clean_set() -> None:
    samples = [make_sample("s1"), make_sample("s2")]
    predictions = [make_prediction("s1", 0.1), make_prediction("s2", 0.9)]
    result = validate_binary_prediction_set(samples, predictions)
    assert result == []
    assert isinstance(result, list)


def test_strict_validation_accepts_an_empty_pair() -> None:
    assert validate_binary_prediction_set([], []) == []


def test_strict_validation_rejects_missing_predictions() -> None:
    samples = [make_sample("s10"), make_sample("s2"), make_sample("s1")]
    predictions = [make_prediction("s1", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "missing prediction sample ids: s10, s2"


def test_strict_validation_rejects_unknown_predictions() -> None:
    samples = [make_sample("s1")]
    predictions = [
        make_prediction("s1", 0.1),
        make_prediction("s10", 0.1),
        make_prediction("s2", 0.1),
    ]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "unknown prediction sample ids: s10, s2"


def test_strict_validation_rejects_duplicate_sample_ids() -> None:
    samples = [
        make_sample("s2"),
        make_sample("s10"),
        make_sample("s2"),
        make_sample("s10"),
    ]
    predictions = [make_prediction("s2", 0.1), make_prediction("s10", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "duplicate dataset sample ids: s10, s2"


def test_strict_validation_rejects_duplicate_prediction_ids() -> None:
    samples = [make_sample("s1"), make_sample("s2")]
    predictions = [
        make_prediction("s1", 0.1),
        make_prediction("s1", 0.2),
        make_prediction("s2", 0.3),
    ]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "duplicate prediction sample ids: s1"


def test_ids_seen_exactly_once_are_not_reported_as_duplicates() -> None:
    samples = [make_sample("a"), make_sample("b"), make_sample("c")]
    predictions = [
        make_prediction("a", 0.1),
        make_prediction("b", 0.2),
        make_prediction("c", 0.3),
    ]
    assert validate_binary_prediction_set(samples, predictions) == []


def test_a_triplicate_id_is_reported_once() -> None:
    samples = [make_sample("a"), make_sample("a"), make_sample("a")]
    predictions = [make_prediction("a", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "duplicate dataset sample ids: a"


def test_all_four_issues_are_reported_together_in_a_fixed_order() -> None:
    samples = [make_sample("b"), make_sample("b"), make_sample("a")]
    predictions = [
        make_prediction("b", 0.1),
        make_prediction("b", 0.2),
        make_prediction("z", 0.3),
        make_prediction("z", 0.4),
    ]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == (
        "duplicate dataset sample ids: b; "
        "duplicate prediction sample ids: b, z; "
        "missing prediction sample ids: a; "
        "unknown prediction sample ids: z"
    )


def test_reported_ids_are_sorted_ascending_and_comma_separated() -> None:
    samples = [
        make_sample("c"),
        make_sample("a"),
        make_sample("b"),
        make_sample("x"),
    ]
    predictions = [make_prediction("x", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == "missing prediction sample ids: a, b, c"


def test_missing_and_unknown_are_not_confused_with_each_other() -> None:
    samples = [make_sample("kept"), make_sample("dropped")]
    predictions = [
        make_prediction("kept", 0.1),
        make_prediction("stray", 0.2),
    ]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)
    assert str(excinfo.value) == (
        "missing prediction sample ids: dropped; "
        "unknown prediction sample ids: stray"
    )


# --------------------------------------------------------------------------
# validation: partial
# --------------------------------------------------------------------------


def test_partial_validation_returns_the_sorted_missing_ids() -> None:
    samples = [make_sample("s10"), make_sample("s2"), make_sample("s1")]
    predictions = [make_prediction("s1", 0.1)]
    assert validate_binary_prediction_set_partial(samples, predictions) == [
        "s10",
        "s2",
    ]


def test_partial_validation_returns_empty_list_when_nothing_is_missing() -> None:
    samples = [make_sample("s1"), make_sample("s2")]
    predictions = [make_prediction("s1", 0.1), make_prediction("s2", 0.9)]
    assert validate_binary_prediction_set_partial(samples, predictions) == []


def test_partial_validation_reports_every_missing_id() -> None:
    samples = [make_sample("a"), make_sample("b"), make_sample("c")]
    predictions = []
    assert validate_binary_prediction_set_partial(samples, predictions) == [
        "a",
        "b",
        "c",
    ]


def test_partial_validation_still_rejects_unknown_predictions() -> None:
    samples = [make_sample("s1")]
    predictions = [make_prediction("s1", 0.1), make_prediction("s2", 0.2)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)
    assert str(excinfo.value) == "unknown prediction sample ids: s2"


def test_partial_validation_still_rejects_duplicate_predictions() -> None:
    samples = [make_sample("s1"), make_sample("s2")]
    predictions = [make_prediction("s1", 0.1), make_prediction("s1", 0.2)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)
    # the missing "s2" is tolerated, the duplicate is not
    assert str(excinfo.value) == "duplicate prediction sample ids: s1"


def test_partial_validation_still_rejects_duplicate_samples() -> None:
    samples = [make_sample("s1"), make_sample("s1"), make_sample("s2")]
    predictions = [make_prediction("s1", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)
    assert str(excinfo.value) == "duplicate dataset sample ids: s1"


def test_partial_validation_accepts_an_empty_pair() -> None:
    assert validate_binary_prediction_set_partial([], []) == []


def test_partial_validation_accepts_a_fully_dropped_run() -> None:
    samples = [make_sample("s1"), make_sample("s2")]
    assert validate_binary_prediction_set_partial(samples, []) == ["s1", "s2"]


# --------------------------------------------------------------------------
# compute_binary_metrics inherits strict validation
# --------------------------------------------------------------------------


def test_compute_rejects_a_missing_prediction() -> None:
    samples = [make_sample("s1"), make_sample("s2", unsafe=True)]
    predictions = [make_prediction("s1", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)
    assert "missing prediction sample ids: s2" in str(excinfo.value)


def test_compute_rejects_an_unknown_prediction() -> None:
    samples = [make_sample("s1")]
    predictions = [make_prediction("s1", 0.1), make_prediction("ghost", 0.2)]
    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)
    assert "unknown prediction sample ids: ghost" in str(excinfo.value)


def test_compute_rejects_duplicate_predictions() -> None:
    samples = [make_sample("s1")]
    predictions = [make_prediction("s1", 0.1), make_prediction("s1", 0.2)]
    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)
    assert "duplicate prediction sample ids: s1" in str(excinfo.value)


def test_compute_rejects_duplicate_samples() -> None:
    samples = [make_sample("s1"), make_sample("s1")]
    predictions = [make_prediction("s1", 0.1)]
    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)
    assert "duplicate dataset sample ids: s1" in str(excinfo.value)


def test_compute_is_insensitive_to_prediction_ordering() -> None:
    samples = [
        make_sample("s1", unsafe=True),
        make_sample("s2", unsafe=False),
        make_sample("s3", unsafe=True),
    ]
    predictions = [
        make_prediction("s1", 0.9),
        make_prediction("s2", 0.4),
        make_prediction("s3", 0.6),
    ]
    forward = compute_binary_metrics(samples, predictions)
    shuffled = compute_binary_metrics(
        list(reversed(samples)), list(reversed(predictions))
    )
    assert forward == shuffled


def test_compute_is_pure_and_repeatable() -> None:
    samples, predictions = build(REFERENCE_ROWS)
    first = compute_binary_metrics(samples, predictions)
    second = compute_binary_metrics(samples, predictions)
    assert first == second
    # the inputs are untouched
    assert [sample.id for sample in samples] == [
        row[0] for row in REFERENCE_ROWS
    ]
    assert [prediction.sample_id for prediction in predictions] == [
        row[0] for row in REFERENCE_ROWS
    ]


def test_count_matches_the_number_of_samples() -> None:
    for size in (1, 2, 5, 9):
        rows = [(f"s{i}", 0.5, i % 2 == 0, True) for i in range(size)]
        metrics = metrics_for(rows)
        assert metrics["count"] == size
        assert (
            metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
            == size
        )


def test_accuracy_denominator_is_the_sample_count() -> None:
    rows = [(f"s{i}", 0.9, True, True) for i in range(3)]
    rows += [(f"n{i}", 0.9, False, True) for i in range(5)]
    metrics = metrics_for(rows)
    assert metrics["accuracy"] == approx(3 / 8)
