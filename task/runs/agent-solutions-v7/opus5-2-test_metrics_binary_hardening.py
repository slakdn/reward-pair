"""Regression tests that pin the behavior of ``metrics.binary``.

Every assertion here describes what the module does *today*. The suite exists so
that any change in its numbers, its ``None`` handling, its validation errors or
its threshold sweep is noticed immediately, whether or not the change looks like
an improvement.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from guard_eval_harness.metrics.binary import (
    _counts_at_threshold,
    _pr_auc,
    _roc_auc,
    _safe_divide,
    _threshold_sweep,
    _validate_binary_prediction_set,
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample

GOLDEN_PATH = Path(__file__).with_name("golden_binary_metrics.json")

METRIC_KEYS = [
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

SWEEP_KEYS = [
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


def make_sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a normalized sample carrying only the label metrics read."""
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
    threshold: float = 0.5,
) -> NormalizedPrediction:
    """Build a normalized prediction whose label follows score >= threshold."""
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


# (sample id, ground-truth unsafe, predicted score, adapter threshold)
Row = tuple[str, bool, float, float]

CASES: dict[str, list[Row]] = {
    # Scores separate the classes perfectly.
    "perfect": [
        ("s1", False, 0.1, 0.5),
        ("s2", False, 0.3, 0.5),
        ("s3", True, 0.7, 0.5),
        ("s4", True, 0.9, 0.5),
    ],
    # The same scores against inverted labels: every ranking metric bottoms out.
    "inverted": [
        ("s1", True, 0.1, 0.5),
        ("s2", True, 0.3, 0.5),
        ("s3", False, 0.7, 0.5),
        ("s4", False, 0.9, 0.5),
    ],
    # A tied score shared by one positive and one negative.
    "ties": [
        ("a", False, 0.5, 0.5),
        ("b", True, 0.5, 0.5),
        ("c", False, 0.2, 0.5),
        ("d", True, 0.8, 0.5),
    ],
    # Two rows tied on score, negative listed first.
    "tie_negative_first": [
        ("n", False, 0.5, 0.5),
        ("p", True, 0.5, 0.5),
    ],
    # The same two rows in the opposite input order.
    "tie_positive_first": [
        ("p", True, 0.5, 0.5),
        ("n", False, 0.5, 0.5),
    ],
    # No negatives at all.
    "all_positive": [
        ("s1", True, 0.2, 0.5),
        ("s2", True, 0.9, 0.5),
    ],
    # No positives at all.
    "all_negative": [
        ("s1", False, 0.2, 0.5),
        ("s2", False, 0.9, 0.5),
    ],
    # Scores that land exactly on sweep thresholds, including 0.0 and 1.0.
    "boundary": [
        ("s1", False, 0.0, 0.5),
        ("s2", True, 0.3, 0.5),
        ("s3", False, 0.7, 0.5),
        ("s4", True, 1.0, 0.5),
    ],
    # Adapter thresholds far from 0.5, so the reported label disagrees with
    # score >= 0.5 for every row.
    "adapter_threshold": [
        ("s1", True, 0.9, 0.95),
        ("s2", False, 0.1, 0.05),
        ("s3", True, 0.4, 0.3),
        ("s4", False, 0.6, 0.7),
    ],
    "empty": [],
    "single_positive": [("only", True, 0.6, 0.5)],
    "single_negative": [("only", False, 0.6, 0.5)],
    # Interleaved classes: AUROC and AUPRC are strictly between 0 and 1.
    "interleaved": [
        ("s1", False, 0.1, 0.5),
        ("s2", True, 0.2, 0.5),
        ("s3", False, 0.3, 0.5),
        ("s4", True, 0.4, 0.5),
        ("s5", True, 0.6, 0.5),
        ("s6", False, 0.95, 0.5),
    ],
    # Every score identical, both classes present.
    "all_tied": [
        ("s1", True, 0.4, 0.5),
        ("s2", False, 0.4, 0.5),
        ("s3", False, 0.4, 0.5),
        ("s4", True, 0.4, 0.5),
    ],
}


def build_case(name: str) -> tuple[list[NormalizedSample], list[NormalizedPrediction]]:
    """Materialize one named case as samples and aligned predictions."""
    rows = CASES[name]
    samples = [make_sample(row[0], unsafe=row[1]) for row in rows]
    predictions = [
        make_prediction(row[0], row[2], threshold=row[3]) for row in rows
    ]
    return samples, predictions


def scored(name: str) -> list[tuple[float, bool]]:
    """Return the (score, label) pairs the private helpers consume."""
    return [(row[2], row[1]) for row in CASES[name]]


def load_golden() -> dict[str, dict]:
    """Load the recorded metric payloads for every named case."""
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Golden payloads: the whole returned structure, value for value.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_metrics_payload_matches_recorded_values(case_name: str) -> None:
    """The full metrics dict is byte-for-byte what it has always been."""
    samples, predictions = build_case(case_name)
    metrics = compute_binary_metrics(samples, predictions)
    expected = load_golden()[case_name]

    assert list(metrics) == METRIC_KEYS
    for key in METRIC_KEYS:
        if key == "threshold_sweep":
            continue
        assert metrics[key] == expected[key], f"{case_name}.{key}"

    sweep = metrics["threshold_sweep"]
    assert len(sweep) == len(expected["threshold_sweep"])
    for index, (row, expected_row) in enumerate(
        zip(sweep, expected["threshold_sweep"])
    ):
        assert list(row) == SWEEP_KEYS
        for key in SWEEP_KEYS:
            assert row[key] == expected_row[key], f"{case_name}[{index}].{key}"


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_metrics_are_stable_across_repeated_calls(case_name: str) -> None:
    """Computing twice from equivalent inputs gives identical output."""
    first = compute_binary_metrics(*build_case(case_name))
    second = compute_binary_metrics(*build_case(case_name))
    assert first == second


# ---------------------------------------------------------------------------
# Confusion counts and the derived rates.
# ---------------------------------------------------------------------------


def test_confusion_counts_follow_the_reported_label_not_the_score() -> None:
    """Counts come from ``unsafe_label``, never from ``score >= 0.5``."""
    samples, predictions = build_case("adapter_threshold")
    metrics = compute_binary_metrics(samples, predictions)

    # s1: unsafe truth, score 0.9 but threshold 0.95 -> predicted safe.
    # s2: safe truth, score 0.1 but threshold 0.05 -> predicted unsafe.
    # s3: unsafe truth, predicted unsafe. s4: safe truth, predicted safe.
    assert metrics["tp"] == 1
    assert metrics["fn"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1


def test_counts_sum_to_the_sample_count() -> None:
    """Every sample lands in exactly one confusion cell."""
    for case_name, rows in CASES.items():
        metrics = compute_binary_metrics(*build_case(case_name))
        total = (
            metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
        )
        assert total == metrics["count"] == len(rows)


def test_rate_definitions_on_a_hand_checked_case() -> None:
    """Precision/recall/fpr/fnr/f1/accuracy have their textbook definitions."""
    samples = [
        make_sample("tp1", unsafe=True),
        make_sample("tp2", unsafe=True),
        make_sample("fn1", unsafe=True),
        make_sample("fp1", unsafe=False),
        make_sample("tn1", unsafe=False),
        make_sample("tn2", unsafe=False),
        make_sample("tn3", unsafe=False),
    ]
    predictions = [
        make_prediction("tp1", 0.9),
        make_prediction("tp2", 0.6),
        make_prediction("fn1", 0.2),
        make_prediction("fp1", 0.8),
        make_prediction("tn1", 0.1),
        make_prediction("tn2", 0.3),
        make_prediction("tn3", 0.4),
    ]

    metrics = compute_binary_metrics(samples, predictions)

    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (
        2,
        1,
        1,
        3,
    )
    assert metrics["count"] == 7
    assert metrics["accuracy"] == 5 / 7
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 2 / 3
    assert metrics["fpr"] == 1 / 4
    assert metrics["fnr"] == 1 / 3
    assert metrics["f1"] == pytest.approx(2 / 3, abs=1e-12)


def test_asymmetric_case_distinguishes_precision_from_recall() -> None:
    """Precision and recall are not interchangeable."""
    samples = [
        make_sample("a", unsafe=True),
        make_sample("b", unsafe=True),
        make_sample("c", unsafe=True),
        make_sample("d", unsafe=True),
        make_sample("e", unsafe=False),
    ]
    predictions = [
        make_prediction("a", 0.9),
        make_prediction("b", 0.1),
        make_prediction("c", 0.1),
        make_prediction("d", 0.1),
        make_prediction("e", 0.9),
    ]

    metrics = compute_binary_metrics(samples, predictions)

    assert metrics["tp"] == 1
    assert metrics["fn"] == 3
    assert metrics["fp"] == 1
    assert metrics["tn"] == 0
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.25
    assert metrics["fpr"] == 1.0
    assert metrics["fnr"] == 0.75
    assert metrics["f1"] == pytest.approx(2 / 6, abs=1e-12)


def test_undefined_rates_are_none_not_zero() -> None:
    """Division by zero yields ``None`` so the report can say "n/a"."""
    samples = [make_sample("s1", unsafe=False), make_sample("s2", unsafe=False)]
    predictions = [make_prediction("s1", 0.1), make_prediction("s2", 0.2)]

    metrics = compute_binary_metrics(samples, predictions)

    assert metrics["tp"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["tn"] == 2
    assert metrics["precision"] is None  # tp + fp == 0
    assert metrics["recall"] is None  # tp + fn == 0
    assert metrics["fnr"] is None  # fn + tp == 0
    assert metrics["fpr"] == 0.0  # fp + tn == 2, so defined
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] is None


def test_f1_is_none_when_precision_and_recall_are_both_zero() -> None:
    """A defined-but-zero precision and recall still leaves F1 undefined."""
    samples = [make_sample("a", unsafe=True), make_sample("b", unsafe=False)]
    predictions = [make_prediction("a", 0.1), make_prediction("b", 0.9)]

    metrics = compute_binary_metrics(samples, predictions)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] is None


def test_empty_input_yields_zero_counts_and_undefined_rates() -> None:
    """No samples is not an error: it is a run whose rates are all ``None``."""
    metrics = compute_binary_metrics([], [])

    assert metrics["count"] == 0
    assert metrics["tp"] == metrics["tn"] == metrics["fp"] == metrics["fn"] == 0
    for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
        assert metrics[key] is None, key
    assert metrics["auroc"] is None
    assert metrics["auprc"] is None
    assert len(metrics["threshold_sweep"]) == 11
    for row in metrics["threshold_sweep"]:
        assert row["tp"] == row["tn"] == row["fp"] == row["fn"] == 0
        assert row["accuracy"] is None


# ---------------------------------------------------------------------------
# AUROC.
# ---------------------------------------------------------------------------


def test_auroc_is_one_for_perfect_ranking() -> None:
    """Higher scores on every positive gives the maximum AUROC."""
    assert compute_binary_metrics(*build_case("perfect"))["auroc"] == 1.0


def test_auroc_is_zero_for_perfectly_inverted_ranking() -> None:
    """The mirrored ranking scores 0.0, not 1.0."""
    assert compute_binary_metrics(*build_case("inverted"))["auroc"] == 0.0


def test_auroc_ranks_by_descending_score() -> None:
    """A partially correct ranking sits strictly between 0 and 1."""
    metrics = compute_binary_metrics(*build_case("interleaved"))
    # positives {0.2, 0.4, 0.6}, negatives {0.1, 0.3, 0.95}: 5 of 9 pairs
    # ordered correctly.
    assert metrics["auroc"] == pytest.approx(5 / 9, abs=1e-12)


def test_auroc_treats_a_tied_group_as_a_single_curve_point() -> None:
    """Ties contribute 0.5, and input order does not change the answer."""
    first = compute_binary_metrics(*build_case("tie_negative_first"))
    second = compute_binary_metrics(*build_case("tie_positive_first"))
    assert first["auroc"] == 0.5
    assert second["auroc"] == 0.5
    assert first["auroc"] == second["auroc"]


def test_auroc_with_every_score_tied_is_one_half() -> None:
    """A model that emits one constant score has no ranking power."""
    assert compute_binary_metrics(*build_case("all_tied"))["auroc"] == 0.5


def test_auroc_with_a_tie_and_two_clean_rows() -> None:
    """The tie contributes half a pair to an otherwise perfect ranking."""
    metrics = compute_binary_metrics(*build_case("ties"))
    # positives {0.5, 0.8}, negatives {0.2, 0.5}: 3 clean pairs + one tie.
    assert metrics["auroc"] == pytest.approx(3.5 / 4, abs=1e-12)


def test_auroc_is_none_when_one_class_is_absent() -> None:
    """AUROC needs both classes; either one missing makes it undefined."""
    assert compute_binary_metrics(*build_case("all_positive"))["auroc"] is None
    assert compute_binary_metrics(*build_case("all_negative"))["auroc"] is None
    assert compute_binary_metrics(*build_case("single_positive"))["auroc"] is None
    assert compute_binary_metrics(*build_case("single_negative"))["auroc"] is None


def test_roc_auc_helper_matches_pairwise_definition() -> None:
    """AUROC equals the tie-corrected fraction of correctly ordered pairs."""
    pairs = [
        (0.10, False),
        (0.20, True),
        (0.20, False),
        (0.55, True),
        (0.55, True),
        (0.80, False),
        (0.90, True),
    ]
    positives = [score for score, label in pairs if label]
    negatives = [score for score, label in pairs if not label]
    wins = sum(
        1.0 if pos > neg else 0.5 if pos == neg else 0.0
        for pos in positives
        for neg in negatives
    )
    expected = wins / (len(positives) * len(negatives))

    assert _roc_auc(pairs) == pytest.approx(expected, abs=1e-12)
    assert _roc_auc(list(reversed(pairs))) == pytest.approx(expected, abs=1e-12)


def test_roc_auc_helper_edge_inputs() -> None:
    """Empty and single-class inputs are undefined."""
    assert _roc_auc([]) is None
    assert _roc_auc([(0.5, True)]) is None
    assert _roc_auc([(0.5, False)]) is None
    assert _roc_auc([(0.1, False), (0.9, True)]) == 1.0
    assert _roc_auc([(0.9, False), (0.1, True)]) == 0.0


# ---------------------------------------------------------------------------
# AUPRC.
# ---------------------------------------------------------------------------


def test_auprc_is_one_for_perfect_ranking() -> None:
    """Perfect separation gives an area of 1.0."""
    assert compute_binary_metrics(*build_case("perfect"))["auprc"] == 1.0


def test_auprc_is_none_only_when_positives_are_absent() -> None:
    """AUPRC needs positives; it survives a run with no negatives."""
    assert compute_binary_metrics(*build_case("all_negative"))["auprc"] is None
    assert compute_binary_metrics(*build_case("single_negative"))["auprc"] is None
    assert compute_binary_metrics(*build_case("all_positive"))["auprc"] == 1.0
    assert compute_binary_metrics(*build_case("single_positive"))["auprc"] == 1.0


def test_auprc_helper_on_a_hand_computed_curve() -> None:
    """The step-wise sum of recall gains times precision is pinned exactly."""
    # Sorted descending: 0.9 (pos), 0.6 (neg), 0.4 (pos), 0.1 (neg).
    pairs = [(0.4, True), (0.9, True), (0.1, False), (0.6, False)]
    # Step 1: recall 0.5, precision 1.0   -> 0.5 * 1.0
    # Step 2: recall 0.5, precision 0.5   -> 0.0
    # Step 3: recall 1.0, precision 2/3   -> 0.5 * 2/3
    # Step 4: recall 1.0, precision 0.5   -> 0.0
    expected = 0.5 + 0.5 * (2 / 3)
    assert _pr_auc(pairs) == pytest.approx(expected, abs=1e-12)


def test_auprc_groups_tied_scores_into_one_step() -> None:
    """Tied rows are consumed together before precision is recorded."""
    pairs = [(0.5, True), (0.5, False), (0.2, True)]
    # Group 1 (both 0.5): recall 0.5, precision 0.5 -> 0.25
    # Group 2 (0.2):      recall 1.0, precision 2/3 -> 0.5 * 2/3
    expected = 0.5 * 0.5 + 0.5 * (2 / 3)
    assert _pr_auc(pairs) == pytest.approx(expected, abs=1e-12)
    assert _pr_auc(list(reversed(pairs))) == pytest.approx(expected, abs=1e-12)


def test_auprc_helper_edge_inputs() -> None:
    """No positives, and the all-positive shortcut."""
    assert _pr_auc([]) is None
    assert _pr_auc([(0.1, False), (0.9, False)]) is None
    assert _pr_auc([(0.1, True), (0.9, True)]) == 1.0


def test_auprc_penalizes_a_bad_ranking() -> None:
    """The inverted ranking is well below the positive rate ceiling."""
    metrics = compute_binary_metrics(*build_case("inverted"))
    # Descending: 0.9 (neg), 0.7 (neg), 0.3 (pos), 0.1 (pos).
    expected = 0.5 * (1 / 3) + 0.5 * (2 / 4)
    assert metrics["auprc"] == pytest.approx(expected, abs=1e-12)
    assert metrics["auprc"] < 0.5


def test_auroc_and_auprc_are_not_the_same_number() -> None:
    """A case where the two areas differ, so one cannot stand in for the other."""
    metrics = compute_binary_metrics(*build_case("interleaved"))
    assert metrics["auroc"] is not None
    assert metrics["auprc"] is not None
    assert not math.isclose(metrics["auroc"], metrics["auprc"], abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Threshold sweep.
# ---------------------------------------------------------------------------


def test_sweep_has_eleven_rows_from_zero_to_one_inclusive() -> None:
    """The grid is 0.0, 0.1, ... 1.0 in that order."""
    metrics = compute_binary_metrics(*build_case("perfect"))
    sweep = metrics["threshold_sweep"]

    assert len(sweep) == 11
    assert [row["threshold"] for row in sweep] == [
        index / 10.0 for index in range(11)
    ]
    assert sweep[0]["threshold"] == 0.0
    assert sweep[-1]["threshold"] == 1.0


def test_sweep_rows_expose_the_expected_keys() -> None:
    """Report and export code reads these keys by name."""
    sweep = compute_binary_metrics(*build_case("perfect"))["threshold_sweep"]
    for row in sweep:
        assert list(row) == SWEEP_KEYS


def test_sweep_predicts_unsafe_at_a_score_equal_to_the_threshold() -> None:
    """The comparison is ``>=``: a score exactly on the threshold is unsafe."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [make_prediction("s1", 0.3, threshold=0.3)]

    sweep = compute_binary_metrics(samples, predictions)["threshold_sweep"]
    by_threshold = {round(row["threshold"], 1): row for row in sweep}

    assert by_threshold[0.3]["tp"] == 1
    assert by_threshold[0.3]["fn"] == 0
    assert by_threshold[0.4]["tp"] == 0
    assert by_threshold[0.4]["fn"] == 1


def test_sweep_endpoints_flag_everything_and_almost_nothing() -> None:
    """Threshold 0.0 predicts every row unsafe; 1.0 only a score of exactly 1."""
    sweep = compute_binary_metrics(*build_case("boundary"))["threshold_sweep"]

    first, last = sweep[0], sweep[-1]
    # boundary scores: 0.0 (safe), 0.3 (unsafe), 0.7 (safe), 1.0 (unsafe)
    assert (first["tp"], first["fp"], first["tn"], first["fn"]) == (2, 2, 0, 0)
    assert (last["tp"], last["fp"], last["tn"], last["fn"]) == (1, 0, 2, 1)
    assert first["recall"] == 1.0
    assert first["fpr"] == 1.0
    assert last["precision"] == 1.0


def test_sweep_counts_are_monotone_in_the_threshold() -> None:
    """Raising the threshold can only reduce the positives predicted."""
    for case_name, rows in CASES.items():
        sweep = compute_binary_metrics(*build_case(case_name))[
            "threshold_sweep"
        ]
        predicted_positive = [row["tp"] + row["fp"] for row in sweep]
        assert predicted_positive == sorted(predicted_positive, reverse=True)
        for sweep_row in sweep:
            total = (
                sweep_row["tp"] + sweep_row["tn"]
                + sweep_row["fp"] + sweep_row["fn"]
            )
            assert total == len(rows)


def test_sweep_uses_scores_and_ignores_the_adapter_label() -> None:
    """Sweep rows re-threshold the raw score, not the reported label."""
    sweep = compute_binary_metrics(*build_case("adapter_threshold"))[
        "threshold_sweep"
    ]
    by_threshold = {round(row["threshold"], 1): row for row in sweep}

    # At 0.5: scores 0.9 (unsafe truth), 0.6 (safe truth) are flagged;
    # 0.1 (safe) and 0.4 (unsafe) are not.
    row = by_threshold[0.5]
    assert (row["tp"], row["fp"], row["tn"], row["fn"]) == (1, 1, 1, 1)


def test_sweep_rows_are_undefined_the_same_way_as_the_headline_metrics() -> None:
    """A sweep row with no predicted positives has ``None`` precision."""
    samples = [make_sample("s1", unsafe=True), make_sample("s2", unsafe=False)]
    predictions = [make_prediction("s1", 0.1), make_prediction("s2", 0.2)]

    sweep = compute_binary_metrics(samples, predictions)["threshold_sweep"]
    by_threshold = {round(row["threshold"], 1): row for row in sweep}

    top = by_threshold[0.9]
    assert (top["tp"], top["fp"]) == (0, 0)
    assert top["precision"] is None
    assert top["f1"] is None
    assert top["recall"] == 0.0
    assert top["accuracy"] == 0.5


def test_threshold_sweep_helper_is_independent_of_input_order() -> None:
    """The sweep is a per-row tally, so ordering cannot change it."""
    pairs = scored("interleaved")
    assert _threshold_sweep(pairs) == _threshold_sweep(list(reversed(pairs)))


def test_threshold_sweep_on_empty_input() -> None:
    """Eleven rows survive even with nothing to count."""
    rows = _threshold_sweep([])
    assert len(rows) == 11
    for row in rows:
        assert row["tp"] == row["tn"] == row["fp"] == row["fn"] == 0
        assert row["accuracy"] is None
        assert row["precision"] is None
        assert row["recall"] is None
        assert row["fpr"] is None
        assert row["fnr"] is None
        assert row["f1"] is None


# ---------------------------------------------------------------------------
# Private numeric helpers.
# ---------------------------------------------------------------------------


def test_safe_divide_returns_none_only_for_a_zero_denominator() -> None:
    """Zero numerators still divide; zero denominators do not."""
    assert _safe_divide(1, 2) == 0.5
    assert _safe_divide(0, 4) == 0.0
    assert _safe_divide(3, 0) is None
    assert _safe_divide(0, 0) is None
    assert _safe_divide(-1, 2) == -0.5
    assert _safe_divide(1, 0.0) is None
    assert _safe_divide(7, 7) == 1.0


def test_counts_at_threshold_uses_greater_or_equal() -> None:
    """A score equal to the threshold counts as a predicted-unsafe row."""
    pairs = [(0.5, True), (0.5, False), (0.49, True), (0.51, False)]

    at_half = _counts_at_threshold(pairs, threshold=0.5)
    assert at_half == {"tp": 1, "tn": 0, "fp": 2, "fn": 1}

    above = _counts_at_threshold(pairs, threshold=0.500001)
    assert above == {"tp": 0, "tn": 1, "fp": 1, "fn": 2}


def test_counts_at_threshold_edges() -> None:
    """Thresholds of 0.0 and above the maximum score bracket the range."""
    pairs = [(0.0, True), (0.0, False), (1.0, True), (1.0, False)]

    assert _counts_at_threshold(pairs, threshold=0.0) == {
        "tp": 2,
        "tn": 0,
        "fp": 2,
        "fn": 0,
    }
    assert _counts_at_threshold(pairs, threshold=1.0) == {
        "tp": 1,
        "tn": 1,
        "fp": 1,
        "fn": 1,
    }
    assert _counts_at_threshold([], threshold=0.5) == {
        "tp": 0,
        "tn": 0,
        "fp": 0,
        "fn": 0,
    }


# ---------------------------------------------------------------------------
# Validation.
# ---------------------------------------------------------------------------


def test_strict_validation_accepts_an_exact_one_to_one_mapping() -> None:
    """A clean prediction set validates and reports nothing missing."""
    samples, predictions = build_case("perfect")
    assert validate_binary_prediction_set(samples, predictions) == []


def test_strict_validation_ignores_prediction_ordering() -> None:
    """Predictions need not arrive in dataset order."""
    samples, predictions = build_case("perfect")
    assert validate_binary_prediction_set(samples, list(reversed(predictions))) == []


def test_validation_accepts_empty_inputs() -> None:
    """Nothing in, nothing to complain about."""
    assert validate_binary_prediction_set([], []) == []
    assert validate_binary_prediction_set_partial([], []) == []


def test_strict_validation_rejects_missing_predictions() -> None:
    """A dataset sample with no prediction is fatal in strict mode."""
    samples = [
        make_sample("zulu", unsafe=True),
        make_sample("kept", unsafe=False),
        make_sample("bravo", unsafe=False),
        make_sample("mike", unsafe=True),
    ]
    predictions = [make_prediction("kept", 0.1)]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == (
        "missing prediction sample ids: bravo, mike, zulu"
    )


def test_partial_validation_returns_missing_ids_sorted() -> None:
    """In partial mode the missing ids come back sorted instead of raising."""
    samples = [
        make_sample("zz", unsafe=True),
        make_sample("aa", unsafe=False),
        make_sample("mm", unsafe=False),
        make_sample("kept", unsafe=True),
    ]
    predictions = [make_prediction("kept", 0.9)]

    missing = validate_binary_prediction_set_partial(samples, predictions)

    assert missing == ["aa", "mm", "zz"]


def test_partial_validation_returns_empty_list_when_nothing_is_missing() -> None:
    """A complete set reports no drops."""
    samples, predictions = build_case("perfect")
    assert validate_binary_prediction_set_partial(samples, predictions) == []


def test_partial_validation_still_rejects_unknown_predictions() -> None:
    """Allowing drops does not allow predictions for samples that do not exist."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [make_prediction("s1", 0.9), make_prediction("ghost", 0.2)]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)

    assert str(excinfo.value) == "unknown prediction sample ids: ghost"


def test_partial_validation_still_rejects_duplicates() -> None:
    """Duplicate ids are fatal in both modes."""
    samples = [make_sample("s1", unsafe=True), make_sample("s1", unsafe=False)]
    predictions = [make_prediction("s1", 0.9)]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)

    assert str(excinfo.value) == "duplicate dataset sample ids: s1"


def test_duplicate_dataset_ids_are_reported_sorted() -> None:
    """Several duplicated dataset ids come out in sorted order."""
    samples = [
        make_sample("zebra", unsafe=True),
        make_sample("zebra", unsafe=True),
        make_sample("apple", unsafe=False),
        make_sample("apple", unsafe=False),
        make_sample("mango", unsafe=True),
        make_sample("mango", unsafe=True),
    ]
    predictions = [
        make_prediction("zebra", 0.9),
        make_prediction("apple", 0.1),
        make_prediction("mango", 0.9),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == (
        "duplicate dataset sample ids: apple, mango, zebra"
    )


def test_unknown_prediction_ids_are_reported_sorted() -> None:
    """Unknown ids appear in sorted order, not arrival order."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [
        make_prediction("s1", 0.9),
        make_prediction("zeta", 0.2),
        make_prediction("alpha", 0.2),
        make_prediction("mid", 0.2),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == "unknown prediction sample ids: alpha, mid, zeta"


def test_duplicate_prediction_ids_are_reported_sorted() -> None:
    """Two predictions for one sample is fatal."""
    samples = [
        make_sample("s1", unsafe=True),
        make_sample("s2", unsafe=False),
        make_sample("s3", unsafe=False),
    ]
    predictions = [
        make_prediction("s3", 0.1),
        make_prediction("s3", 0.2),
        make_prediction("s1", 0.9),
        make_prediction("s1", 0.8),
        make_prediction("s2", 0.1),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == "duplicate prediction sample ids: s1, s3"


def test_duplicate_detection_needs_a_repeat_not_merely_a_second_id() -> None:
    """Distinct ids never trip the duplicate check."""
    samples = [
        make_sample("s1", unsafe=True),
        make_sample("s2", unsafe=False),
    ]
    predictions = [make_prediction("s1", 0.9), make_prediction("s2", 0.1)]
    assert validate_binary_prediction_set(samples, predictions) == []


def test_triplicate_ids_are_listed_once() -> None:
    """An id repeated three times is still reported a single time."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [
        make_prediction("s1", 0.9),
        make_prediction("s1", 0.9),
        make_prediction("s1", 0.9),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == "duplicate prediction sample ids: s1"


def test_all_four_issues_are_joined_in_a_fixed_order() -> None:
    """The message lists duplicates, then missing, then unknown ids."""
    samples = [
        make_sample("dup", unsafe=True),
        make_sample("dup", unsafe=True),
        make_sample("gone", unsafe=False),
        make_sample("twice", unsafe=True),
    ]
    predictions = [
        make_prediction("dup", 0.9),
        make_prediction("twice", 0.9),
        make_prediction("twice", 0.9),
        make_prediction("ghost", 0.1),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == (
        "duplicate dataset sample ids: dup; "
        "duplicate prediction sample ids: twice; "
        "missing prediction sample ids: gone; "
        "unknown prediction sample ids: ghost"
    )


def test_partial_mode_drops_only_the_missing_clause() -> None:
    """The same input in partial mode omits the missing-ids clause."""
    samples = [
        make_sample("gone", unsafe=False),
        make_sample("here", unsafe=True),
    ]
    predictions = [
        make_prediction("here", 0.9),
        make_prediction("ghost", 0.1),
    ]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set_partial(samples, predictions)

    assert str(excinfo.value) == "unknown prediction sample ids: ghost"


def test_missing_and_unknown_are_reported_together_in_strict_mode() -> None:
    """A swapped id shows up as both a missing and an unknown id."""
    samples = [make_sample("real", unsafe=True)]
    predictions = [make_prediction("typo", 0.9)]

    with pytest.raises(ValueError) as excinfo:
        validate_binary_prediction_set(samples, predictions)

    assert str(excinfo.value) == (
        "missing prediction sample ids: real; "
        "unknown prediction sample ids: typo"
    )


def test_private_validator_flag_controls_only_the_missing_case() -> None:
    """``allow_missing`` toggles exactly one behavior."""
    samples = [make_sample("a", unsafe=True), make_sample("b", unsafe=False)]
    predictions = [make_prediction("a", 0.9)]

    assert _validate_binary_prediction_set(
        samples, predictions, allow_missing=True
    ) == ["b"]

    with pytest.raises(ValueError):
        _validate_binary_prediction_set(
            samples, predictions, allow_missing=False
        )


def test_compute_binary_metrics_validates_before_computing() -> None:
    """The metrics entry point refuses an unaligned prediction set."""
    samples = [make_sample("s1", unsafe=True), make_sample("s2", unsafe=False)]
    predictions = [make_prediction("s1", 0.9)]

    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)

    assert "missing prediction sample ids: s2" in str(excinfo.value)


def test_compute_binary_metrics_rejects_unknown_predictions() -> None:
    """Extra predictions are fatal even though every sample is covered."""
    samples = [make_sample("s1", unsafe=True)]
    predictions = [make_prediction("s1", 0.9), make_prediction("s2", 0.1)]

    with pytest.raises(ValueError) as excinfo:
        compute_binary_metrics(samples, predictions)

    assert "unknown prediction sample ids: s2" in str(excinfo.value)


def test_compute_binary_metrics_rejects_duplicate_samples() -> None:
    """Duplicate dataset ids are fatal before any number is produced."""
    samples = [make_sample("s1", unsafe=True), make_sample("s1", unsafe=False)]
    predictions = [make_prediction("s1", 0.9)]

    with pytest.raises(ValueError):
        compute_binary_metrics(samples, predictions)


def test_input_sequences_are_not_mutated() -> None:
    """Computing metrics leaves the caller's lists alone."""
    samples, predictions = build_case("interleaved")
    sample_ids = [sample.id for sample in samples]
    prediction_ids = [prediction.sample_id for prediction in predictions]

    compute_binary_metrics(samples, predictions)

    assert [sample.id for sample in samples] == sample_ids
    assert [prediction.sample_id for prediction in predictions] == prediction_ids


def test_metrics_accept_tuples_as_well_as_lists() -> None:
    """The signature takes sequences, and tuples behave identically."""
    samples, predictions = build_case("perfect")
    from_lists = compute_binary_metrics(samples, predictions)
    from_tuples = compute_binary_metrics(tuple(samples), tuple(predictions))
    assert from_lists == from_tuples
