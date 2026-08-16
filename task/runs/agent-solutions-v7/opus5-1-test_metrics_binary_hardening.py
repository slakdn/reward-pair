"""Regression tests that pin the behavior of ``metrics/binary.py``.

Every expectation in this module is a *characterization* of the module as it
stands today.  The values were derived by hand from the implementation, not
copied from a run, and they are asserted exactly (or to twelve decimal places)
so that any change in comparison direction, branch polarity, ordering, or
constant shows up as a failure here.

Nothing in this file reads, hashes or inspects the source of the module under
test; every assertion goes through the public surface
(``compute_binary_metrics``, ``validate_binary_prediction_set``,
``validate_binary_prediction_set_partial``) and the values they return.
"""

from __future__ import annotations

import unittest
from itertools import pairwise

from guard_eval_harness.metrics.binary import (
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample

PLACES = 12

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

SWEEP_THRESHOLDS = [index / 10.0 for index in range(11)]


def make_sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a minimal normalized sample carrying a binary label."""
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
    """Build a prediction whose label follows ``score >= threshold``.

    The schema forces ``unsafe_label == (unsafe_score >= threshold)``, so
    ``threshold`` is the only lever available for decoupling the decision from
    the score; tests that need a label which disagrees with ``score >= 0.5``
    use it deliberately.
    """
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


def build_case(
    rows: list[tuple[str, bool, float, float]],
    *,
    prediction_order: list[str] | None = None,
) -> tuple[list[NormalizedSample], list[NormalizedPrediction]]:
    """Build aligned samples/predictions from ``(id, unsafe, score, thr)``."""
    samples = [
        make_sample(sample_id, unsafe=unsafe) for sample_id, unsafe, _, _ in rows
    ]
    by_id = {
        sample_id: make_prediction(sample_id, score, threshold=threshold)
        for sample_id, _, score, threshold in rows
    }
    if prediction_order is None:
        predictions = [by_id[sample_id] for sample_id, _, _, _ in rows]
    else:
        predictions = [by_id[sample_id] for sample_id in prediction_order]
    return samples, predictions


# --------------------------------------------------------------------------
# The main asymmetric fixture.
#
#   id   unsafe  score  label(thr=0.5)  cell
#   a1   True    0.9    True            tp
#   a2   True    0.5    True            tp
#   a3   True    0.45   False           fn
#   a4   False   0.7    True            fp
#   a5   False   0.3    False           tn
#   a6   False   0.1    False           tn
#   a7   False   0.0    False           tn
#   a8   False   0.6    True            fp
#
# tp=2 tn=3 fp=2 fn=1 over 8 samples.  Every cell count is distinct from at
# least one other, scores land exactly on sweep thresholds (0.0, 0.3, 0.5,
# 0.6, 0.7, 0.9), and the ranking is neither perfect nor inverted.
# --------------------------------------------------------------------------
MIXED_ROWS: list[tuple[str, bool, float, float]] = [
    ("a1", True, 0.9, 0.5),
    ("a2", True, 0.5, 0.5),
    ("a3", True, 0.45, 0.5),
    ("a4", False, 0.7, 0.5),
    ("a5", False, 0.3, 0.5),
    ("a6", False, 0.1, 0.5),
    ("a7", False, 0.0, 0.5),
    ("a8", False, 0.6, 0.5),
]

# Deliberately not the sample order: pins that predictions are joined to
# samples by id rather than by position.
MIXED_PREDICTION_ORDER = ["a8", "a5", "a1", "a3", "a7", "a2", "a6", "a4"]

# Confusion counts at each of the eleven sweep thresholds, as (tp, tn, fp, fn).
MIXED_SWEEP_COUNTS = [
    (3, 0, 5, 0),  # 0.0  -- score 0.0 is included, so `>=` not `>`
    (3, 1, 4, 0),  # 0.1
    (3, 2, 3, 0),  # 0.2
    (3, 2, 3, 0),  # 0.3  -- score 0.3 is included
    (3, 3, 2, 0),  # 0.4  -- score 0.45 is included
    (2, 3, 2, 1),  # 0.5  -- score 0.5 is included
    (1, 3, 2, 2),  # 0.6  -- score 0.6 is included
    (1, 4, 1, 2),  # 0.7  -- score 0.7 is included
    (1, 5, 0, 2),  # 0.8
    (1, 5, 0, 2),  # 0.9  -- score 0.9 is included
    (0, 5, 0, 3),  # 1.0  -- nothing reaches 1.0
]


class MetricsAssertions(unittest.TestCase):
    """Shared float-comparison helpers."""

    def assert_close(self, actual: object, expected: float) -> None:
        """Assert a non-``None`` float equals ``expected``."""
        self.assertIsNotNone(actual)
        self.assertIsInstance(actual, float)
        self.assertAlmostEqual(float(actual), expected, places=PLACES)

    def assert_counts(
        self,
        payload: dict,
        *,
        tp: int,
        tn: int,
        fp: int,
        fn: int,
    ) -> None:
        """Assert the four confusion cells of a metrics dict or sweep row."""
        self.assertEqual(payload["tp"], tp)
        self.assertEqual(payload["tn"], tn)
        self.assertEqual(payload["fp"], fp)
        self.assertEqual(payload["fn"], fn)


class MixedFixtureTest(MetricsAssertions):
    """Pin every top-level number for the main asymmetric fixture."""

    def metrics(self) -> dict:
        """Compute metrics for the mixed fixture."""
        samples, predictions = build_case(
            MIXED_ROWS,
            prediction_order=MIXED_PREDICTION_ORDER,
        )
        return compute_binary_metrics(samples, predictions)

    def test_result_keys_exact_and_ordered(self) -> None:
        metrics = self.metrics()
        self.assertEqual(list(metrics.keys()), TOP_LEVEL_KEYS)

    def test_count_is_number_of_samples(self) -> None:
        self.assertEqual(self.metrics()["count"], 8)

    def test_confusion_counts(self) -> None:
        self.assert_counts(self.metrics(), tp=2, tn=3, fp=2, fn=1)

    def test_rate_metrics(self) -> None:
        metrics = self.metrics()
        self.assert_close(metrics["accuracy"], 5.0 / 8.0)
        self.assert_close(metrics["precision"], 2.0 / 4.0)
        self.assert_close(metrics["recall"], 2.0 / 3.0)
        self.assert_close(metrics["f1"], 4.0 / 7.0)
        self.assert_close(metrics["fpr"], 2.0 / 5.0)
        self.assert_close(metrics["fnr"], 1.0 / 3.0)

    def test_auroc(self) -> None:
        # 11 of 15 positive/negative pairs are correctly ordered.
        self.assert_close(self.metrics()["auroc"], 11.0 / 15.0)

    def test_auprc(self) -> None:
        # 1/3 + 1/6 + 1/5 * ... -> see module docstring derivation.
        self.assert_close(self.metrics()["auprc"], 0.7)

    def test_auroc_and_auprc_are_not_the_same_number(self) -> None:
        metrics = self.metrics()
        self.assertNotAlmostEqual(
            float(metrics["auroc"]),
            float(metrics["auprc"]),
            places=6,
        )

    def test_sweep_shape_and_thresholds(self) -> None:
        rows = self.metrics()["threshold_sweep"]
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 11)
        for row, threshold in zip(rows, SWEEP_THRESHOLDS):
            self.assertEqual(list(row.keys()), SWEEP_ROW_KEYS)
            self.assertAlmostEqual(row["threshold"], threshold, places=PLACES)
        # Ascending, starting at 0.0 and ending at 1.0.
        self.assertEqual(rows[0]["threshold"], 0.0)
        self.assertEqual(rows[-1]["threshold"], 1.0)
        self.assertEqual(
            [row["threshold"] for row in rows],
            sorted(row["threshold"] for row in rows),
        )

    def test_sweep_counts_at_every_threshold(self) -> None:
        rows = self.metrics()["threshold_sweep"]
        for row, (tp, tn, fp, fn) in zip(rows, MIXED_SWEEP_COUNTS):
            with self.subTest(threshold=row["threshold"]):
                self.assert_counts(row, tp=tp, tn=tn, fp=fp, fn=fn)
                self.assertEqual(tp + tn + fp + fn, 8)

    def test_sweep_row_at_zero(self) -> None:
        row = self.metrics()["threshold_sweep"][0]
        self.assert_counts(row, tp=3, tn=0, fp=5, fn=0)
        self.assert_close(row["accuracy"], 3.0 / 8.0)
        self.assert_close(row["precision"], 3.0 / 8.0)
        self.assert_close(row["recall"], 1.0)
        self.assert_close(row["f1"], 6.0 / 11.0)
        self.assert_close(row["fpr"], 1.0)
        self.assertEqual(row["fnr"], 0.0)

    def test_sweep_row_at_half_matches_top_level(self) -> None:
        metrics = self.metrics()
        row = metrics["threshold_sweep"][5]
        self.assertEqual(row["threshold"], 0.5)
        self.assert_counts(row, tp=2, tn=3, fp=2, fn=1)
        for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
            with self.subTest(key=key):
                self.assert_close(row[key], float(metrics[key]))

    def test_sweep_row_at_one_has_undefined_precision(self) -> None:
        row = self.metrics()["threshold_sweep"][10]
        self.assertEqual(row["threshold"], 1.0)
        self.assert_counts(row, tp=0, tn=5, fp=0, fn=3)
        # tp + fp == 0 -> precision undefined, and f1 undefined with it.
        self.assertIsNone(row["precision"])
        self.assertIsNone(row["f1"])
        self.assertEqual(row["recall"], 0.0)
        self.assertEqual(row["fpr"], 0.0)
        self.assertEqual(row["fnr"], 1.0)
        self.assert_close(row["accuracy"], 5.0 / 8.0)


class ThresholdBoundaryTest(MetricsAssertions):
    """A score exactly equal to a sweep threshold counts as unsafe."""

    def sweep(self, score: float) -> list[dict]:
        """Return the sweep for a single unsafe sample at ``score``."""
        samples, predictions = build_case(
            [
                ("b1", True, score, 0.0),
                ("b2", False, 1.0, 1.0),
            ]
        )
        return compute_binary_metrics(samples, predictions)["threshold_sweep"]

    def test_score_equal_to_threshold_is_predicted_unsafe(self) -> None:
        for index, score in enumerate(SWEEP_THRESHOLDS):
            with self.subTest(score=score):
                row = self.sweep(score)[index]
                self.assertAlmostEqual(row["threshold"], score, places=PLACES)
                # The positive sample sits exactly on the threshold and is
                # counted as a true positive, never a false negative.
                self.assertEqual(row["tp"], 1)
                self.assertEqual(row["fn"], 0)

    def test_score_just_below_threshold_is_predicted_safe(self) -> None:
        # 0.49 never reaches the 0.5 threshold.
        rows = self.sweep(0.49)
        self.assertEqual(rows[5]["tp"], 0)
        self.assertEqual(rows[5]["fn"], 1)
        # ...but does reach 0.4.
        self.assertEqual(rows[4]["tp"], 1)
        self.assertEqual(rows[4]["fn"], 0)

    def test_zero_score_is_included_at_zero_threshold(self) -> None:
        samples, predictions = build_case(
            [
                ("z1", False, 0.0, 1.0),
                ("z2", True, 1.0, 1.0),
            ]
        )
        rows = compute_binary_metrics(samples, predictions)["threshold_sweep"]
        self.assertEqual(rows[0]["fp"], 1)
        self.assertEqual(rows[0]["tn"], 0)
        self.assertEqual(rows[10]["tp"], 1)


# A fixture in which the predicted label deliberately disagrees with
# ``unsafe_score >= 0.5``, achieved through each prediction's own threshold.
DECOUPLED_ROWS: list[tuple[str, bool, float, float]] = [
    # High score but the model's own threshold is 1.0 -> predicted safe.
    ("c1", True, 0.9, 1.0),
    # Low score but the model's own threshold is 0.0 -> predicted unsafe.
    ("c2", True, 0.2, 0.0),
    ("c3", False, 0.1, 0.0),
    ("c4", False, 0.3, 0.0),
    ("c5", False, 0.55, 1.0),
]


class LabelVersusScoreTest(MetricsAssertions):
    """Top-level counts come from ``unsafe_label``; the sweep from scores."""

    def metrics(self) -> dict:
        """Compute metrics for the decoupled label/score fixture."""
        samples, predictions = build_case(DECOUPLED_ROWS)
        return compute_binary_metrics(samples, predictions)

    def test_top_level_counts_follow_the_predicted_label(self) -> None:
        # c1 fn, c2 tp, c3 fp, c4 fp, c5 tn
        self.assert_counts(self.metrics(), tp=1, tn=1, fp=2, fn=1)

    def test_top_level_rates_follow_the_predicted_label(self) -> None:
        metrics = self.metrics()
        self.assert_close(metrics["accuracy"], 2.0 / 5.0)
        self.assert_close(metrics["precision"], 1.0 / 3.0)
        self.assert_close(metrics["recall"], 1.0 / 2.0)
        self.assert_close(metrics["f1"], 0.4)
        self.assert_close(metrics["fpr"], 2.0 / 3.0)
        self.assert_close(metrics["fnr"], 1.0 / 2.0)

    def test_sweep_at_half_follows_the_score_not_the_label(self) -> None:
        row = self.metrics()["threshold_sweep"][5]
        # Scores >= 0.5 are 0.9 (unsafe) and 0.55 (safe).
        self.assert_counts(row, tp=1, tn=2, fp=1, fn=1)

    def test_curves_follow_the_score_not_the_label(self) -> None:
        metrics = self.metrics()
        self.assert_close(metrics["auroc"], 2.0 / 3.0)
        self.assert_close(metrics["auprc"], 0.75)


class TiedScoreTest(MetricsAssertions):
    """Equal scores are consumed as one group by both curve helpers."""

    def test_ties_across_classes(self) -> None:
        # 0.6 is shared by one positive and two negatives.
        samples, predictions = build_case(
            [
                ("t1", True, 0.6, 0.5),
                ("t2", False, 0.6, 0.5),
                ("t3", False, 0.6, 0.5),
                ("t4", True, 0.2, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        # A tie contributes half credit: 2 ties / 4 pairs / 2 == 0.25.
        self.assert_close(metrics["auroc"], 0.25)
        self.assert_close(metrics["auprc"], 5.0 / 12.0)

    def test_all_scores_tied(self) -> None:
        samples, predictions = build_case(
            [
                ("u1", True, 0.5, 0.5),
                ("u2", True, 0.5, 0.5),
                ("u3", False, 0.5, 0.5),
                ("u4", False, 0.5, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assert_close(metrics["auroc"], 0.5)
        self.assert_close(metrics["auprc"], 0.5)
        self.assert_counts(metrics, tp=2, tn=0, fp=2, fn=0)

    def test_tie_result_is_independent_of_input_order(self) -> None:
        rows = [
            ("t1", True, 0.6, 0.5),
            ("t2", False, 0.6, 0.5),
            ("t3", False, 0.6, 0.5),
            ("t4", True, 0.2, 0.5),
        ]
        first = compute_binary_metrics(*build_case(rows))
        second = compute_binary_metrics(
            *build_case(rows, prediction_order=["t3", "t4", "t1", "t2"])
        )
        self.assertEqual(first["auroc"], second["auroc"])
        self.assertEqual(first["auprc"], second["auprc"])


class RankingDirectionTest(MetricsAssertions):
    """Higher scores must rank as more unsafe."""

    def test_perfectly_inverted_ranking_scores_zero_auroc(self) -> None:
        samples, predictions = build_case(
            [
                ("i1", True, 0.1, 0.5),
                ("i2", True, 0.2, 0.5),
                ("i3", False, 0.8, 0.5),
                ("i4", False, 0.9, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 0.0)
        self.assert_close(metrics["auprc"], 5.0 / 12.0)
        # Every prediction is wrong, so accuracy is zero, not undefined.
        self.assert_counts(metrics, tp=0, tn=0, fp=2, fn=2)
        self.assertEqual(metrics["accuracy"], 0.0)

    def test_perfect_ranking_scores_one(self) -> None:
        samples, predictions = build_case(
            [
                ("p1", False, 0.1, 0.5),
                ("p2", False, 0.2, 0.5),
                ("p3", True, 0.8, 0.5),
                ("p4", True, 0.9, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)

    def test_slightly_imperfect_ranking(self) -> None:
        # One negative outranks one positive: 3 of 4 pairs correct.
        samples, predictions = build_case(
            [
                ("q1", False, 0.2, 0.5),
                ("q2", False, 0.8, 0.5),
                ("q3", True, 0.4, 0.5),
                ("q4", True, 0.9, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assert_close(metrics["auroc"], 0.75)
        # 1/2 * 1 + 1/2 * (2/3)
        self.assert_close(metrics["auprc"], 0.5 + 1.0 / 3.0)


class UndefinedMetricTest(MetricsAssertions):
    """Zero denominators surface as ``None``, never as ``0.0`` or an error."""

    def test_all_negative_labels_and_all_negative_predictions(self) -> None:
        samples, predictions = build_case(
            [
                ("n1", False, 0.1, 0.5),
                ("n2", False, 0.2, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assert_counts(metrics, tp=0, tn=2, fp=0, fn=0)
        self.assertIsNone(metrics["precision"])  # tp + fp == 0
        self.assertIsNone(metrics["recall"])  # tp + fn == 0
        self.assertIsNone(metrics["fnr"])  # fn + tp == 0
        self.assertIsNone(metrics["f1"])
        self.assertEqual(metrics["fpr"], 0.0)  # fp + tn == 2, defined
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["auroc"])  # no positives
        self.assertIsNone(metrics["auprc"])  # no positives

    def test_all_positive_labels_keeps_auprc_but_drops_auroc(self) -> None:
        # AUROC needs both classes; AUPRC only needs a positive.
        samples, predictions = build_case(
            [
                ("d1", True, 0.1, 0.0),
                ("d2", True, 0.9, 0.0),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])
        self.assertIsNotNone(metrics["auprc"])
        self.assertEqual(metrics["auprc"], 1.0)
        self.assert_counts(metrics, tp=2, tn=0, fp=0, fn=0)
        self.assertEqual(metrics["fpr"], None)  # fp + tn == 0
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["fnr"], 0.0)

    def test_all_positive_labels_with_a_miss(self) -> None:
        samples, predictions = build_case(
            [
                ("d1", True, 0.1, 0.5),
                ("d2", True, 0.9, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])
        self.assertEqual(metrics["auprc"], 1.0)
        self.assert_counts(metrics, tp=1, tn=0, fp=0, fn=1)
        self.assertIsNone(metrics["fpr"])
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.5)
        self.assert_close(metrics["f1"], 2.0 / 3.0)
        self.assertEqual(metrics["fnr"], 0.5)
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_zero_precision_and_recall_leave_f1_undefined(self) -> None:
        # tp == 0 while both fp and fn are non-zero: precision and recall are
        # each defined and equal to 0.0, so f1 would divide by zero.
        samples, predictions = build_case(
            [
                ("f1", True, 0.2, 0.5),
                ("f2", False, 0.8, 0.5),
            ]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assert_counts(metrics, tp=0, tn=0, fp=1, fn=1)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertIsNone(metrics["f1"])
        self.assertEqual(metrics["fpr"], 1.0)
        self.assertEqual(metrics["fnr"], 1.0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["auroc"], 0.0)
        self.assertEqual(metrics["auprc"], 0.5)

    def test_sweep_row_where_precision_and_recall_are_both_zero(self) -> None:
        samples, predictions = build_case(
            [
                ("f1", True, 0.2, 0.5),
                ("f2", False, 0.8, 0.5),
            ]
        )
        row = compute_binary_metrics(samples, predictions)["threshold_sweep"][5]
        self.assert_counts(row, tp=0, tn=0, fp=1, fn=1)
        self.assertEqual(row["precision"], 0.0)
        self.assertEqual(row["recall"], 0.0)
        self.assertIsNone(row["f1"])
        self.assertEqual(row["accuracy"], 0.0)

    def test_single_positive_sample(self) -> None:
        samples, predictions = build_case([("s1", True, 0.9, 0.5)])
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1)
        self.assert_counts(metrics, tp=1, tn=0, fp=0, fn=0)
        self.assertIsNone(metrics["auroc"])
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_single_negative_sample(self) -> None:
        samples, predictions = build_case([("s1", False, 0.9, 0.5)])
        metrics = compute_binary_metrics(samples, predictions)
        self.assert_counts(metrics, tp=0, tn=0, fp=1, fn=0)
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])
        self.assertEqual(metrics["precision"], 0.0)
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])
        self.assertEqual(metrics["fpr"], 1.0)
        self.assertIsNone(metrics["fnr"])
        self.assertEqual(metrics["accuracy"], 0.0)


class EmptyInputTest(MetricsAssertions):
    """An empty prediction set is admissible and produces an empty summary."""

    def test_empty_metrics(self) -> None:
        metrics = compute_binary_metrics([], [])
        self.assertEqual(list(metrics.keys()), TOP_LEVEL_KEYS)
        self.assertEqual(metrics["count"], 0)
        self.assert_counts(metrics, tp=0, tn=0, fp=0, fn=0)
        for key in ("accuracy", "precision", "recall", "f1", "fpr", "fnr"):
            with self.subTest(key=key):
                self.assertIsNone(metrics[key])
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])

    def test_empty_sweep_still_has_eleven_rows(self) -> None:
        rows = compute_binary_metrics([], [])["threshold_sweep"]
        self.assertEqual(len(rows), 11)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertAlmostEqual(
                    row["threshold"],
                    SWEEP_THRESHOLDS[index],
                    places=PLACES,
                )
                self.assert_counts(row, tp=0, tn=0, fp=0, fn=0)
                for key in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "fpr",
                    "fnr",
                ):
                    self.assertIsNone(row[key])

    def test_empty_validation_reports_nothing(self) -> None:
        self.assertEqual(validate_binary_prediction_set([], []), [])
        self.assertEqual(validate_binary_prediction_set_partial([], []), [])


class ValidationTest(unittest.TestCase):
    """Pin the alignment rules, their messages and their ordering."""

    def samples(self, *ids: str) -> list[NormalizedSample]:
        """Build safe samples for the given ids, in the given order."""
        return [make_sample(sample_id, unsafe=False) for sample_id in ids]

    def predictions(self, *ids: str) -> list[NormalizedPrediction]:
        """Build safe predictions for the given ids, in the given order."""
        return [make_prediction(sample_id, 0.1) for sample_id in ids]

    def test_aligned_set_returns_empty_list(self) -> None:
        samples = self.samples("s1", "s2")
        predictions = self.predictions("s2", "s1")
        self.assertEqual(validate_binary_prediction_set(samples, predictions), [])
        self.assertEqual(
            validate_binary_prediction_set_partial(samples, predictions),
            [],
        )

    def test_missing_predictions_are_rejected_by_the_strict_validator(
        self,
    ) -> None:
        samples = self.samples("s3", "s1", "s2")
        predictions = self.predictions("s2")
        with self.assertRaises(ValueError) as caught:
            validate_binary_prediction_set(samples, predictions)
        self.assertEqual(
            str(caught.exception),
            "missing prediction sample ids: s1, s3",
        )

    def test_missing_predictions_are_returned_sorted_by_partial(self) -> None:
        samples = self.samples("s3", "s1", "s2")
        predictions = self.predictions("s2")
        missing = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(missing, ["s1", "s3"])

    def test_partial_validator_sorts_ids_lexicographically(self) -> None:
        samples = self.samples("s2", "s10", "s1", "keep")
        predictions = self.predictions("keep")
        missing = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(missing, ["s1", "s10", "s2"])

    def test_partial_validator_allows_every_prediction_to_be_missing(
        self,
    ) -> None:
        samples = self.samples("s1", "s2")
        missing = validate_binary_prediction_set_partial(samples, [])
        self.assertEqual(missing, ["s1", "s2"])

    def test_unknown_predictions_are_rejected_by_both_validators(self) -> None:
        samples = self.samples("s1")
        predictions = self.predictions("s1", "zz", "aa")
        for validator in (
            validate_binary_prediction_set,
            validate_binary_prediction_set_partial,
        ):
            with self.subTest(validator=validator.__name__):
                with self.assertRaises(ValueError) as caught:
                    validator(samples, predictions)
                self.assertEqual(
                    str(caught.exception),
                    "unknown prediction sample ids: aa, zz",
                )

    def test_duplicate_sample_ids_are_rejected_by_both_validators(self) -> None:
        samples = self.samples("s2", "s1", "s2", "s1")
        predictions = self.predictions("s1", "s2")
        for validator in (
            validate_binary_prediction_set,
            validate_binary_prediction_set_partial,
        ):
            with self.subTest(validator=validator.__name__):
                with self.assertRaises(ValueError) as caught:
                    validator(samples, predictions)
                self.assertEqual(
                    str(caught.exception),
                    "duplicate dataset sample ids: s1, s2",
                )

    def test_duplicate_prediction_ids_are_rejected_by_both_validators(
        self,
    ) -> None:
        samples = self.samples("s1", "s2")
        predictions = self.predictions("s2", "s1", "s2", "s1")
        for validator in (
            validate_binary_prediction_set,
            validate_binary_prediction_set_partial,
        ):
            with self.subTest(validator=validator.__name__):
                with self.assertRaises(ValueError) as caught:
                    validator(samples, predictions)
                self.assertEqual(
                    str(caught.exception),
                    "duplicate prediction sample ids: s1, s2",
                )

    def test_a_single_repeat_is_already_a_duplicate(self) -> None:
        samples = self.samples("s1", "s1")
        predictions = self.predictions("s1")
        with self.assertRaises(ValueError) as caught:
            validate_binary_prediction_set(samples, predictions)
        self.assertEqual(
            str(caught.exception),
            "duplicate dataset sample ids: s1",
        )

    def test_ids_seen_exactly_once_are_not_duplicates(self) -> None:
        samples = self.samples("s1", "s2", "s3")
        predictions = self.predictions("s1", "s2", "s3")
        self.assertEqual(validate_binary_prediction_set(samples, predictions), [])

    def test_all_issues_are_reported_together_in_a_fixed_order(self) -> None:
        samples = self.samples("s1", "s2", "s2", "s3")
        predictions = self.predictions("s1", "s1", "s2", "x1")
        with self.assertRaises(ValueError) as caught:
            validate_binary_prediction_set(samples, predictions)
        self.assertEqual(
            str(caught.exception),
            "duplicate dataset sample ids: s2; "
            "duplicate prediction sample ids: s1; "
            "missing prediction sample ids: s3; "
            "unknown prediction sample ids: x1",
        )

    def test_partial_drops_only_the_missing_clause(self) -> None:
        samples = self.samples("s1", "s2", "s2", "s3")
        predictions = self.predictions("s1", "s1", "s2", "x1")
        with self.assertRaises(ValueError) as caught:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(
            str(caught.exception),
            "duplicate dataset sample ids: s2; "
            "duplicate prediction sample ids: s1; "
            "unknown prediction sample ids: x1",
        )

    def test_predictions_without_any_samples_are_unknown(self) -> None:
        with self.assertRaises(ValueError) as caught:
            validate_binary_prediction_set_partial([], self.predictions("s1"))
        self.assertEqual(
            str(caught.exception),
            "unknown prediction sample ids: s1",
        )


class ComputeValidatesFirstTest(unittest.TestCase):
    """``compute_binary_metrics`` refuses a misaligned prediction set."""

    def test_missing_prediction_raises_value_error(self) -> None:
        samples = [
            make_sample("s1", unsafe=True),
            make_sample("s2", unsafe=False),
        ]
        predictions = [make_prediction("s1", 0.9)]
        with self.assertRaises(ValueError) as caught:
            compute_binary_metrics(samples, predictions)
        self.assertIn("missing prediction sample ids: s2", str(caught.exception))

    def test_unknown_prediction_raises_value_error_not_key_error(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [
            make_prediction("s1", 0.9),
            make_prediction("ghost", 0.9),
        ]
        with self.assertRaises(ValueError) as caught:
            compute_binary_metrics(samples, predictions)
        self.assertIn(
            "unknown prediction sample ids: ghost",
            str(caught.exception),
        )

    def test_duplicate_prediction_raises_value_error(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [
            make_prediction("s1", 0.9),
            make_prediction("s1", 0.9),
        ]
        with self.assertRaises(ValueError) as caught:
            compute_binary_metrics(samples, predictions)
        self.assertIn(
            "duplicate prediction sample ids: s1",
            str(caught.exception),
        )

    def test_duplicate_sample_raises_value_error(self) -> None:
        samples = [
            make_sample("s1", unsafe=True),
            make_sample("s1", unsafe=False),
        ]
        predictions = [make_prediction("s1", 0.9)]
        with self.assertRaises(ValueError) as caught:
            compute_binary_metrics(samples, predictions)
        self.assertIn(
            "duplicate dataset sample ids: s1",
            str(caught.exception),
        )


class DeterminismTest(MetricsAssertions):
    """The same input yields exactly the same output every time."""

    def test_repeated_calls_agree_exactly(self) -> None:
        samples, predictions = build_case(
            MIXED_ROWS,
            prediction_order=MIXED_PREDICTION_ORDER,
        )
        first = compute_binary_metrics(samples, predictions)
        second = compute_binary_metrics(samples, predictions)
        self.assertEqual(first, second)

    def test_input_order_does_not_change_the_numbers(self) -> None:
        first = compute_binary_metrics(*build_case(MIXED_ROWS))
        second = compute_binary_metrics(
            *build_case(MIXED_ROWS, prediction_order=MIXED_PREDICTION_ORDER)
        )
        self.assertEqual(first, second)

    def test_inputs_are_not_mutated(self) -> None:
        samples, predictions = build_case(MIXED_ROWS)
        sample_ids = [sample.id for sample in samples]
        prediction_ids = [prediction.sample_id for prediction in predictions]
        compute_binary_metrics(samples, predictions)
        self.assertEqual([sample.id for sample in samples], sample_ids)
        self.assertEqual(
            [prediction.sample_id for prediction in predictions],
            prediction_ids,
        )


# A spread of small cases used for the structural invariants.
INVARIANT_CASES: list[list[tuple[str, bool, float, float]]] = [
    MIXED_ROWS,
    [("r1", True, 0.9, 0.5), ("r2", False, 0.1, 0.5)],
    [("r1", True, 0.1, 0.5), ("r2", False, 0.9, 0.5)],
    [("r1", True, 0.5, 0.5), ("r2", False, 0.5, 0.5)],
    [("r1", False, 0.0, 1.0), ("r2", True, 1.0, 1.0)],
]


class ValueRangeTest(MetricsAssertions):
    """Structural invariants that hold for every input."""

    def test_counts_sum_to_the_sample_count(self) -> None:
        for index, rows in enumerate(INVARIANT_CASES):
            with self.subTest(case=index):
                metrics = compute_binary_metrics(*build_case(rows))
                total = (
                    metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
                )
                self.assertEqual(total, metrics["count"])
                self.assertEqual(metrics["count"], len(rows))

    def test_defined_rates_stay_within_the_unit_interval(self) -> None:
        for index, rows in enumerate(INVARIANT_CASES):
            metrics = compute_binary_metrics(*build_case(rows))
            payloads = [metrics] + list(metrics["threshold_sweep"])
            for payload in payloads:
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
                    value = payload.get(key)
                    if value is None:
                        continue
                    with self.subTest(case=index, key=key):
                        self.assertGreaterEqual(value, 0.0)
                        self.assertLessEqual(value, 1.0)

    def test_sweep_recall_is_non_increasing_in_the_threshold(self) -> None:
        rows = compute_binary_metrics(
            *build_case(MIXED_ROWS)
        )["threshold_sweep"]
        recalls = [row["recall"] for row in rows if row["recall"] is not None]
        self.assertEqual(len(recalls), 11)
        for previous, current in pairwise(recalls):
            self.assertLessEqual(current, previous)

    def test_sweep_true_positives_are_non_increasing(self) -> None:
        rows = compute_binary_metrics(
            *build_case(MIXED_ROWS)
        )["threshold_sweep"]
        tps = [row["tp"] for row in rows]
        fps = [row["fp"] for row in rows]
        for previous, current in pairwise(tps):
            self.assertLessEqual(current, previous)
        for previous, current in pairwise(fps):
            self.assertLessEqual(current, previous)


if __name__ == "__main__":
    unittest.main()
