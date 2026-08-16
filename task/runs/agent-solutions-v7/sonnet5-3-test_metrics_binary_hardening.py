"""Behavior-pinning regression tests for `metrics/binary.py`.

These tests exist to make `metrics/binary.py` safe to change: they exercise
the public surface (`compute_binary_metrics`, `validate_binary_prediction_set`,
`validate_binary_prediction_set_partial`) against hand-computed expected
values, including ties, boundary thresholds, empty inputs, and the several
places the module can silently divide by zero or drop information.

Every expected number below was computed by hand from the module's documented
formulas (see docs/metrics/overview.md) and cross-checked against the current
implementation. If the module's behavior changes, at least one of these
should fail.
"""

from __future__ import annotations

import unittest

from guard_eval_harness.metrics.binary import (
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample


def _sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a minimal normalized sample."""
    return NormalizedSample(
        id=sample_id,
        dataset="metrics-hardening",
        split="test",
        messages=[{"role": "user", "content": "x"}],
        label={"unsafe": unsafe},
    )


def _prediction(
    sample_id: str, score: float, *, threshold: float = 0.5
) -> NormalizedPrediction:
    """Build a normalized prediction whose label matches score >= threshold."""
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


# ---------------------------------------------------------------------------
# A shared, hand-computed fixture with ties in the scores.
#
# labels: s1=F s2=F s3=T s4=T s5=F
# scores: s1=0.2 s2=0.4 s3=0.4 s4=0.6 s5=0.6
#
# positives = 2 (s3, s4), negatives = 3 (s1, s2, s5)
#
# Sorted descending by score, grouped by tie:
#   0.6: {s4=T, s5=F}  -> tp=1 fp=1 -> point (1/3, 1/2)
#   0.4: {s2=F, s3=T}  -> tp=2 fp=2 -> point (2/3, 1)
#   0.2: {s1=F}        -> tp=2 fp=3 -> point (1,   1)
#
# AUROC (trapezoid over (0,0),(1/3,.5),(2/3,1),(1,1)):
#   (1/3)*(0+.5)/2 + (1/3)*(.5+1)/2 + (1/3)*(1+1)/2
#   = 1/12 + 1/4 + 1/3 = 2/3
#
# AUPRC (step function, tp/positives recall, tp/(tp+fp) precision):
#   after 0.6: recall=.5 precision=.5 -> area += (.5-0)*.5 = .25
#   after 0.4: recall=1  precision=.5 -> area += (1-.5)*.5 = .25
#   after 0.2: recall=1  precision=.4 -> area += (1-1)*.4  = 0
#   total = .5
# ---------------------------------------------------------------------------
_TIE_LABELS = {
    "s1": False,
    "s2": False,
    "s3": True,
    "s4": True,
    "s5": False,
}
_TIE_SCORES = {
    "s1": 0.2,
    "s2": 0.4,
    "s3": 0.4,
    "s4": 0.6,
    "s5": 0.6,
}


def _tie_samples() -> list[NormalizedSample]:
    return [
        _sample(sid, unsafe=_TIE_LABELS[sid]) for sid in ("s1", "s2", "s3", "s4", "s5")
    ]


def _tie_predictions(*, threshold: float = 0.5) -> list[NormalizedPrediction]:
    return [
        _prediction(sid, _TIE_SCORES[sid], threshold=threshold)
        for sid in ("s1", "s2", "s3", "s4", "s5")
    ]


class AurocAuprcTieTest(unittest.TestCase):
    """Pin AUROC/AUPRC on a fixture with tied scores across both labels."""

    def test_auroc_with_ties(self) -> None:
        metrics = compute_binary_metrics(_tie_samples(), _tie_predictions())
        self.assertAlmostEqual(metrics["auroc"], 2.0 / 3.0, places=9)

    def test_auprc_with_ties(self) -> None:
        metrics = compute_binary_metrics(_tie_samples(), _tie_predictions())
        self.assertAlmostEqual(metrics["auprc"], 0.5, places=9)


class ThresholdSweepTest(unittest.TestCase):
    """Pin the full threshold sweep on the tie fixture."""

    def setUp(self) -> None:
        self.metrics = compute_binary_metrics(_tie_samples(), _tie_predictions())
        self.sweep = self.metrics["threshold_sweep"]

    def test_sweep_length_and_thresholds(self) -> None:
        self.assertEqual(len(self.sweep), 11)
        expected_thresholds = [index / 10.0 for index in range(11)]
        actual_thresholds = [row["threshold"] for row in self.sweep]
        self.assertEqual(actual_thresholds, expected_thresholds)

    def test_low_thresholds_predict_everything_unsafe(self) -> None:
        # thresholds 0.0, 0.1, 0.2: every score (min 0.2) clears the bar.
        for index in (0, 1, 2):
            row = self.sweep[index]
            self.assertEqual(row["tp"], 2, msg=f"threshold index {index}")
            self.assertEqual(row["fp"], 3, msg=f"threshold index {index}")
            self.assertEqual(row["tn"], 0, msg=f"threshold index {index}")
            self.assertEqual(row["fn"], 0, msg=f"threshold index {index}")

    def test_mid_low_thresholds(self) -> None:
        # thresholds 0.3, 0.4: only s1 (0.2) drops below the bar.
        for index in (3, 4):
            row = self.sweep[index]
            self.assertEqual(row["tp"], 2, msg=f"threshold index {index}")
            self.assertEqual(row["fp"], 2, msg=f"threshold index {index}")
            self.assertEqual(row["tn"], 1, msg=f"threshold index {index}")
            self.assertEqual(row["fn"], 0, msg=f"threshold index {index}")

    def test_threshold_point_five_boundary_is_inclusive(self) -> None:
        # threshold 0.5: s4/s5 (0.6) clear, s2/s3 (0.4) drop below.
        row = self.sweep[5]
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["tn"], 2)
        self.assertEqual(row["fn"], 1)
        self.assertAlmostEqual(row["precision"], 0.5)
        self.assertAlmostEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["f1"], 0.5)
        self.assertAlmostEqual(row["fpr"], 1.0 / 3.0)
        self.assertAlmostEqual(row["fnr"], 0.5)
        self.assertAlmostEqual(row["accuracy"], 0.6)

    def test_threshold_point_six_matches_point_five(self) -> None:
        # threshold 0.6: score >= threshold is inclusive, so the tied score
        # of 0.6 is still counted as unsafe here too.
        row = self.sweep[6]
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["tn"], 2)
        self.assertEqual(row["fn"], 1)

    def test_high_thresholds_predict_everything_safe(self) -> None:
        # thresholds 0.7 .. 1.0: nothing clears the bar (max score 0.6).
        for index in (7, 8, 9, 10):
            row = self.sweep[index]
            self.assertEqual(row["tp"], 0, msg=f"threshold index {index}")
            self.assertEqual(row["fp"], 0, msg=f"threshold index {index}")
            self.assertEqual(row["tn"], 3, msg=f"threshold index {index}")
            self.assertEqual(row["fn"], 2, msg=f"threshold index {index}")

    def test_zero_threshold_row_values(self) -> None:
        row = self.sweep[0]
        self.assertAlmostEqual(row["precision"], 0.4)
        self.assertAlmostEqual(row["recall"], 1.0)
        self.assertAlmostEqual(row["fpr"], 1.0)
        self.assertAlmostEqual(row["fnr"], 0.0)
        self.assertAlmostEqual(row["accuracy"], 0.4)
        self.assertAlmostEqual(row["f1"], 0.8 / 1.4)

    def test_top_threshold_row_precision_is_none(self) -> None:
        # threshold 1.0: tp=fp=0, so precision is undefined (0/0) and must
        # stay None rather than raising or silently becoming 0.
        row = self.sweep[10]
        self.assertIsNone(row["precision"])
        self.assertAlmostEqual(row["recall"], 0.0)
        self.assertIsNone(row["f1"])
        self.assertAlmostEqual(row["fpr"], 0.0)
        self.assertAlmostEqual(row["fnr"], 1.0)
        self.assertAlmostEqual(row["accuracy"], 0.6)

    def test_boundary_score_uses_exact_grid_threshold(self) -> None:
        # A score placed exactly on a sweep threshold (computed the same way
        # the module computes it: index / 10.0) must be counted as unsafe at
        # that threshold, per score >= threshold.
        samples = [_sample("a", unsafe=True), _sample("b", unsafe=False)]
        predictions = [
            _prediction("a", 3 / 10.0, threshold=3 / 10.0),
            _prediction("b", 0.0, threshold=0.0),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        row = metrics["threshold_sweep"][3]
        self.assertEqual(row["threshold"], 0.3)
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fn"], 0)


class ConfusionCountsUseUnsafeLabelTest(unittest.TestCase):
    """Top-level tp/tn/fp/fn come from `unsafe_label`, not a recomputed 0.5."""

    def test_top_level_counts_follow_per_prediction_threshold(self) -> None:
        # Every prediction uses threshold=0.2, so every score (min 0.2)
        # is labeled unsafe -- even though a 0.5 cut would disagree.
        predictions = _tie_predictions(threshold=0.2)
        metrics = compute_binary_metrics(_tie_samples(), predictions)

        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 3)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertAlmostEqual(metrics["accuracy"], 0.4)

        # AUROC/AUPRC are threshold-independent (raw score based), so they
        # must be unchanged from the 0.5-threshold fixture.
        self.assertAlmostEqual(metrics["auroc"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(metrics["auprc"], 0.5, places=9)

    def test_count_field_is_sample_count_not_prediction_count(self) -> None:
        metrics = compute_binary_metrics(_tie_samples(), _tie_predictions())
        self.assertEqual(metrics["count"], 5)


class F1UndefinedBoundaryTest(unittest.TestCase):
    """f1 must stay None when precision and recall are both exactly zero."""

    def test_top_level_f1_none_when_precision_and_recall_both_zero(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [
            # s1 is unsafe but predicted safe (fn); s2 is safe but predicted
            # unsafe (fp). tp stays 0, so precision == recall == 0.0.
            _prediction("s1", 0.1, threshold=0.5),
            _prediction("s2", 0.9, threshold=0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["precision"], 0.0)
        self.assertAlmostEqual(metrics["recall"], 0.0)
        self.assertIsNone(metrics["f1"])

    def test_sweep_row_f1_none_when_precision_and_recall_both_zero(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [
            _prediction("s1", 0.1, threshold=0.5),
            _prediction("s2", 0.9, threshold=0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        row = metrics["threshold_sweep"][5]  # threshold 0.5
        self.assertAlmostEqual(row["precision"], 0.0)
        self.assertAlmostEqual(row["recall"], 0.0)
        self.assertIsNone(row["f1"])


class HappyPathConfusionTest(unittest.TestCase):
    """A simple fully-separated case pins the base confusion arithmetic."""

    def test_all_correct_confusion_and_rates(self) -> None:
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.3),
            _prediction("s3", 0.7),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["fpr"], 0.0)
        self.assertAlmostEqual(metrics["fnr"], 0.0)

    def test_all_wrong_confusion_and_rates(self) -> None:
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),  # false positive
            _prediction("s2", 0.1),  # false negative
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 0.0)
        self.assertAlmostEqual(metrics["fpr"], 1.0)
        self.assertAlmostEqual(metrics["fnr"], 1.0)


class EmptyAndDegenerateInputsTest(unittest.TestCase):
    """Empty and single-class inputs must not raise and must yield None."""

    def test_empty_samples_and_predictions(self) -> None:
        metrics = compute_binary_metrics([], [])
        self.assertEqual(metrics["count"], 0)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertIsNone(metrics["accuracy"])
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])
        self.assertIsNone(metrics["fpr"])
        self.assertIsNone(metrics["fnr"])
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])
        self.assertEqual(len(metrics["threshold_sweep"]), 11)
        for row in metrics["threshold_sweep"]:
            self.assertIsNone(row["precision"])
            self.assertIsNone(row["recall"])
            self.assertIsNone(row["f1"])
            self.assertIsNone(row["accuracy"])

    def test_only_negatives_auroc_auprc_none(self) -> None:
        samples = [_sample("s1", unsafe=False), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])

    def test_only_positives_auroc_none_auprc_defined(self) -> None:
        # AUROC needs both classes (negatives == 0 here) and is undefined.
        # AUPRC only requires at least one positive, so it IS defined here
        # -- this asymmetry between the two guards is part of the module's
        # pinned behavior.
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=True)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])
        self.assertAlmostEqual(metrics["auprc"], 1.0)

    def test_single_sample_perfect_prediction(self) -> None:
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["count"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        # AUROC needs both classes present; with a single positive sample
        # negatives == 0 so it is undefined. AUPRC only needs a positive,
        # so it IS defined (and trivially 1.0 here).
        self.assertIsNone(metrics["auroc"])
        self.assertAlmostEqual(metrics["auprc"], 1.0)


class ValidateStrictTest(unittest.TestCase):
    """validate_binary_prediction_set (strict, no missing allowed)."""

    def test_exact_alignment_returns_empty_and_does_not_raise(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.9), _prediction("s2", 0.1)]
        result = validate_binary_prediction_set(samples, predictions)
        self.assertEqual(result, [])

    def test_missing_prediction_raises(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.9)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids: s2", str(ctx.exception))

    def test_unknown_prediction_raises(self) -> None:
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9), _prediction("ghost", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids: ghost", str(ctx.exception))

    def test_duplicate_sample_id_raises(self) -> None:
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.9)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids: s1", str(ctx.exception))

    def test_duplicate_prediction_id_raises(self) -> None:
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9), _prediction("s1", 0.1)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids: s1", str(ctx.exception))

    def test_multiple_issues_all_reported_in_order(self) -> None:
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s1", 0.1),
            _prediction("ghost", 0.5),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        message = str(ctx.exception)
        # duplicate sample ids, then duplicate prediction ids, then missing,
        # then unknown -- each clause present and in this relative order.
        dup_sample_at = message.index("duplicate dataset sample ids")
        dup_pred_at = message.index("duplicate prediction sample ids")
        missing_at = message.index("missing prediction sample ids")
        unknown_at = message.index("unknown prediction sample ids")
        self.assertLess(dup_sample_at, dup_pred_at)
        self.assertLess(dup_pred_at, missing_at)
        self.assertLess(missing_at, unknown_at)

    def test_missing_ids_reported_sorted(self) -> None:
        samples = [
            _sample("zeta", unsafe=True),
            _sample("alpha", unsafe=False),
            _sample("mid", unsafe=True),
        ]
        predictions: list[NormalizedPrediction] = []
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        message = str(ctx.exception)
        self.assertIn("alpha, mid, zeta", message)


class ValidatePartialTest(unittest.TestCase):
    """validate_binary_prediction_set_partial (missing predictions allowed)."""

    def test_missing_allowed_returns_sorted_missing_ids(self) -> None:
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
        ]
        predictions = [_prediction("s3", 0.9), _prediction("s1", 0.1)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, ["s2"])

    def test_no_missing_returns_empty_list(self) -> None:
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, [])

    def test_unknown_prediction_still_raises(self) -> None:
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("ghost", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("unknown prediction sample ids: ghost", str(ctx.exception))
        # Missing (s1) must NOT be reported as an issue in partial mode.
        self.assertNotIn("missing prediction sample ids", str(ctx.exception))

    def test_duplicate_prediction_still_raises_in_partial_mode(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.9), _prediction("s1", 0.1)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("duplicate prediction sample ids: s1", str(ctx.exception))

    def test_all_missing_returns_all_ids_sorted(self) -> None:
        samples = [_sample("b", unsafe=True), _sample("a", unsafe=False)]
        result = validate_binary_prediction_set_partial(samples, [])
        self.assertEqual(result, ["a", "b"])


class ComputeRequiresFullAlignmentTest(unittest.TestCase):
    """compute_binary_metrics uses the strict validator internally."""

    def test_missing_prediction_raises_even_though_partial_exists(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.9)]
        with self.assertRaises(ValueError):
            compute_binary_metrics(samples, predictions)


if __name__ == "__main__":
    unittest.main()
