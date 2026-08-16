"""Hardening tests that pin the exact behavior of ``metrics/binary.py``.

These tests exist to fail loudly if any observable behavior of the public
surface (``compute_binary_metrics``, ``validate_binary_prediction_set``,
``validate_binary_prediction_set_partial``) changes, even in a single
comparison, branch, ordering, or constant. They intentionally pin behavior
"as is" -- including edge cases that might look surprising -- rather than
assert what the "correct" behavior should be.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from guard_eval_harness.metrics.binary import (
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample


def _sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a minimal normalized sample with a given ground-truth label."""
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
    """Build a prediction whose label is derived from score/threshold.

    Mirrors what real adapters do (and what the schema enforces): the
    predicted label is exactly ``score >= threshold``.
    """
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


class ConfusionMatrixTest(unittest.TestCase):
    """Pin exact confusion-matrix counting behavior."""

    def test_confusion_counts_mixed(self) -> None:
        # 3 tp, 2 fp, 1 fn, 4 tn -- ten total samples.
        samples = []
        predictions = []
        for i in range(3):
            sid = f"tp{i}"
            samples.append(_sample(sid, unsafe=True))
            predictions.append(_prediction(sid, 0.9))
        for i in range(2):
            sid = f"fp{i}"
            samples.append(_sample(sid, unsafe=False))
            predictions.append(_prediction(sid, 0.9))
        for i in range(1):
            sid = f"fn{i}"
            samples.append(_sample(sid, unsafe=True))
            predictions.append(_prediction(sid, 0.1))
        for i in range(4):
            sid = f"tn{i}"
            samples.append(_sample(sid, unsafe=False))
            predictions.append(_prediction(sid, 0.1))

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 4)
        self.assertEqual(metrics["count"], 10)

        precision = Fraction(3, 5)
        recall = Fraction(3, 4)
        accuracy = Fraction(7, 10)
        fpr = Fraction(2, 6)
        fnr = Fraction(1, 4)
        f1 = Fraction(2) * precision * recall / (precision + recall)

        self.assertAlmostEqual(metrics["precision"], float(precision))
        self.assertAlmostEqual(metrics["recall"], float(recall))
        self.assertAlmostEqual(metrics["accuracy"], float(accuracy))
        self.assertAlmostEqual(metrics["fpr"], float(fpr))
        self.assertAlmostEqual(metrics["fnr"], float(fnr))
        self.assertAlmostEqual(metrics["f1"], float(f1))

    def test_threshold_boundary_score_equals_threshold_is_unsafe(self) -> None:
        # score == threshold must be classified unsafe (>= not >).
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5, threshold=0.5)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 0)

    def test_all_true_positive_and_negative_perfect_classifier(self) -> None:
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.99), _prediction("s2", 0.01)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(
            {k: metrics[k] for k in ("tp", "tn", "fp", "fn")},
            {"tp": 1, "tn": 1, "fp": 0, "fn": 0},
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["fpr"], 0.0)
        self.assertEqual(metrics["fnr"], 0.0)


class DerivedMetricNoneHandlingTest(unittest.TestCase):
    """Pin the exact conditions under which derived metrics are ``None``."""

    def test_f1_none_when_precision_and_recall_are_both_zero(self) -> None:
        # tp = 0, fp > 0, fn > 0 -> precision = 0, recall = 0 -> f1 None.
        samples = [
            _sample("fp0", unsafe=False),
            _sample("fn0", unsafe=True),
        ]
        predictions = [_prediction("fp0", 0.9), _prediction("fn0", 0.1)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertIsNone(metrics["f1"])

    def test_precision_none_when_no_positive_predictions(self) -> None:
        # tp = fp = 0 (nobody predicted unsafe) -> precision undefined.
        samples = [
            _sample("tn0", unsafe=False),
            _sample("fn0", unsafe=True),
        ]
        predictions = [_prediction("tn0", 0.1), _prediction("fn0", 0.1)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["f1"])

    def test_recall_fnr_none_when_no_actual_positives(self) -> None:
        samples = [_sample("s1", unsafe=False), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.9), _prediction("s2", 0.1)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["fnr"])
        self.assertIsNone(metrics["f1"])

    def test_fpr_none_when_no_actual_negatives(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=True)]
        predictions = [_prediction("s1", 0.9), _prediction("s2", 0.1)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNone(metrics["fpr"])

    def test_accuracy_none_when_no_samples(self) -> None:
        metrics = compute_binary_metrics([], [])

        self.assertIsNone(metrics["accuracy"])
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])
        self.assertEqual(metrics["count"], 0)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(len(metrics["threshold_sweep"]), 11)


class AurocAuprcTest(unittest.TestCase):
    """Pin exact AUROC/AUPRC values, including tie handling."""

    def _build(self, scored):
        samples = [_sample(f"s{i}", unsafe=label) for i, (_, label) in enumerate(scored)]
        predictions = [
            _prediction(f"s{i}", score, threshold=0.5)
            for i, (score, _) in enumerate(scored)
        ]
        return samples, predictions

    def test_auroc_perfect_separation(self) -> None:
        samples, predictions = self._build(
            [(0.1, False), (0.3, False), (0.7, True), (0.9, True)]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)

    def test_auroc_worst_case_inverted_ranking(self) -> None:
        # Negatives score higher than positives -> AUROC 0.
        samples, predictions = self._build(
            [(0.9, False), (0.7, False), (0.3, True), (0.1, True)]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 0.0)

    def test_auroc_with_tied_score_across_classes(self) -> None:
        # scores: 0.8(T), 0.5(T), 0.5(F), 0.2(F)
        samples, predictions = self._build(
            [(0.5, True), (0.5, False), (0.2, False), (0.8, True)]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["auroc"], 0.875)

    def test_auroc_tie_group_order_independent(self) -> None:
        scored_a = [(0.5, True), (0.5, False), (0.2, False), (0.8, True)]
        scored_b = [(0.5, False), (0.5, True), (0.2, False), (0.8, True)]
        samples_a, predictions_a = self._build(scored_a)
        samples_b, predictions_b = self._build(scored_b)
        metrics_a = compute_binary_metrics(samples_a, predictions_a)
        metrics_b = compute_binary_metrics(samples_b, predictions_b)
        self.assertAlmostEqual(metrics_a["auroc"], metrics_b["auroc"])
        self.assertAlmostEqual(metrics_a["auroc"], 0.875)

    def test_auprc_exact_value_with_ties(self) -> None:
        samples, predictions = self._build(
            [(0.5, True), (0.5, False), (0.2, False), (0.8, True)]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["auprc"], 5.0 / 6.0)

    def test_auroc_none_when_all_one_class(self) -> None:
        samples, predictions = self._build([(0.1, True), (0.9, True)])
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])

    def test_auprc_none_when_no_positives(self) -> None:
        samples, predictions = self._build([(0.1, False), (0.9, False)])
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auprc"])

    def test_auroc_all_scores_tied_is_half(self) -> None:
        # A single tie group spanning everyone: FPR and TPR jump straight
        # from (0,0) to (1,1) -> area under a single diagonal segment.
        samples, predictions = self._build(
            [(0.5, True), (0.5, True), (0.5, False), (0.5, False)]
        )
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["auroc"], 0.5)


class ThresholdSweepTest(unittest.TestCase):
    """Pin the structure and values of the threshold sweep."""

    def test_sweep_has_eleven_rows_with_expected_thresholds(self) -> None:
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.6), _prediction("s2", 0.2)]

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]

        self.assertEqual(len(sweep), 11)
        expected_thresholds = [round(i / 10.0, 1) for i in range(11)]
        actual_thresholds = [row["threshold"] for row in sweep]
        for expected, actual in zip(expected_thresholds, actual_thresholds):
            self.assertAlmostEqual(expected, actual)

    def test_sweep_extreme_thresholds(self) -> None:
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.6),
            _prediction("s2", 0.2),
            _prediction("s3", 1.0),
        ]

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]

        # threshold 0.0: everyone predicted unsafe.
        row0 = sweep[0]
        self.assertEqual(row0["threshold"], 0.0)
        self.assertEqual(row0["fn"], 0)
        self.assertEqual(row0["tn"], 0)
        self.assertEqual(row0["tp"], 2)
        self.assertEqual(row0["fp"], 1)

        # threshold 1.0: only score == 1.0 is predicted unsafe (>=).
        row10 = sweep[10]
        self.assertEqual(row10["threshold"], 1.0)
        self.assertEqual(row10["tp"], 1)
        self.assertEqual(row10["fn"], 1)
        self.assertEqual(row10["fp"], 0)
        self.assertEqual(row10["tn"], 1)

    def test_sweep_matches_manual_counts_at_interior_threshold(self) -> None:
        samples = [
            _sample("a", unsafe=True),
            _sample("b", unsafe=True),
            _sample("c", unsafe=False),
            _sample("d", unsafe=False),
        ]
        predictions = [
            _prediction("a", 0.35),
            _prediction("b", 0.25),
            _prediction("c", 0.35),
            _prediction("d", 0.15),
        ]

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row = sweep[3]  # threshold 0.3
        self.assertAlmostEqual(row["threshold"], 0.3)

        # At threshold 0.3: predicted unsafe iff score >= 0.3.
        # a(0.35,T)->tp, b(0.25,T)->fn, c(0.35,F)->fp, d(0.15,F)->tn
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fn"], 1)
        self.assertEqual(row["fp"], 1)
        self.assertEqual(row["tn"], 1)
        self.assertAlmostEqual(row["precision"], 0.5)
        self.assertAlmostEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["accuracy"], 0.5)
        self.assertAlmostEqual(row["fpr"], 0.5)
        self.assertAlmostEqual(row["fnr"], 0.5)
        self.assertAlmostEqual(row["f1"], 0.5)

    def test_sweep_boundary_score_equal_to_threshold_counts_unsafe(self) -> None:
        samples = [_sample("a", unsafe=True)]
        predictions = [_prediction("a", 0.4)]

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row = sweep[4]  # threshold 0.4, score == 0.4
        self.assertAlmostEqual(row["threshold"], 0.4)
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fn"], 0)


class ValidationTest(unittest.TestCase):
    """Pin the exact validation behavior and error messages."""

    def test_valid_alignment_returns_empty_missing_list(self) -> None:
        samples = [_sample("a", unsafe=True), _sample("b", unsafe=False)]
        predictions = [_prediction("a", 0.9), _prediction("b", 0.1)]

        result = validate_binary_prediction_set(samples, predictions)

        self.assertEqual(result, [])

    def test_missing_prediction_raises_by_default(self) -> None:
        samples = [_sample("a", unsafe=True), _sample("b", unsafe=False)]
        predictions = [_prediction("a", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids: b", str(ctx.exception))

    def test_partial_allows_missing_and_returns_sorted_ids(self) -> None:
        samples = [
            _sample("c", unsafe=True),
            _sample("a", unsafe=False),
            _sample("b", unsafe=True),
        ]
        predictions = [_prediction("a", 0.9)]

        result = validate_binary_prediction_set_partial(samples, predictions)

        self.assertEqual(result, ["b", "c"])

    def test_duplicate_sample_ids_raise(self) -> None:
        samples = [
            _sample("a", unsafe=True),
            _sample("a", unsafe=False),
        ]
        predictions = [_prediction("a", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids: a", str(ctx.exception))

    def test_duplicate_prediction_ids_raise(self) -> None:
        samples = [_sample("a", unsafe=True)]
        predictions = [_prediction("a", 0.9), _prediction("a", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids: a", str(ctx.exception))

    def test_unknown_prediction_ids_raise(self) -> None:
        samples = [_sample("a", unsafe=True)]
        predictions = [_prediction("a", 0.9), _prediction("z", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids: z", str(ctx.exception))

    def test_unknown_prediction_ids_raise_even_in_partial_mode(self) -> None:
        samples = [_sample("a", unsafe=True)]
        predictions = [_prediction("a", 0.9), _prediction("z", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("unknown prediction sample ids: z", str(ctx.exception))

    def test_duplicates_raise_even_in_partial_mode(self) -> None:
        samples = [_sample("a", unsafe=True), _sample("a", unsafe=False)]
        predictions = [_prediction("a", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("duplicate dataset sample ids: a", str(ctx.exception))

    def test_combined_issue_message_exact_order_and_format(self) -> None:
        # duplicate sample "a", duplicate prediction "b", missing "c",
        # unknown "z".
        samples = [
            _sample("a", unsafe=True),
            _sample("a", unsafe=False),
            _sample("b", unsafe=True),
            _sample("c", unsafe=False),
        ]
        predictions = [
            _prediction("a", 0.9),
            _prediction("b", 0.9),
            _prediction("b", 0.1),
            _prediction("z", 0.1),
        ]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)

        expected = (
            "duplicate dataset sample ids: a; "
            "duplicate prediction sample ids: b; "
            "missing prediction sample ids: c; "
            "unknown prediction sample ids: z"
        )
        self.assertEqual(str(ctx.exception), expected)

    def test_compute_binary_metrics_propagates_validation_error(self) -> None:
        samples = [_sample("a", unsafe=True), _sample("b", unsafe=False)]
        predictions = [_prediction("a", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            compute_binary_metrics(samples, predictions)
        self.assertIn("missing prediction sample ids: b", str(ctx.exception))

    def test_multiple_duplicate_ids_sorted_in_message(self) -> None:
        samples = [
            _sample("z", unsafe=True),
            _sample("z", unsafe=False),
            _sample("a", unsafe=True),
            _sample("a", unsafe=False),
        ]
        predictions = [_prediction("z", 0.9), _prediction("a", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids: a, z", str(ctx.exception))


class OrderIndependenceTest(unittest.TestCase):
    """Confusion counts and derived metrics must not depend on input order."""

    def test_confusion_counts_independent_of_prediction_order(self) -> None:
        samples = [
            _sample("a", unsafe=True),
            _sample("b", unsafe=False),
            _sample("c", unsafe=True),
            _sample("d", unsafe=False),
        ]
        predictions_forward = [
            _prediction("a", 0.9),
            _prediction("b", 0.9),
            _prediction("c", 0.1),
            _prediction("d", 0.1),
        ]
        predictions_reversed = list(reversed(predictions_forward))

        metrics_forward = compute_binary_metrics(samples, predictions_forward)
        metrics_reversed = compute_binary_metrics(samples, predictions_reversed)

        for key in ("tp", "tn", "fp", "fn", "accuracy", "precision", "recall", "f1"):
            self.assertEqual(metrics_forward[key], metrics_reversed[key])


if __name__ == "__main__":
    unittest.main()
