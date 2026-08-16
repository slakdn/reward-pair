"""Comprehensive regression tests for binary metric calculations.

This test suite is designed to detect regressions in the behavior of
`metrics/binary.py` by thoroughly testing edge cases, boundary conditions,
and all code paths. The tests pin the module's behavior as it is today.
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
        dataset="test-dataset",
        split="test",
        messages=[{"role": "user", "content": "test"}],
        label={"unsafe": unsafe},
    )


def _prediction(
    sample_id: str,
    score: float,
    *,
    threshold: float = 0.5,
) -> NormalizedPrediction:
    """Build a minimal normalized prediction."""
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


class ValidationTestCase(unittest.TestCase):
    """Tests for validate_binary_prediction_set and variants."""

    def test_validate_empty_sequences(self) -> None:
        """Validate that empty sequences pass validation."""
        samples: list[NormalizedSample] = []
        predictions: list[NormalizedPrediction] = []
        result = validate_binary_prediction_set(samples, predictions)
        self.assertEqual(result, [])

    def test_validate_single_sample(self) -> None:
        """Validate a single sample with matching prediction."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.7)]
        result = validate_binary_prediction_set(samples, predictions)
        self.assertEqual(result, [])

    def test_validate_duplicate_sample_ids_raises(self) -> None:
        """Duplicate sample IDs should raise ValueError."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids", str(ctx.exception))

    def test_validate_duplicate_prediction_ids_raises(self) -> None:
        """Duplicate prediction IDs should raise ValueError."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [
            _prediction("s1", 0.3),
            _prediction("s1", 0.7),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids", str(ctx.exception))

    def test_validate_missing_predictions_raises(self) -> None:
        """Missing predictions should raise ValueError."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids", str(ctx.exception))
        self.assertIn("s2", str(ctx.exception))

    def test_validate_unknown_predictions_raises(self) -> None:
        """Unknown prediction IDs should raise ValueError."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.3),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(ctx.exception))
        self.assertIn("s2", str(ctx.exception))

    def test_validate_multiple_errors_reported(self) -> None:
        """Multiple validation errors should be reported together."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s3", 0.5),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        msg = str(ctx.exception)
        self.assertIn("missing prediction sample ids", msg)
        self.assertIn("s2", msg)
        self.assertIn("unknown prediction sample ids", msg)
        self.assertIn("s3", msg)

    def test_partial_validate_allows_missing(self) -> None:
        """Partial validation should allow missing predictions."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, ["s2"])

    def test_partial_validate_forbids_unknown(self) -> None:
        """Partial validation should still forbid unknown prediction IDs."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(ctx.exception))

    def test_partial_validate_empty(self) -> None:
        """Partial validation should work with empty sequences."""
        samples: list[NormalizedSample] = []
        predictions: list[NormalizedPrediction] = []
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, [])


class ConfusionMatrixTestCase(unittest.TestCase):
    """Tests for confusion matrix values and calculations."""

    def test_perfect_classification_all_correct(self) -> None:
        """Perfect classification: all predictions correct."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
            _prediction("s3", 0.8),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["count"], 4)

    def test_all_false_positives(self) -> None:
        """All predictions are false positives."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.8),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 0)

    def test_all_false_negatives(self) -> None:
        """All predictions are false negatives."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 2)

    def test_all_true_negatives(self) -> None:
        """All predictions are true negatives."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)

    def test_all_true_positives(self) -> None:
        """All predictions are true positives."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.8),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)

    def test_mixed_confusion_matrix(self) -> None:
        """Test a mix of TP, TN, FP, FN."""
        samples = [
            _sample("s1", unsafe=True),   # True, predicted unsafe
            _sample("s2", unsafe=True),   # True, predicted safe
            _sample("s3", unsafe=False),  # False, predicted unsafe
            _sample("s4", unsafe=False),  # False, predicted safe
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
            _prediction("s3", 0.6),
            _prediction("s4", 0.4),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tn"], 1)


class MetricCalculationTestCase(unittest.TestCase):
    """Tests for metric calculations (precision, recall, F1, etc.)."""

    def test_precision_zero_positives(self) -> None:
        """Precision should be None when there are no predicted positives."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["precision"])

    def test_precision_calculation(self) -> None:
        """Precision = TP / (TP + FP)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.6),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # TP=1, FP=1, so precision = 1/(1+1) = 0.5
        self.assertEqual(metrics["precision"], 0.5)

    def test_recall_zero_actual_positives(self) -> None:
        """Recall should be None when there are no actual positives."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["recall"])

    def test_recall_calculation(self) -> None:
        """Recall = TP / (TP + FN)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # TP=1, FN=1, so recall = 1/(1+1) = 0.5
        self.assertEqual(metrics["recall"], 0.5)

    def test_fpr_zero_negatives(self) -> None:
        """FPR should be None when there are no actual negatives."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fpr"])

    def test_fpr_calculation(self) -> None:
        """FPR = FP / (FP + TN)."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # FP=1, TN=1, so FPR = 1/(1+1) = 0.5
        self.assertEqual(metrics["fpr"], 0.5)

    def test_fnr_zero_positives(self) -> None:
        """FNR should be None when there are no actual positives."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fnr"])

    def test_fnr_calculation(self) -> None:
        """FNR = FN / (FN + TP)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # FN=1, TP=1, so FNR = 1/(1+1) = 0.5
        self.assertEqual(metrics["fnr"], 0.5)

    def test_accuracy_calculation(self) -> None:
        """Accuracy = (TP + TN) / total."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
            _prediction("s3", 0.6),
            _prediction("s4", 0.4),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # TP=1, TN=1, so accuracy = 2/4 = 0.5
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_f1_when_precision_is_none(self) -> None:
        """F1 should be None when precision is None."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["f1"])

    def test_f1_when_recall_is_none(self) -> None:
        """F1 should be None when recall is None."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["f1"])

    def test_f1_when_both_zero(self) -> None:
        """F1 should be None when both precision and recall are zero."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.3),
            _prediction("s2", 0.7),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # TP=0, so precision=0/1=0, recall=0/1=0, F1 should be None
        self.assertIsNone(metrics["f1"])

    def test_f1_calculation(self) -> None:
        """F1 = 2 * (precision * recall) / (precision + recall)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
            _prediction("s3", 0.6),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # TP=1, FP=1, FN=1
        # precision = 1/2 = 0.5
        # recall = 1/2 = 0.5
        # F1 = 2 * 0.5 * 0.5 / (0.5 + 0.5) = 0.5
        self.assertEqual(metrics["f1"], 0.5)

    def test_accuracy_none_when_no_samples(self) -> None:
        """Accuracy should be None when there are no samples."""
        samples: list[NormalizedSample] = []
        predictions: list[NormalizedPrediction] = []
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["accuracy"])


class AUROCTestCase(unittest.TestCase):
    """Tests for AUROC calculation."""

    def test_auroc_perfect_separation(self) -> None:
        """AUROC should be 1.0 for perfect separation."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
            _prediction("s3", 0.8),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 1.0)

    def test_auroc_worst_case(self) -> None:
        """AUROC should be 0.0 for complete reverse separation."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.8),
            _prediction("s3", 0.2),
            _prediction("s4", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 0.0)

    def test_auroc_random_classifier(self) -> None:
        """AUROC for random classifier should be around 0.5."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
            _prediction("s3", 0.5),
            _prediction("s4", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["auroc"], 0.5, places=5)

    def test_auroc_none_all_negative(self) -> None:
        """AUROC should be None when all labels are negative."""
        samples = [_sample("s1", unsafe=False), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])

    def test_auroc_none_all_positive(self) -> None:
        """AUROC should be None when all labels are positive."""
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=True)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])

    def test_auroc_with_ties(self) -> None:
        """AUROC calculation should handle tied scores correctly."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
            _prediction("s3", 0.5),
            _prediction("s4", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertAlmostEqual(metrics["auroc"], 0.5, places=5)

    def test_auroc_single_positive_single_negative(self) -> None:
        """AUROC with one positive and one negative."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.2),
            _prediction("s2", 0.8),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 1.0)


class AUPRCTestCase(unittest.TestCase):
    """Tests for AUPRC (area under precision-recall curve) calculation."""

    def test_auprc_perfect_separation(self) -> None:
        """AUPRC should be 1.0 for perfect separation."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
            _prediction("s3", 0.8),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auprc"], 1.0)

    def test_auprc_none_without_positives(self) -> None:
        """AUPRC should be None when there are no positive labels."""
        samples = [_sample("s1", unsafe=False), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auprc"])

    def test_auprc_all_positives(self) -> None:
        """AUPRC when all labels are positive."""
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=True)]
        predictions = [_prediction("s1", 0.1), _prediction("s2", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        # When all labels are positive, precision at all points is 1.0
        self.assertEqual(metrics["auprc"], 1.0)

    def test_auprc_with_ties(self) -> None:
        """AUPRC calculation should handle tied scores correctly."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
            _prediction("s3", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # With all tied scores, the behavior depends on calculation order
        self.assertIsNotNone(metrics["auprc"])
        self.assertGreaterEqual(metrics["auprc"], 0.0)
        self.assertLessEqual(metrics["auprc"], 1.0)


class ThresholdSweepTestCase(unittest.TestCase):
    """Tests for threshold sweep generation."""

    def test_threshold_sweep_structure(self) -> None:
        """Threshold sweep should have exactly 11 thresholds."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        self.assertEqual(len(sweep), 11)

    def test_threshold_sweep_thresholds(self) -> None:
        """Threshold sweep should cover 0.0 to 1.0 in 0.1 increments."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        expected_thresholds = [i / 10.0 for i in range(11)]
        actual_thresholds = [row["threshold"] for row in sweep]
        self.assertEqual(actual_thresholds, expected_thresholds)

    def test_threshold_sweep_contains_required_fields(self) -> None:
        """Each threshold sweep row should contain all required fields."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        required_fields = {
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
        }
        for row in sweep:
            self.assertEqual(set(row.keys()), required_fields)

    def test_threshold_sweep_at_zero(self) -> None:
        """At threshold 0.0, all samples should be predicted positive."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_zero = sweep[0]
        # At threshold 0.0, all samples >= 0.0, so all are positive
        self.assertEqual(row_at_zero["tp"], 1)
        self.assertEqual(row_at_zero["fp"], 1)
        self.assertEqual(row_at_zero["tn"], 0)
        self.assertEqual(row_at_zero["fn"], 0)

    def test_threshold_sweep_at_one(self) -> None:
        """At threshold 1.0, only samples with score >= 1.0 are predicted positive."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_one = sweep[-1]
        # At threshold 1.0, only score >= 1.0, so no positives
        self.assertEqual(row_at_one["tp"], 0)
        self.assertEqual(row_at_one["fp"], 0)
        self.assertEqual(row_at_one["tn"], 1)
        self.assertEqual(row_at_one["fn"], 1)

    def test_threshold_sweep_with_exact_threshold_boundary(self) -> None:
        """Score exactly equal to threshold should be predicted positive."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        # At threshold 0.5, score 0.5 >= 0.5 is True
        row_at_05 = sweep[5]
        self.assertEqual(row_at_05["threshold"], 0.5)
        self.assertEqual(row_at_05["tp"], 1)
        self.assertEqual(row_at_05["fp"], 0)

    def test_threshold_sweep_confusion_counts_increase_with_lower_threshold(self) -> None:
        """As threshold decreases, predicted positives should increase or stay same."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        # Count of predicted positives should be non-decreasing as threshold decreases
        for i in range(len(sweep) - 1):
            predicted_pos_at_i = sweep[i]["tp"] + sweep[i]["fp"]
            predicted_pos_at_next = sweep[i + 1]["tp"] + sweep[i + 1]["fp"]
            self.assertGreaterEqual(
                predicted_pos_at_i, predicted_pos_at_next,
                "Predicted positives should decrease as threshold increases"
            )

    def test_threshold_sweep_precision_none_handling(self) -> None:
        """Precision should be None when TP + FP = 0."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_one = sweep[-1]
        # At threshold 1.0, no predicted positives
        self.assertIsNone(row_at_one["precision"])

    def test_threshold_sweep_recall_none_handling(self) -> None:
        """Recall should be None when there are no actual positives."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for row in sweep:
            self.assertIsNone(row["recall"])

    def test_threshold_sweep_f1_none_when_precision_or_recall_none(self) -> None:
        """F1 should be None when precision or recall is None."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_one = sweep[-1]
        # At threshold 1.0, no predicted positives, so precision is None
        self.assertIsNone(row_at_one["f1"])

    def test_threshold_sweep_f1_calculation(self) -> None:
        """F1 should be correctly calculated when both precision and recall exist."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
            _prediction("s3", 0.6),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_05 = sweep[5]
        # At threshold 0.5: TP=1 (s1), FN=1 (s2), FP=1 (s3)
        # precision = 1/2, recall = 1/2, F1 = 0.5
        self.assertEqual(row_at_05["tp"], 1)
        self.assertEqual(row_at_05["fn"], 1)
        self.assertEqual(row_at_05["fp"], 1)
        self.assertEqual(row_at_05["precision"], 0.5)
        self.assertEqual(row_at_05["recall"], 0.5)
        self.assertEqual(row_at_05["f1"], 0.5)


class EdgeCaseTestCase(unittest.TestCase):
    """Tests for edge cases and boundary conditions."""

    def test_single_sample_positive(self) -> None:
        """Test with a single positive sample."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.7)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["auroc"])
        self.assertEqual(metrics["auprc"], 1.0)

    def test_single_sample_negative(self) -> None:
        """Test with a single negative sample."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.3)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])

    def test_score_boundaries_zero(self) -> None:
        """Test with score exactly at 0.0."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.0)]
        metrics = compute_binary_metrics(samples, predictions)
        # At default threshold 0.5, score 0.0 >= 0.5 is False
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tp"], 0)

    def test_score_boundaries_one(self) -> None:
        """Test with score exactly at 1.0."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 1.0)]
        metrics = compute_binary_metrics(samples, predictions)
        # At default threshold 0.5, score 1.0 >= 0.5 is True
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 0)

    def test_very_close_scores_ascending(self) -> None:
        """Test with very close but distinct scores in ascending order."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.4999),
            _prediction("s2", 0.5000),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # At threshold 0.5: s1 < 0.5 (negative), s2 >= 0.5 (positive)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["tp"], 1)

    def test_very_close_scores_descending(self) -> None:
        """Test with very close but distinct scores in descending order."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5001),
            _prediction("s2", 0.5000),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # At threshold 0.5: s1 >= 0.5 (positive), s2 >= 0.5 (positive)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)

    def test_large_dataset_count(self) -> None:
        """Test with a larger dataset."""
        n = 100
        samples = [
            _sample(f"s{i}", unsafe=(i % 2 == 0)) for i in range(n)
        ]
        predictions = [
            _prediction(f"s{i}", i / (n - 1)) for i in range(n)
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], n)
        self.assertIsNotNone(metrics["auroc"])
        self.assertIsNotNone(metrics["auprc"])

    def test_identical_all_predictions(self) -> None:
        """Test when all predictions have identical unsafe_label."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.6),
            _prediction("s2", 0.6),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # Both above 0.5 threshold, so TP=1, FP=1
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)


class MetricsStructureTestCase(unittest.TestCase):
    """Tests for overall structure and type of returned metrics."""

    def test_compute_binary_metrics_returns_dict(self) -> None:
        """compute_binary_metrics should return a dict."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        result = compute_binary_metrics(samples, predictions)
        self.assertIsInstance(result, dict)

    def test_compute_binary_metrics_required_keys(self) -> None:
        """Returned dict should contain all required keys."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        required_keys = {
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
        }
        self.assertEqual(set(metrics.keys()), required_keys)

    def test_confusion_counts_are_integers(self) -> None:
        """Confusion matrix counts should be integers."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsInstance(metrics["tp"], int)
        self.assertIsInstance(metrics["tn"], int)
        self.assertIsInstance(metrics["fp"], int)
        self.assertIsInstance(metrics["fn"], int)
        self.assertIsInstance(metrics["count"], int)

    def test_metrics_are_floats_or_none(self) -> None:
        """Metric values should be float or None."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        for key in ["accuracy", "precision", "recall", "f1", "fpr", "fnr", "auroc", "auprc"]:
            value = metrics[key]
            self.assertTrue(value is None or isinstance(value, float))

    def test_threshold_sweep_is_list_of_dicts(self) -> None:
        """threshold_sweep should be a list of dicts."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsInstance(metrics["threshold_sweep"], list)
        for row in metrics["threshold_sweep"]:
            self.assertIsInstance(row, dict)


class ConsistencyTestCase(unittest.TestCase):
    """Tests to ensure consistency across different calculation paths."""

    def test_metrics_match_threshold_sweep_at_half(self) -> None:
        """Overall metrics should match threshold sweep at 0.5."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        row_at_05 = sweep[5]

        # Confusion counts should match
        self.assertEqual(metrics["tp"], row_at_05["tp"])
        self.assertEqual(metrics["tn"], row_at_05["tn"])
        self.assertEqual(metrics["fp"], row_at_05["fp"])
        self.assertEqual(metrics["fn"], row_at_05["fn"])

        # Derived metrics should match
        self.assertEqual(metrics["accuracy"], row_at_05["accuracy"])
        self.assertEqual(metrics["precision"], row_at_05["precision"])
        self.assertEqual(metrics["recall"], row_at_05["recall"])
        self.assertEqual(metrics["f1"], row_at_05["f1"])
        self.assertEqual(metrics["fpr"], row_at_05["fpr"])
        self.assertEqual(metrics["fnr"], row_at_05["fnr"])

    def test_confusion_matrix_sums_to_total(self) -> None:
        """TP + TN + FP + FN should equal count."""
        samples = [
            _sample(f"s{i}", unsafe=(i % 3 == 0)) for i in range(10)
        ]
        predictions = [
            _prediction(f"s{i}", (i + 1) / 11) for i in range(10)
        ]
        metrics = compute_binary_metrics(samples, predictions)
        total = metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
        self.assertEqual(total, metrics["count"])

    def test_f1_consistent_with_precision_recall(self) -> None:
        """F1 calculation should be consistent with precision and recall."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.6),
            _prediction("s3", 0.4),
            _prediction("s4", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)

        if metrics["f1"] is not None:
            precision = metrics["precision"]
            recall = metrics["recall"]
            if precision is not None and recall is not None:
                expected_f1 = 2 * precision * recall / (precision + recall)
                self.assertAlmostEqual(metrics["f1"], expected_f1, places=10)


if __name__ == "__main__":
    unittest.main()
