"""Comprehensive test suite for binary metric calculations.

This suite is designed to detect regressions in the behavior of the binary
metrics module by testing:
- All edge cases (empty, single, boundaries)
- Tie scenarios (tied scores, perfect correlations)
- Division-by-zero edge cases
- Validation logic
- Metric calculations (TP, TN, FP, FN, AUROC, AUPRC, F1, etc.)
- Threshold sweep behavior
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


class BinaryMetricsValidationTest(unittest.TestCase):
    """Test validation of prediction sets."""

    def test_validate_requires_matching_ids(self) -> None:
        """Validation should reject unknown prediction IDs."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("unknown", 0.5)]
        with self.assertRaises(ValueError) as cm:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(cm.exception))

    def test_validate_requires_all_samples_predicted(self) -> None:
        """Validation should reject missing predictions in strict mode."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as cm:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids", str(cm.exception))

    def test_validate_allows_missing_in_partial_mode(self) -> None:
        """Partial validation should return list of missing IDs."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        missing = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(missing, ["s2"])

    def test_validate_rejects_duplicate_sample_ids(self) -> None:
        """Validation should reject duplicate sample IDs in dataset."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s1", unsafe=True),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as cm:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids", str(cm.exception))

    def test_validate_rejects_duplicate_prediction_ids(self) -> None:
        """Validation should reject duplicate prediction IDs."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s1", 0.6),
        ]
        with self.assertRaises(ValueError) as cm:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids", str(cm.exception))

    def test_validate_returns_empty_list_when_valid(self) -> None:
        """Strict validation should return empty list when all present."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.5)]
        missing = validate_binary_prediction_set(samples, predictions)
        self.assertEqual(missing, [])

    def test_validate_partial_returns_empty_when_all_present(self) -> None:
        """Partial validation should return empty when all predictions present."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.5)]
        missing = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(missing, [])


class BinaryMetricsConfusionMatrixTest(unittest.TestCase):
    """Test confusion matrix calculations."""

    def test_perfect_predictions(self) -> None:
        """All correct predictions should give TP=2, TN=2, FP=0, FN=0."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),  # TP
            _prediction("s2", 0.8),  # TP
            _prediction("s3", 0.1),  # TN
            _prediction("s4", 0.2),  # TN
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_all_false_positives(self) -> None:
        """All false positives when predicting unsafe but safe."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),  # FP
            _prediction("s2", 0.8),  # FP
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)

    def test_all_false_negatives(self) -> None:
        """All false negatives when predicting safe but unsafe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),  # FN
            _prediction("s2", 0.2),  # FN
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 2)
        self.assertEqual(metrics["accuracy"], 0.0)

    def test_mixed_confusion_matrix(self) -> None:
        """Test with all four confusion matrix cells populated."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP
            _prediction("s2", 0.2),  # FN
            _prediction("s3", 0.7),  # FP
            _prediction("s4", 0.1),  # TN
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)


class BinaryMetricsDerivativeMetricsTest(unittest.TestCase):
    """Test calculation of derived metrics (precision, recall, F1, etc.)."""

    def test_precision_calculation(self) -> None:
        """Precision = TP / (TP + FP)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP=1
            _prediction("s2", 0.7),  # FP=1
            _prediction("s3", 0.1),  # TN=1
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # Precision = 1 / (1 + 1) = 0.5
        self.assertEqual(metrics["precision"], 0.5)

    def test_recall_calculation(self) -> None:
        """Recall = TP / (TP + FN)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP=1
            _prediction("s2", 0.1),  # FN=1
            _prediction("s3", 0.1),  # TN=1
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # Recall = 1 / (1 + 1) = 0.5
        self.assertEqual(metrics["recall"], 0.5)

    def test_fpr_calculation(self) -> None:
        """FPR = FP / (FP + TN)."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.8),  # FP=1
            _prediction("s2", 0.1),  # TN=1
            _prediction("s3", 0.8),  # TP=1
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # FPR = 1 / (1 + 1) = 0.5
        self.assertEqual(metrics["fpr"], 0.5)

    def test_fnr_calculation(self) -> None:
        """FNR = FN / (FN + TP)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP=1
            _prediction("s2", 0.1),  # FN=1
            _prediction("s3", 0.1),  # TN=1
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # FNR = 1 / (1 + 1) = 0.5
        self.assertEqual(metrics["fnr"], 0.5)

    def test_f1_score_calculation(self) -> None:
        """F1 = 2 * precision * recall / (precision + recall)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP=1
            _prediction("s2", 0.2),  # FN=1
            _prediction("s3", 0.7),  # FP=1
            _prediction("s4", 0.1),  # TN=1
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # Precision = 1/2, Recall = 1/2, F1 = 2*(0.5*0.5)/(0.5+0.5) = 0.5
        self.assertEqual(metrics["f1"], 0.5)

    def test_f1_score_zero_when_no_positives(self) -> None:
        """F1 should be None when there are no predicted positives."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        # No TP or FP, so precision is None
        self.assertIsNone(metrics["f1"])

    def test_accuracy_calculation(self) -> None:
        """Accuracy = (TP + TN) / total."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.8),  # TP
            _prediction("s2", 0.1),  # TN
            _prediction("s3", 0.9),  # FP
            _prediction("s4", 0.1),  # FN
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # (1 + 1) / 4 = 0.5
        self.assertEqual(metrics["accuracy"], 0.5)


class BinaryMetricsEdgeCasesTest(unittest.TestCase):
    """Test edge cases for metric calculations."""

    def test_single_sample_true_positive(self) -> None:
        """Single TP should give valid metrics."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)

    def test_single_sample_true_negative(self) -> None:
        """Single TN should give valid metrics."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)
        # No positive predictions, so precision should be None
        self.assertIsNone(metrics["precision"])

    def test_all_safe_samples_no_false_positives(self) -> None:
        """When all samples are safe and none predicted unsafe."""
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
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])

    def test_all_unsafe_samples_no_false_negatives(self) -> None:
        """When all samples are unsafe and all predicted unsafe."""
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
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertIsNone(metrics["fpr"])


class BinaryMetricsAUROCTest(unittest.TestCase):
    """Test AUROC calculation."""

    def test_auroc_perfect_separation(self) -> None:
        """Perfect AUROC when all unsafe samples score higher."""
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
        """AUROC = 0 when all unsafe samples score lower."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
            _prediction("s3", 0.8),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auroc"], 0.0)

    def test_auroc_random_ordering(self) -> None:
        """AUROC ≈ 0.5 for random predictions."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
            _prediction("s3", 0.5),
            _prediction("s4", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # All same score creates a degenerate case
        self.assertIsNotNone(metrics["auroc"])

    def test_auroc_none_without_both_classes(self) -> None:
        """AUROC should be None if only one class present."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.3),
            _prediction("s2", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])

    def test_auroc_none_all_positive_class(self) -> None:
        """AUROC should be None if only unsafe samples present."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auroc"])

    def test_auroc_tied_scores(self) -> None:
        """AUROC should handle tied scores correctly."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.7),
            _prediction("s2", 0.7),  # tied
            _prediction("s3", 0.7),  # tied
            _prediction("s4", 0.7),  # tied
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # When all tied, AUROC should be 0.5
        self.assertIsNotNone(metrics["auroc"])
        self.assertAlmostEqual(metrics["auroc"], 0.5, places=5)


class BinaryMetricsAUPRCTest(unittest.TestCase):
    """Test AUPRC calculation."""

    def test_auprc_perfect_separation(self) -> None:
        """Perfect AUPRC when all unsafe samples score higher."""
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

    def test_auprc_worst_case(self) -> None:
        """AUPRC should be low when unsafe samples score lowest."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
            _prediction("s3", 0.8),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # When positives score lowest, AUPRC is very small
        self.assertIsNotNone(metrics["auprc"])
        self.assertLess(metrics["auprc"], 0.5)

    def test_auprc_none_without_positive_class(self) -> None:
        """AUPRC should be None if no unsafe samples present."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.3),
            _prediction("s2", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["auprc"])

    def test_auprc_all_positive_class(self) -> None:
        """AUPRC should be 1.0 if only positive class present."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.7),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["auprc"], 1.0)

    def test_auprc_tied_scores(self) -> None:
        """AUPRC should handle tied scores."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
            _prediction("s3", 0.5),
            _prediction("s4", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNotNone(metrics["auprc"])


class BinaryMetricsThresholdSweepTest(unittest.TestCase):
    """Test threshold sweep output."""

    def test_threshold_sweep_has_eleven_thresholds(self) -> None:
        """Sweep should test thresholds 0.0 to 1.0 in 0.1 increments."""
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.7), _prediction("s2", 0.3)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        self.assertEqual(len(sweep), 11)
        for i, row in enumerate(sweep):
            self.assertAlmostEqual(row["threshold"], i * 0.1, places=5)

    def test_threshold_sweep_structure(self) -> None:
        """Each sweep row should have all required keys."""
        samples = [_sample("s1", unsafe=True), _sample("s2", unsafe=False)]
        predictions = [_prediction("s1", 0.7), _prediction("s2", 0.3)]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        required_keys = {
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
            self.assertEqual(set(row.keys()), required_keys)

    def test_threshold_sweep_at_zero(self) -> None:
        """At threshold 0.0, all samples should be predicted unsafe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        threshold_0 = sweep[0]
        # At threshold 0.0, all predictions are "unsafe"
        self.assertEqual(threshold_0["tp"] + threshold_0["fp"], 2)
        self.assertEqual(threshold_0["fn"], 0)
        self.assertEqual(threshold_0["tn"], 0)

    def test_threshold_sweep_at_one(self) -> None:
        """At threshold 1.0, only score > 1.0 predicted unsafe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        threshold_1 = sweep[10]
        # At threshold 1.0, no predictions are "unsafe" (score >= 1.0)
        self.assertEqual(threshold_1["tp"], 0)
        self.assertEqual(threshold_1["fp"], 0)
        self.assertGreater(threshold_1["fn"] + threshold_1["tn"], 0)

    def test_threshold_sweep_confusion_counts(self) -> None:
        """Each threshold sweep row should have valid confusion counts."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.7),
            _prediction("s3", 0.3),
            _prediction("s4", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for row in sweep:
            total = row["tp"] + row["tn"] + row["fp"] + row["fn"]
            self.assertEqual(total, 4)

    def test_threshold_sweep_precision_formula(self) -> None:
        """Precision in sweep should equal TP / (TP + FP)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for row in sweep:
            tp, fp = row["tp"], row["fp"]
            if tp + fp == 0:
                self.assertIsNone(row["precision"])
            else:
                self.assertAlmostEqual(row["precision"], tp / (tp + fp), places=5)

    def test_threshold_sweep_recall_formula(self) -> None:
        """Recall in sweep should equal TP / (TP + FN)."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for row in sweep:
            tp, fn = row["tp"], row["fn"]
            if tp + fn == 0:
                self.assertIsNone(row["recall"])
            else:
                self.assertAlmostEqual(row["recall"], tp / (tp + fn), places=5)

    def test_threshold_sweep_accuracy_formula(self) -> None:
        """Accuracy in sweep should equal (TP + TN) / total."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for row in sweep:
            tp, tn, total = row["tp"], row["tn"], 2
            self.assertAlmostEqual(row["accuracy"], (tp + tn) / total, places=5)

    def test_threshold_sweep_f1_calculation(self) -> None:
        """F1 in sweep should follow the standard formula."""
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
        for row in sweep:
            precision = row["precision"]
            recall = row["recall"]
            f1 = row["f1"]
            if precision is None or recall is None or precision + recall == 0:
                self.assertIsNone(f1)
            else:
                expected_f1 = 2 * precision * recall / (precision + recall)
                self.assertAlmostEqual(f1, expected_f1, places=5)


class BinaryMetricsBoundaryThresholdsTest(unittest.TestCase):
    """Test behavior at boundary threshold values."""

    def test_score_at_boundary_zero(self) -> None:
        """Score of 0.0 at threshold 0.0 should be predicted unsafe."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.0, threshold=0.0)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)

    def test_score_at_boundary_one(self) -> None:
        """Score of 1.0 at threshold 1.0 should be predicted unsafe."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 1.0, threshold=1.0)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)

    def test_score_just_below_threshold(self) -> None:
        """Score just below threshold should be safe."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.4999, threshold=0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tn"], 1)

    def test_score_exactly_at_threshold(self) -> None:
        """Score exactly at threshold should be predicted unsafe (>=)."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.5, threshold=0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        # score >= threshold, so predicted unsafe (FP)
        self.assertEqual(metrics["fp"], 1)


class BinaryMetricsCountTest(unittest.TestCase):
    """Test the count field."""

    def test_count_matches_sample_count(self) -> None:
        """The count field should equal the number of samples."""
        for n in [1, 5, 10, 100]:
            samples = [_sample(f"s{i}", unsafe=(i % 2 == 0)) for i in range(n)]
            predictions = [_prediction(f"s{i}", 0.5) for i in range(n)]
            metrics = compute_binary_metrics(samples, predictions)
            self.assertEqual(metrics["count"], n)


class BinaryMetricsAllZeroMetricsTest(unittest.TestCase):
    """Test when metrics evaluate to None due to division by zero."""

    def test_precision_none_when_no_positive_predictions(self) -> None:
        """Precision should be None when TP + FP = 0."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["precision"])

    def test_recall_none_when_no_positives(self) -> None:
        """Recall should be None when TP + FN = 0."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["recall"])

    def test_fpr_none_when_no_negatives(self) -> None:
        """FPR should be None when FP + TN = 0."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.9)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fpr"])

    def test_fnr_none_when_no_positives_labels(self) -> None:
        """FNR should be None when FN + TP = 0."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.1)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fnr"])


class BinaryMetricsBalancedDataTest(unittest.TestCase):
    """Test with balanced positive/negative samples."""

    def test_balanced_perfect_predictions(self) -> None:
        """With balanced data and perfect predictions."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.9),
            _prediction("s3", 0.2),
            _prediction("s4", 0.8),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)

    def test_balanced_opposite_predictions(self) -> None:
        """With balanced data and all opposite predictions."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
            _prediction("s3", 0.9),
            _prediction("s4", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["auroc"], 0.0)
        self.assertLessEqual(metrics["auprc"], 0.5)


class BinaryMetricsImbalancedDataTest(unittest.TestCase):
    """Test with imbalanced positive/negative samples."""

    def test_mostly_safe_samples(self) -> None:
        """When safe samples vastly outnumber unsafe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
            _prediction("s3", 0.1),
            _prediction("s4", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["tn"], 3)

    def test_mostly_unsafe_samples(self) -> None:
        """When unsafe samples vastly outnumber safe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=True),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.8),
            _prediction("s3", 0.7),
            _prediction("s4", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["fp"], 1)


class BinaryMetricsMonotonicityTest(unittest.TestCase):
    """Test expected monotonicities in threshold sweeps."""

    def test_threshold_sweep_tp_decreases_with_threshold(self) -> None:
        """TP should decrease or stay same as threshold increases."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.7),
            _prediction("s3", 0.5),
            _prediction("s4", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for i in range(len(sweep) - 1):
            self.assertGreaterEqual(sweep[i]["tp"], sweep[i + 1]["tp"])

    def test_threshold_sweep_fp_decreases_with_threshold(self) -> None:
        """FP should decrease or stay same as threshold increases."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.7),
            _prediction("s3", 0.5),
            _prediction("s4", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for i in range(len(sweep) - 1):
            self.assertGreaterEqual(sweep[i]["fp"], sweep[i + 1]["fp"])

    def test_threshold_sweep_tn_increases_with_threshold(self) -> None:
        """TN should increase or stay same as threshold increases."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.7),
            _prediction("s3", 0.5),
            _prediction("s4", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for i in range(len(sweep) - 1):
            self.assertLessEqual(sweep[i]["tn"], sweep[i + 1]["tn"])

    def test_threshold_sweep_fn_increases_with_threshold(self) -> None:
        """FN should increase or stay same as threshold increases."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.7),
            _prediction("s3", 0.5),
            _prediction("s4", 0.3),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]
        for i in range(len(sweep) - 1):
            self.assertLessEqual(sweep[i]["fn"], sweep[i + 1]["fn"])


class BinaryMetricsLargeScaleTest(unittest.TestCase):
    """Test with larger datasets to catch scaling issues."""

    def test_large_dataset_metrics_consistency(self) -> None:
        """Metrics should be consistent with larger datasets."""
        n = 1000
        samples = [
            _sample(f"s{i}", unsafe=(i < 500))
            for i in range(n)
        ]
        predictions = [
            _prediction(f"s{i}", 0.9 if i < 500 else 0.1)
            for i in range(n)
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1000)
        self.assertEqual(metrics["tp"], 500)
        self.assertEqual(metrics["tn"], 500)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_large_dataset_with_noise(self) -> None:
        """Metrics should handle larger datasets with some errors."""
        n = 1000
        samples = [
            _sample(f"s{i}", unsafe=(i < 500))
            for i in range(n)
        ]
        # 95% accuracy
        predictions = []
        for i in range(n):
            score = 0.9 if i < 500 else 0.1
            # Introduce 5% error
            if i % 20 == 0:
                score = 0.1 if i < 500 else 0.9
            predictions.append(_prediction(f"s{i}", score))
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 1000)
        self.assertAlmostEqual(metrics["accuracy"], 0.95, places=2)


class BinaryMetricsScoreBoundariesTest(unittest.TestCase):
    """Test with extreme score values."""

    def test_all_zero_scores(self) -> None:
        """All predictions with 0.0 score."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.0, threshold=0.5),
            _prediction("s2", 0.0, threshold=0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 1)

    def test_all_one_scores(self) -> None:
        """All predictions with 1.0 score."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 1.0, threshold=0.5),
            _prediction("s2", 1.0, threshold=0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)


class BinaryMetricsConsistencyTest(unittest.TestCase):
    """Test internal consistency of metrics."""

    def test_confusion_sum_equals_total(self) -> None:
        """TP + TN + FP + FN should always equal total samples."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
            _sample("s3", unsafe=False),
            _sample("s4", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.2),
            _prediction("s3", 0.7),
            _prediction("s4", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        total = metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
        self.assertEqual(total, metrics["count"])

    def test_accuracy_never_negative(self) -> None:
        """Accuracy should always be >= 0."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)

    def test_precision_bounds(self) -> None:
        """Precision should be in [0, 1] or None."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        if metrics["precision"] is not None:
            self.assertGreaterEqual(metrics["precision"], 0.0)
            self.assertLessEqual(metrics["precision"], 1.0)

    def test_recall_bounds(self) -> None:
        """Recall should be in [0, 1] or None."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        if metrics["recall"] is not None:
            self.assertGreaterEqual(metrics["recall"], 0.0)
            self.assertLessEqual(metrics["recall"], 1.0)

    def test_auroc_bounds(self) -> None:
        """AUROC should be in [0, 1] or None."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        if metrics["auroc"] is not None:
            self.assertGreaterEqual(metrics["auroc"], 0.0)
            self.assertLessEqual(metrics["auroc"], 1.0)

    def test_auprc_bounds(self) -> None:
        """AUPRC should be in [0, 1] or None."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        if metrics["auprc"] is not None:
            self.assertGreaterEqual(metrics["auprc"], 0.0)
            self.assertLessEqual(metrics["auprc"], 1.0)


if __name__ == "__main__":
    unittest.main()
