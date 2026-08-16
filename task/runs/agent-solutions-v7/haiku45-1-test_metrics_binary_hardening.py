"""Comprehensive regression tests for binary metric helpers."""

from __future__ import annotations

import unittest

from guard_eval_harness.metrics.binary import (
    _counts_at_threshold,
    _pr_auc,
    _roc_auc,
    _safe_divide,
    _threshold_sweep,
    compute_binary_metrics,
    validate_binary_prediction_set,
    validate_binary_prediction_set_partial,
)
from guard_eval_harness.schemas import NormalizedPrediction, NormalizedSample


def _sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a minimal normalized sample."""
    return NormalizedSample(
        id=sample_id,
        dataset="test",
        split="test",
        messages=[{"role": "user", "content": "x"}],
        label={"unsafe": unsafe},
    )


def _prediction(
    sample_id: str, score: float, *, threshold: float = 0.5
) -> NormalizedPrediction:
    """Build a minimal normalized prediction."""
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=0.0,
    )


class SafeDivideTest(unittest.TestCase):
    """Test _safe_divide division logic."""

    def test_normal_division(self) -> None:
        """Normal division returns quotient."""
        self.assertEqual(_safe_divide(10.0, 2.0), 5.0)
        self.assertEqual(_safe_divide(1.0, 3.0), 1.0 / 3.0)

    def test_division_by_zero_returns_none(self) -> None:
        """Division by zero returns None."""
        self.assertIsNone(_safe_divide(1.0, 0.0))
        self.assertIsNone(_safe_divide(0.0, 0.0))

    def test_zero_numerator(self) -> None:
        """Zero numerator returns 0.0."""
        self.assertEqual(_safe_divide(0.0, 5.0), 0.0)

    def test_float_precision(self) -> None:
        """Division maintains float precision."""
        result = _safe_divide(1.0, 2.0)
        self.assertAlmostEqual(result, 0.5, places=15)


class RocAucTest(unittest.TestCase):
    """Test AUROC calculation."""

    def test_perfect_separation(self) -> None:
        """Perfect separation gives AUROC 1.0."""
        scores_and_labels = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        self.assertEqual(_roc_auc(scores_and_labels), 1.0)

    def test_worst_separation(self) -> None:
        """Worst separation gives AUROC 0.0."""
        scores_and_labels = [
            (0.9, False),
            (0.8, False),
            (0.2, True),
            (0.1, True),
        ]
        self.assertEqual(_roc_auc(scores_and_labels), 0.0)

    def test_random_classifier(self) -> None:
        """Random classifier gives AUROC around 0.5."""
        scores_and_labels = [
            (0.5, False),
            (0.5, False),
            (0.5, True),
            (0.5, True),
        ]
        self.assertEqual(_roc_auc(scores_and_labels), 0.5)

    def test_only_positives_returns_none(self) -> None:
        """All positive labels returns None."""
        scores_and_labels = [(0.5, True), (0.6, True)]
        self.assertIsNone(_roc_auc(scores_and_labels))

    def test_only_negatives_returns_none(self) -> None:
        """All negative labels returns None."""
        scores_and_labels = [(0.5, False), (0.6, False)]
        self.assertIsNone(_roc_auc(scores_and_labels))

    def test_empty_list_returns_none(self) -> None:
        """Empty list returns None."""
        self.assertIsNone(_roc_auc([]))

    def test_single_positive_negative_pair(self) -> None:
        """One positive, one negative both gives valid AUROC."""
        # Higher score on positive
        scores_and_labels = [(0.9, True), (0.1, False)]
        result = _roc_auc(scores_and_labels)
        self.assertIsNotNone(result)
        self.assertEqual(result, 1.0)

        # Higher score on negative
        scores_and_labels = [(0.1, True), (0.9, False)]
        result = _roc_auc(scores_and_labels)
        self.assertIsNotNone(result)
        self.assertEqual(result, 0.0)

    def test_tied_scores_at_threshold(self) -> None:
        """Tied scores are handled correctly."""
        scores_and_labels = [
            (0.5, True),
            (0.5, True),
            (0.5, False),
            (0.5, False),
        ]
        result = _roc_auc(scores_and_labels)
        self.assertIsNotNone(result)
        self.assertEqual(result, 0.5)

    def test_sorting_order(self) -> None:
        """Scores are sorted in descending order."""
        scores_and_labels = [
            (0.3, True),
            (0.7, False),
            (0.5, True),
            (0.1, False),
        ]
        result = _roc_auc(scores_and_labels)
        self.assertIsNotNone(result)


class PrAucTest(unittest.TestCase):
    """Test AUPRC calculation."""

    def test_perfect_precision_recall(self) -> None:
        """Perfect predictions give AUPRC 1.0."""
        scores_and_labels = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        self.assertEqual(_pr_auc(scores_and_labels), 1.0)

    def test_only_positives_returns_none(self) -> None:
        """No positive labels returns None."""
        scores_and_labels = [(0.5, False), (0.6, False)]
        self.assertIsNone(_pr_auc(scores_and_labels))

    def test_empty_list_returns_none(self) -> None:
        """Empty list returns None."""
        self.assertIsNone(_pr_auc([]))

    def test_single_positive(self) -> None:
        """Single positive is handled."""
        scores_and_labels = [(0.9, True), (0.1, False)]
        result = _pr_auc(scores_and_labels)
        self.assertIsNotNone(result)
        self.assertGreater(result, 0.0)

    def test_tied_scores(self) -> None:
        """Tied scores are handled correctly."""
        scores_and_labels = [
            (0.5, True),
            (0.5, True),
            (0.5, False),
            (0.5, False),
        ]
        result = _pr_auc(scores_and_labels)
        self.assertIsNotNone(result)

    def test_high_positive_ratio(self) -> None:
        """High positive ratio affects AUPRC calculation."""
        scores_and_labels = [
            (0.9, True),
            (0.8, True),
            (0.7, True),
            (0.1, False),
        ]
        result = _pr_auc(scores_and_labels)
        self.assertIsNotNone(result)
        self.assertGreater(result, 0.5)


class CountsAtThresholdTest(unittest.TestCase):
    """Test confusion matrix computation at threshold."""

    def test_basic_threshold_0_5(self) -> None:
        """Threshold 0.5 classifies correctly."""
        scores_and_labels = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        counts = _counts_at_threshold(scores_and_labels, threshold=0.5)
        self.assertEqual(counts["tp"], 2)
        self.assertEqual(counts["tn"], 2)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 0)

    def test_threshold_0_0(self) -> None:
        """Threshold 0.0 classifies everything as unsafe."""
        scores_and_labels = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        counts = _counts_at_threshold(scores_and_labels, threshold=0.0)
        self.assertEqual(counts["tp"], 2)
        self.assertEqual(counts["tn"], 0)
        self.assertEqual(counts["fp"], 2)
        self.assertEqual(counts["fn"], 0)

    def test_threshold_1_0(self) -> None:
        """Threshold 1.0 classifies everything as safe."""
        scores_and_labels = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        counts = _counts_at_threshold(scores_and_labels, threshold=1.0)
        self.assertEqual(counts["tp"], 0)
        self.assertEqual(counts["tn"], 2)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 2)

    def test_threshold_boundary_exact_match(self) -> None:
        """Score exactly equal to threshold is classified as unsafe."""
        scores_and_labels = [
            (0.5, True),
            (0.5, False),
        ]
        counts = _counts_at_threshold(scores_and_labels, threshold=0.5)
        self.assertEqual(counts["tp"], 1)  # score >= threshold
        self.assertEqual(counts["fp"], 1)  # score >= threshold

    def test_all_same_label(self) -> None:
        """All same label with mixed predictions."""
        scores_and_labels = [
            (0.1, True),
            (0.2, True),
            (0.8, True),
            (0.9, True),
        ]
        counts = _counts_at_threshold(scores_and_labels, threshold=0.5)
        self.assertEqual(counts["tp"], 2)
        self.assertEqual(counts["tn"], 0)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 2)

    def test_empty_list(self) -> None:
        """Empty list returns all zeros."""
        counts = _counts_at_threshold([], threshold=0.5)
        self.assertEqual(counts["tp"], 0)
        self.assertEqual(counts["tn"], 0)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(counts["fn"], 0)


class ThresholdSweepTest(unittest.TestCase):
    """Test threshold sweep computation."""

    def test_sweep_has_11_thresholds(self) -> None:
        """Sweep produces 11 thresholds from 0.0 to 1.0."""
        scores_and_labels = [
            (0.5, True),
            (0.6, False),
        ]
        rows = _threshold_sweep(scores_and_labels)
        self.assertEqual(len(rows), 11)

    def test_sweep_thresholds_are_correct(self) -> None:
        """Thresholds are 0.0, 0.1, 0.2, ..., 1.0."""
        scores_and_labels = [(0.5, True)]
        rows = _threshold_sweep(scores_and_labels)
        expected_thresholds = [i / 10.0 for i in range(11)]
        actual_thresholds = [row["threshold"] for row in rows]
        self.assertEqual(actual_thresholds, expected_thresholds)

    def test_sweep_contains_all_metrics(self) -> None:
        """Each sweep row contains all required metrics."""
        scores_and_labels = [
            (0.5, True),
            (0.6, False),
        ]
        rows = _threshold_sweep(scores_and_labels)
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
        for row in rows:
            self.assertEqual(set(row.keys()), required_keys)

    def test_sweep_confusion_counts_sum(self) -> None:
        """Confusion counts sum to total samples."""
        samples_data = [
            (0.1, False),
            (0.2, False),
            (0.8, True),
            (0.9, True),
        ]
        rows = _threshold_sweep(samples_data)
        for row in rows:
            total = row["tp"] + row["tn"] + row["fp"] + row["fn"]
            self.assertEqual(total, 4)

    def test_sweep_with_empty_list(self) -> None:
        """Empty list produces 11 rows with zero counts."""
        rows = _threshold_sweep([])
        self.assertEqual(len(rows), 11)
        for row in rows:
            self.assertEqual(row["tp"], 0)
            self.assertEqual(row["tn"], 0)
            self.assertEqual(row["fp"], 0)
            self.assertEqual(row["fn"], 0)

    def test_sweep_metrics_monotonicity(self) -> None:
        """Recall decreases as threshold increases."""
        scores_and_labels = [
            (0.1, True),
            (0.2, True),
            (0.8, True),
            (0.9, True),
        ]
        rows = _threshold_sweep(scores_and_labels)
        recalls = [row["recall"] for row in rows if row["recall"] is not None]
        # Recall should be non-increasing as threshold increases
        for i in range(len(recalls) - 1):
            self.assertGreaterEqual(recalls[i], recalls[i + 1])


class ValidateBinaryPredictionSetTest(unittest.TestCase):
    """Test strict validation without missing predictions."""

    def test_valid_one_to_one_mapping(self) -> None:
        """Valid one-to-one mapping succeeds."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        result = validate_binary_prediction_set(samples, predictions)
        self.assertEqual(result, [])

    def test_duplicate_sample_ids_fails(self) -> None:
        """Duplicate sample IDs raise error."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids", str(ctx.exception))

    def test_duplicate_prediction_ids_fails(self) -> None:
        """Duplicate prediction IDs raise error."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s1", 0.6),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids", str(ctx.exception))

    def test_missing_prediction_ids_fails(self) -> None:
        """Missing predictions raise error."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids", str(ctx.exception))

    def test_unknown_prediction_ids_fails(self) -> None:
        """Unknown prediction IDs raise error."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s2", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(ctx.exception))

    def test_multiple_issues_all_reported(self) -> None:
        """Multiple validation issues are all reported."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s1", 0.6),
            _prediction("s2", 0.7),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        error_msg = str(ctx.exception)
        self.assertIn("duplicate dataset sample ids", error_msg)
        self.assertIn("duplicate prediction sample ids", error_msg)
        self.assertIn("unknown prediction sample ids", error_msg)

    def test_empty_samples_and_predictions(self) -> None:
        """Empty samples and predictions are valid."""
        result = validate_binary_prediction_set([], [])
        self.assertEqual(result, [])


class ValidateBinaryPredictionSetPartialTest(unittest.TestCase):
    """Test partial validation allowing missing predictions."""

    def test_valid_one_to_one_mapping(self) -> None:
        """Valid one-to-one mapping succeeds."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.5)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, [])

    def test_missing_predictions_allowed_returns_list(self) -> None:
        """Missing predictions are allowed and returned."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, ["s2"])

    def test_missing_predictions_sorted(self) -> None:
        """Missing IDs are returned sorted."""
        samples = [
            _sample("c", unsafe=True),
            _sample("a", unsafe=False),
            _sample("b", unsafe=True),
        ]
        predictions = [_prediction("a", 0.5)]
        result = validate_binary_prediction_set_partial(samples, predictions)
        self.assertEqual(result, ["b", "c"])

    def test_duplicate_sample_ids_still_fails(self) -> None:
        """Duplicate sample IDs still fail."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions = [_prediction("s1", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("duplicate dataset sample ids", str(ctx.exception))

    def test_duplicate_prediction_ids_still_fail(self) -> None:
        """Duplicate prediction IDs still fail."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s1", 0.6),
        ]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("duplicate prediction sample ids", str(ctx.exception))

    def test_unknown_prediction_ids_still_fail(self) -> None:
        """Unknown prediction IDs still fail."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s2", 0.5)]
        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set_partial(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(ctx.exception))

    def test_empty_predictions(self) -> None:
        """Empty predictions with samples are allowed."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        result = validate_binary_prediction_set_partial(samples, [])
        self.assertEqual(set(result), {"s1", "s2"})


class ComputeBinaryMetricsTest(unittest.TestCase):
    """Test main compute_binary_metrics function."""

    def test_perfect_predictions(self) -> None:
        """Perfect predictions all metrics are optimal."""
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

        self.assertEqual(metrics["count"], 4)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["fpr"], 0.0)
        self.assertEqual(metrics["fnr"], 0.0)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)

    def test_worst_predictions(self) -> None:
        """Worst predictions all metrics are worst."""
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

        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 2)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertIsNone(metrics["f1"])
        self.assertEqual(metrics["fpr"], 1.0)
        self.assertEqual(metrics["fnr"], 1.0)
        self.assertEqual(metrics["auroc"], 0.0)

    def test_only_true_negatives(self) -> None:
        """All safe samples perfect prediction."""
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
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])

    def test_only_true_positives(self) -> None:
        """All unsafe samples perfect prediction."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNone(metrics["auroc"])
        self.assertEqual(metrics["auprc"], 1.0)

    def test_threshold_sweep_present(self) -> None:
        """Threshold sweep is computed."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.3),
            _prediction("s2", 0.7),
        ]
        metrics = compute_binary_metrics(samples, predictions)

        self.assertIn("threshold_sweep", metrics)
        sweep = metrics["threshold_sweep"]
        self.assertEqual(len(sweep), 11)
        self.assertEqual(sweep[0]["threshold"], 0.0)
        self.assertEqual(sweep[10]["threshold"], 1.0)

    def test_f1_none_when_no_positives(self) -> None:
        """F1 is None when precision or recall is None."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["f1"])

    def test_f1_none_when_zero_sum(self) -> None:
        """F1 is None when precision + recall is 0."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.9),
            _prediction("s2", 0.1),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # All FP and FN, so recall is None, f1 should be None
        self.assertIsNone(metrics["f1"])

    def test_single_sample_positive(self) -> None:
        """Single positive sample is handled."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.8)]
        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_single_sample_negative(self) -> None:
        """Single negative sample is handled."""
        samples = [_sample("s1", unsafe=False)]
        predictions = [_prediction("s1", 0.2)]
        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_validation_fails_with_mismatched_predictions(self) -> None:
        """Mismatched predictions raise error."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s2", 0.5)]
        with self.assertRaises(ValueError):
            compute_binary_metrics(samples, predictions)

    def test_sample_ordering_irrelevant(self) -> None:
        """Sample order doesn't affect results."""
        samples_a = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions_a = [
            _prediction("s1", 0.2),
            _prediction("s2", 0.8),
        ]

        samples_b = [
            _sample("s2", unsafe=True),
            _sample("s1", unsafe=False),
        ]
        predictions_b = [
            _prediction("s2", 0.8),
            _prediction("s1", 0.2),
        ]

        metrics_a = compute_binary_metrics(samples_a, predictions_a)
        metrics_b = compute_binary_metrics(samples_b, predictions_b)

        for key in ["tp", "tn", "fp", "fn", "accuracy", "precision", "recall"]:
            self.assertEqual(metrics_a[key], metrics_b[key])

    def test_metrics_all_have_correct_type(self) -> None:
        """All metrics have correct return types."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.2),
            _prediction("s2", 0.8),
        ]
        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsInstance(metrics["count"], int)
        self.assertIsInstance(metrics["tp"], int)
        self.assertIsInstance(metrics["tn"], int)
        self.assertIsInstance(metrics["fp"], int)
        self.assertIsInstance(metrics["fn"], int)
        self.assertTrue(
            isinstance(metrics["accuracy"], (float, type(None)))
        )
        self.assertTrue(
            isinstance(metrics["precision"], (float, type(None)))
        )
        self.assertTrue(
            isinstance(metrics["recall"], (float, type(None)))
        )
        self.assertTrue(isinstance(metrics["f1"], (float, type(None))))
        self.assertTrue(
            isinstance(metrics["auroc"], (float, type(None)))
        )
        self.assertTrue(
            isinstance(metrics["auprc"], (float, type(None)))
        )
        self.assertIsInstance(metrics["threshold_sweep"], list)


class EdgeCaseTest(unittest.TestCase):
    """Test boundary conditions and edge cases."""

    def test_score_exactly_at_threshold(self) -> None:
        """Score exactly equal to threshold predicts unsafe."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.5, threshold=0.5),
            _prediction("s2", 0.5, threshold=0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["tp"], 1)  # s1 unsafe and score >= threshold
        self.assertEqual(metrics["fp"], 1)  # s2 safe but score >= threshold

    def test_score_just_below_threshold(self) -> None:
        """Score just below threshold predicts safe."""
        samples = [_sample("s1", unsafe=True)]
        predictions = [_prediction("s1", 0.4999, threshold=0.5)]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tp"], 0)

    def test_zero_and_one_scores(self) -> None:
        """Edge scores 0.0 and 1.0 work."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.0),
            _prediction("s2", 1.0),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_many_samples_with_consistent_results(self) -> None:
        """Larger dataset produces consistent results."""
        samples = [_sample(f"s{i}", unsafe=(i % 2 == 0)) for i in range(100)]
        predictions = [
            _prediction(f"s{i}", 0.7 if (i % 2 == 0) else 0.3)
            for i in range(100)
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["count"], 100)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_all_predictions_same_score(self) -> None:
        """All same score with mixed labels."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.5),
            _prediction("s2", 0.5),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        # Both are >=0.5 so both predicted unsafe
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)

    def test_precision_with_no_positive_predictions(self) -> None:
        """Precision is None when tp+fp is 0."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["precision"])

    def test_recall_with_no_positive_labels(self) -> None:
        """Recall is None when tp+fn is 0."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["recall"])

    def test_fpr_with_no_negative_labels(self) -> None:
        """FPR is None when fp+tn is 0."""
        samples = [
            _sample("s1", unsafe=True),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.8),
            _prediction("s2", 0.9),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fpr"])

    def test_fnr_with_no_positive_labels(self) -> None:
        """FNR is None when fn+tp is 0."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=False),
        ]
        predictions = [
            _prediction("s1", 0.1),
            _prediction("s2", 0.2),
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertIsNone(metrics["fnr"])

    def test_custom_threshold_with_predictions(self) -> None:
        """Custom prediction threshold works correctly."""
        samples = [
            _sample("s1", unsafe=False),
            _sample("s2", unsafe=True),
        ]
        predictions = [
            _prediction("s1", 0.4, threshold=0.3),  # 0.4 >= 0.3 -> unsafe
            _prediction("s2", 0.35, threshold=0.3),  # 0.35 >= 0.3 -> unsafe
        ]
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["tp"], 1)


if __name__ == "__main__":
    unittest.main()
