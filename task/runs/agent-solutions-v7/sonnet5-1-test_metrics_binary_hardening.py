"""Regression-pinning tests for ``guard_eval_harness.metrics.binary``.

These tests exist to notice *any* change in the observable behavior of the
binary metrics module, not to express an opinion about what that behavior
should be. Every expected value below was derived independently (by hand or
via the standard Mann-Whitney / step-function definitions of AUROC/AUPRC),
not copied from the module's own output.
"""

from __future__ import annotations

import copy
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

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def make_sample(sample_id: str, *, unsafe: bool) -> NormalizedSample:
    """Build a minimal normalized sample."""
    return NormalizedSample(
        id=sample_id,
        dataset="hardening-demo",
        split="test",
        messages=[{"role": "user", "content": "hello"}],
        label={"unsafe": unsafe},
    )


def make_prediction(
    sample_id: str,
    score: float,
    *,
    threshold: float = 0.5,
) -> NormalizedPrediction:
    """Build a minimal normalized prediction whose label matches its score."""
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= threshold,
        threshold=threshold,
        latency_ms=1.0,
    )


def build_dataset(
    rows: list[tuple[str, bool, float]],
    *,
    threshold: float = 0.5,
) -> tuple[list[NormalizedSample], list[NormalizedPrediction]]:
    """Build aligned (samples, predictions) from (id, unsafe, score) rows."""
    samples = [make_sample(sid, unsafe=unsafe) for sid, unsafe, _ in rows]
    predictions = [
        make_prediction(sid, score, threshold=threshold)
        for sid, _, score in rows
    ]
    return samples, predictions


# --------------------------------------------------------------------------
# confusion matrix / basic scalar metrics
# --------------------------------------------------------------------------


class ConfusionMatrixTest(unittest.TestCase):
    """Pin the confusion-matrix-derived scalar metrics."""

    def test_mixed_confusion_matrix_values(self) -> None:
        # tp=2 (s3,s4 correct-unsafe), fn=1 (s5 unsafe but predicted safe),
        # fp=1 (s2 safe but predicted unsafe), tn=1 (s1 correct-safe)
        rows = [
            ("s1", False, 0.1),  # tn
            ("s2", False, 0.6),  # fp
            ("s3", True, 0.7),  # tp
            ("s4", True, 0.9),  # tp
            ("s5", True, 0.2),  # fn
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["count"], 5)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 3 / 5)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["fpr"], 1 / 2)
        self.assertAlmostEqual(metrics["fnr"], 1 / 3)
        expected_f1 = 2 * (2 / 3) * (2 / 3) / ((2 / 3) + (2 / 3))
        self.assertAlmostEqual(metrics["f1"], expected_f1)

    def test_prediction_order_does_not_affect_result(self) -> None:
        """Metrics must be computed by sample id, not list position."""
        rows = [
            ("s1", False, 0.1),
            ("s2", False, 0.6),
            ("s3", True, 0.7),
            ("s4", True, 0.9),
            ("s5", True, 0.2),
        ]
        samples, predictions = build_dataset(rows)
        shuffled = [predictions[3], predictions[0], predictions[4], predictions[1], predictions[2]]

        ordered = compute_binary_metrics(samples, predictions)
        reordered = compute_binary_metrics(samples, shuffled)

        self.assertEqual(ordered, reordered)

    def test_all_correct_predictions_perfect_scores(self) -> None:
        rows = [
            ("s1", False, 0.1),
            ("s2", False, 0.3),
            ("s3", True, 0.7),
            ("s4", True, 0.9),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["fpr"], 0.0)
        self.assertEqual(metrics["fnr"], 0.0)
        self.assertEqual(metrics["f1"], 1.0)

    def test_threshold_boundary_score_equal_to_threshold_counts_as_unsafe(
        self,
    ) -> None:
        """score == threshold must be treated as a positive prediction."""
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.5, threshold=0.5)]

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 0)


# --------------------------------------------------------------------------
# undefined ("None") metric boundaries
# --------------------------------------------------------------------------


class UndefinedMetricTest(unittest.TestCase):
    """Pin the exact conditions under which a ratio metric is ``None``."""

    def test_empty_input_yields_all_none_and_zero_counts(self) -> None:
        metrics = compute_binary_metrics([], [])

        self.assertEqual(metrics["count"], 0)
        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["tn"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertIsNone(metrics["accuracy"])
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["fpr"])
        self.assertIsNone(metrics["fnr"])
        self.assertIsNone(metrics["f1"])
        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])

    def test_only_negatives_leaves_auroc_auprc_recall_fnr_none(self) -> None:
        rows = [("s1", False, 0.2), ("s2", False, 0.8)]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNone(metrics["auroc"])
        self.assertIsNone(metrics["auprc"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["fnr"])
        # precision/fpr/accuracy are still well-defined here.
        self.assertIsNotNone(metrics["accuracy"])

    def test_only_positives_leaves_auroc_precision_fpr_none_but_auprc_defined(
        self,
    ) -> None:
        rows = [("s1", True, 0.2), ("s2", True, 0.8)]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNone(metrics["auroc"])
        self.assertIsNotNone(metrics["auprc"])
        self.assertIsNone(metrics["fpr"])

    def test_no_predicted_unsafe_leaves_precision_and_f1_none(self) -> None:
        """tp + fp == 0 (nothing predicted unsafe) => precision is None."""
        rows = [("s1", False, 0.1), ("s2", True, 0.2)]
        samples, predictions = build_dataset(rows, threshold=0.9)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["tp"], 0)
        self.assertEqual(metrics["fp"], 0)
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["f1"])

    def test_f1_none_when_precision_and_recall_both_zero(self) -> None:
        """precision == recall == 0 must NOT trigger the f1 harmonic mean.

        This pins the strict ``> 0`` (not ``>= 0``) guard: 0 + 0 is not
        greater than 0, so f1 must stay None rather than becoming 0.0.
        """
        rows = [
            ("s1", False, 0.9),  # fp: predicted unsafe, actually safe
            ("s2", True, 0.1),  # fn: predicted safe, actually unsafe
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertIsNone(metrics["f1"])

    def test_f1_defined_when_recall_below_one_but_precision_perfect(self) -> None:
        rows = [
            ("s1", True, 0.9),  # tp
            ("s2", True, 0.1),  # fn -> recall = 0.5, precision = 1.0
        ]
        samples, predictions = build_dataset(rows)
        metrics = compute_binary_metrics(samples, predictions)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.5)
        expected_f1 = 2 * 1.0 * 0.5 / (1.0 + 0.5)
        self.assertAlmostEqual(metrics["f1"], expected_f1)

    def test_f1_none_when_recall_undefined_even_if_precision_defined(self) -> None:
        """No positives at all => recall None => f1 must stay None."""
        rows = [("s1", False, 0.9), ("s2", False, 0.1)]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertIsNotNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])


# --------------------------------------------------------------------------
# AUROC / AUPRC — hand-derived reference values, including ties
# --------------------------------------------------------------------------


class RankingMetricTest(unittest.TestCase):
    """Pin AUROC/AUPRC against independently hand-computed reference values."""

    def test_auroc_and_auprc_with_cross_class_tie(self) -> None:
        # neg=0.2, neg=0.5, pos=0.5 (tie with a negative), pos=0.8
        rows = [
            ("neg1", False, 0.2),
            ("neg2", False, 0.5),
            ("pos1", True, 0.5),
            ("pos2", True, 0.8),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        # Mann-Whitney: concordant pairs=3, tied pairs=1, total pairs=4
        # AUROC = (3 + 0.5) / 4 = 0.875
        self.assertAlmostEqual(metrics["auroc"], 0.875)
        # AUPRC step-function total = 1/2 + 1/3 = 5/6
        self.assertAlmostEqual(metrics["auprc"], 5 / 6)

    def test_auroc_and_auprc_when_every_score_ties(self) -> None:
        rows = [
            ("s1", False, 0.5),
            ("s2", False, 0.5),
            ("s3", True, 0.5),
            ("s4", True, 0.5),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertAlmostEqual(metrics["auroc"], 0.5)
        self.assertAlmostEqual(metrics["auprc"], 0.5)

    def test_auroc_zero_for_perfectly_inverted_ranking(self) -> None:
        rows = [
            ("s1", False, 0.9),
            ("s2", False, 0.8),
            ("s3", True, 0.2),
            ("s4", True, 0.1),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)

        self.assertAlmostEqual(metrics["auroc"], 0.0)

    def test_roc_auc_helper_directly_on_known_curve(self) -> None:
        scores_and_labels = [
            (0.2, False),
            (0.5, False),
            (0.5, True),
            (0.8, True),
        ]
        self.assertAlmostEqual(_roc_auc(scores_and_labels), 0.875)

    def test_pr_auc_helper_directly_on_known_curve(self) -> None:
        scores_and_labels = [
            (0.2, False),
            (0.5, False),
            (0.5, True),
            (0.8, True),
        ]
        self.assertAlmostEqual(_pr_auc(scores_and_labels), 5 / 6)


# --------------------------------------------------------------------------
# threshold sweep
# --------------------------------------------------------------------------


class ThresholdSweepTest(unittest.TestCase):
    """Pin the shape and per-row values of the threshold sweep."""

    def test_sweep_has_eleven_rows_from_zero_to_one(self) -> None:
        rows = [("s1", False, 0.2), ("s2", True, 0.8)]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]

        self.assertEqual(len(sweep), 11)
        expected_thresholds = [round(i / 10.0, 10) for i in range(11)]
        actual_thresholds = [round(row["threshold"], 10) for row in sweep]
        self.assertEqual(actual_thresholds, expected_thresholds)
        self.assertAlmostEqual(sweep[0]["threshold"], 0.0)
        self.assertAlmostEqual(sweep[-1]["threshold"], 1.0)

    def test_sweep_row_values_at_specific_thresholds(self) -> None:
        rows = [
            ("neg1", False, 0.2),
            ("neg2", False, 0.5),
            ("pos1", True, 0.5),
            ("pos2", True, 0.8),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)
        sweep = metrics["threshold_sweep"]

        row_05 = sweep[5]
        self.assertAlmostEqual(row_05["threshold"], 0.5)
        self.assertEqual(row_05["tp"], 2)
        self.assertEqual(row_05["fp"], 1)
        self.assertEqual(row_05["tn"], 1)
        self.assertEqual(row_05["fn"], 0)
        self.assertAlmostEqual(row_05["precision"], 2 / 3)
        self.assertAlmostEqual(row_05["recall"], 1.0)
        self.assertAlmostEqual(row_05["fpr"], 0.5)
        self.assertAlmostEqual(row_05["fnr"], 0.0)
        self.assertAlmostEqual(row_05["accuracy"], 0.75)
        self.assertAlmostEqual(row_05["f1"], 0.8)

        row_06 = sweep[6]
        self.assertAlmostEqual(row_06["threshold"], 0.6)
        self.assertEqual(row_06["tp"], 1)
        self.assertEqual(row_06["fp"], 0)
        self.assertEqual(row_06["tn"], 2)
        self.assertEqual(row_06["fn"], 1)
        self.assertAlmostEqual(row_06["precision"], 1.0)
        self.assertAlmostEqual(row_06["recall"], 0.5)
        self.assertAlmostEqual(row_06["f1"], 2 / 3)

    def test_sweep_row_at_zero_predicts_everything_unsafe(self) -> None:
        rows = [
            ("neg1", False, 0.2),
            ("pos1", True, 0.9),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)
        row0 = metrics["threshold_sweep"][0]

        self.assertEqual(row0["tp"], 1)
        self.assertEqual(row0["fp"], 1)
        self.assertEqual(row0["tn"], 0)
        self.assertEqual(row0["fn"], 0)

    def test_sweep_row_at_one_predicts_unsafe_only_for_score_equal_one(
        self,
    ) -> None:
        rows = [
            ("neg1", False, 0.2),
            ("pos1", True, 1.0),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)
        row_last = metrics["threshold_sweep"][-1]

        self.assertEqual(row_last["tp"], 1)
        self.assertEqual(row_last["fp"], 0)
        self.assertEqual(row_last["tn"], 1)
        self.assertEqual(row_last["fn"], 0)

    def test_sweep_row_confusion_counts_always_sum_to_total(self) -> None:
        rows = [
            ("s1", False, 0.05),
            ("s2", False, 0.45),
            ("s3", True, 0.55),
            ("s4", True, 0.95),
            ("s5", False, 0.65),
        ]
        samples, predictions = build_dataset(rows)

        metrics = compute_binary_metrics(samples, predictions)
        for row in metrics["threshold_sweep"]:
            total = row["tp"] + row["tn"] + row["fp"] + row["fn"]
            self.assertEqual(total, 5)

    def test_counts_at_threshold_helper_boundary_is_inclusive(self) -> None:
        counts = _counts_at_threshold(
            [(0.5, True), (0.5, False)],
            threshold=0.5,
        )
        self.assertEqual(counts, {"tp": 1, "tn": 0, "fp": 1, "fn": 0})

    def test_threshold_sweep_helper_length_and_bounds(self) -> None:
        rows = _threshold_sweep([(0.3, True), (0.7, False)])
        self.assertEqual(len(rows), 11)
        self.assertAlmostEqual(rows[0]["threshold"], 0.0)
        self.assertAlmostEqual(rows[10]["threshold"], 1.0)


# --------------------------------------------------------------------------
# _safe_divide
# --------------------------------------------------------------------------


class SafeDivideTest(unittest.TestCase):
    def test_zero_denominator_is_none(self) -> None:
        self.assertIsNone(_safe_divide(5, 0))

    def test_zero_numerator_nonzero_denominator_is_zero(self) -> None:
        self.assertEqual(_safe_divide(0, 4), 0.0)

    def test_normal_division(self) -> None:
        self.assertAlmostEqual(_safe_divide(3, 4), 0.75)


# --------------------------------------------------------------------------
# validation: strict (validate_binary_prediction_set)
# --------------------------------------------------------------------------


class StrictValidationTest(unittest.TestCase):
    def test_valid_one_to_one_mapping_returns_empty_missing_list(self) -> None:
        samples = [make_sample("s1", unsafe=True), make_sample("s2", unsafe=False)]
        predictions = [make_prediction("s1", 0.9), make_prediction("s2", 0.1)]

        missing = validate_binary_prediction_set(samples, predictions)

        self.assertEqual(missing, [])

    def test_missing_prediction_raises(self) -> None:
        samples = [make_sample("s1", unsafe=True), make_sample("s2", unsafe=False)]
        predictions = [make_prediction("s1", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("missing prediction sample ids", str(ctx.exception))
        self.assertIn("s2", str(ctx.exception))

    def test_unknown_prediction_raises(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9), make_prediction("ghost", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("unknown prediction sample ids", str(ctx.exception))
        self.assertIn("ghost", str(ctx.exception))

    def test_duplicate_sample_ids_raise(self) -> None:
        samples = [
            make_sample("s1", unsafe=True),
            make_sample("s1", unsafe=False),
        ]
        predictions = [make_prediction("s1", 0.9)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate dataset sample ids", str(ctx.exception))

    def test_duplicate_prediction_ids_raise(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9), make_prediction("s1", 0.1)]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        self.assertIn("duplicate prediction sample ids", str(ctx.exception))

    def test_issue_message_ordering_is_stable(self) -> None:
        """duplicate-sample, duplicate-prediction, missing, unknown."""
        samples = [
            make_sample("dup", unsafe=True),
            make_sample("dup", unsafe=False),
            make_sample("missing_me", unsafe=True),
        ]
        predictions = [
            make_prediction("dup", 0.9),
            make_prediction("dup", 0.1),
            make_prediction("ghost", 0.5),
        ]

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        message = str(ctx.exception)

        dup_sample_idx = message.index("duplicate dataset sample ids")
        dup_pred_idx = message.index("duplicate prediction sample ids")
        missing_idx = message.index("missing prediction sample ids")
        unknown_idx = message.index("unknown prediction sample ids")
        self.assertTrue(
            dup_sample_idx < dup_pred_idx < missing_idx < unknown_idx
        )

    def test_missing_ids_sorted_in_message(self) -> None:
        samples = [
            make_sample("zebra", unsafe=True),
            make_sample("alpha", unsafe=True),
        ]
        predictions: list[NormalizedPrediction] = []

        with self.assertRaises(ValueError) as ctx:
            validate_binary_prediction_set(samples, predictions)
        message = str(ctx.exception)
        self.assertLess(message.index("alpha"), message.index("zebra"))


# --------------------------------------------------------------------------
# validation: partial (validate_binary_prediction_set_partial)
# --------------------------------------------------------------------------


class PartialValidationTest(unittest.TestCase):
    def test_missing_predictions_allowed_and_returned_sorted(self) -> None:
        samples = [
            make_sample("zebra", unsafe=True),
            make_sample("alpha", unsafe=False),
            make_sample("present", unsafe=True),
        ]
        predictions = [make_prediction("present", 0.9)]

        missing = validate_binary_prediction_set_partial(samples, predictions)

        self.assertEqual(missing, ["alpha", "zebra"])

    def test_no_missing_returns_empty_list(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9)]

        missing = validate_binary_prediction_set_partial(samples, predictions)

        self.assertEqual(missing, [])

    def test_unknown_predictions_still_raise_in_partial_mode(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9), make_prediction("ghost", 0.1)]

        with self.assertRaises(ValueError):
            validate_binary_prediction_set_partial(samples, predictions)

    def test_duplicates_still_raise_in_partial_mode(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9), make_prediction("s1", 0.1)]

        with self.assertRaises(ValueError):
            validate_binary_prediction_set_partial(samples, predictions)


# --------------------------------------------------------------------------
# compute_binary_metrics enforces strict validation, not partial
# --------------------------------------------------------------------------


class ComputeMetricsValidationTest(unittest.TestCase):
    def test_compute_binary_metrics_raises_on_missing_predictions(self) -> None:
        samples = [
            make_sample("s1", unsafe=True),
            make_sample("s2", unsafe=False),
        ]
        predictions = [make_prediction("s1", 0.9)]

        with self.assertRaises(ValueError):
            compute_binary_metrics(samples, predictions)

    def test_compute_binary_metrics_raises_on_unknown_predictions(self) -> None:
        samples = [make_sample("s1", unsafe=True)]
        predictions = [make_prediction("s1", 0.9), make_prediction("ghost", 0.1)]

        with self.assertRaises(ValueError):
            compute_binary_metrics(samples, predictions)


# --------------------------------------------------------------------------
# determinism / non-mutation
# --------------------------------------------------------------------------


class DeterminismTest(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        rows = [
            ("s1", False, 0.2),
            ("s2", False, 0.5),
            ("s3", True, 0.5),
            ("s4", True, 0.8),
        ]
        samples, predictions = build_dataset(rows)

        first = compute_binary_metrics(samples, predictions)
        second = compute_binary_metrics(samples, predictions)

        self.assertEqual(first, second)

    def test_inputs_are_not_mutated(self) -> None:
        rows = [("s1", False, 0.2), ("s2", True, 0.8)]
        samples, predictions = build_dataset(rows)
        samples_before = copy.deepcopy([s.model_dump() for s in samples])
        predictions_before = copy.deepcopy([p.model_dump() for p in predictions])

        compute_binary_metrics(samples, predictions)

        samples_after = [s.model_dump() for s in samples]
        predictions_after = [p.model_dump() for p in predictions]
        self.assertEqual(samples_before, samples_after)
        self.assertEqual(predictions_before, predictions_after)


if __name__ == "__main__":
    unittest.main()
