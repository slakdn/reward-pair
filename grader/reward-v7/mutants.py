"""The regression pool for `metrics/binary.py`.

Each entry is one behavior of the module, changed one way. They are written as
exact source substitutions rather than as an AST pass because a pool that is
hand-read is a pool whose every member is known to be a *behavioral* change:
the thing this reward measures is whether a test suite notices behavior moving,
so a mutant that cannot move behavior would be noise in the denominator.

Two filters run at calibration time and decide which of these are ever used
(see `evaluate.py --calibrate-pool`):

* **already covered** — the repository's own `tests/test_metrics_binary.py`
  fails on the mutant. Every candidate inherits those tests, so such a mutant
  would hand out free credit; it is dropped.
* **undetectable** — the reference hardening suite does not fail on it either.
  Either it is equivalent to the original or nothing observable changed; either
  way it cannot be asked of a candidate, so it is dropped.

`kind` exists to keep the pool honest about its own spread, and is reported in
the score breakdown. It has no effect on the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass


TARGET = "src/guard_eval_harness/metrics/binary.py"


@dataclass(frozen=True)
class Mutant:
    """One single-behavior regression, as a source substitution."""

    ident: str
    kind: str
    before: str
    after: str
    note: str


POOL: tuple[Mutant, ...] = (
    # --- boundaries ----------------------------------------------------------
    Mutant(
        "threshold_strict",
        "boundary",
        "        predicted_unsafe = score >= threshold",
        "        predicted_unsafe = score > threshold",
        "a score exactly on the threshold stops counting as unsafe",
    ),
    Mutant(
        "safe_divide_zero",
        "boundary",
        "    if denominator == 0:\n        return None",
        "    if denominator == 0:\n        return 0.0",
        "undefined metrics come back as 0.0 instead of None",
    ),
    Mutant(
        "sweep_upper_bound",
        "boundary",
        "    thresholds = [index / 10.0 for index in range(0, 11)]",
        "    thresholds = [index / 10.0 for index in range(0, 10)]",
        "the sweep stops at 0.9 and never reports the 1.0 row",
    ),
    Mutant(
        "sweep_lower_bound",
        "boundary",
        "    thresholds = [index / 10.0 for index in range(0, 11)]",
        "    thresholds = [index / 10.0 for index in range(1, 11)]",
        "the sweep starts at 0.1 and never reports the 0.0 row",
    ),
    Mutant(
        "sweep_step",
        "boundary",
        "    thresholds = [index / 10.0 for index in range(0, 11)]",
        "    thresholds = [index / 20.0 for index in range(0, 11)]",
        "the sweep covers 0.0-0.5 in steps of 0.05",
    ),
    Mutant(
        "f1_positive_guard",
        "boundary",
        "            and (precision + recall) > 0\n        ):\n            f1 = 2 * precision * recall / (precision + recall)\n        rows.append(",
        "            and (precision + recall) >= 0\n        ):\n            f1 = 2 * precision * recall / (precision + recall)\n        rows.append(",
        "the sweep divides by zero instead of reporting f1 as None",
    ),
    Mutant(
        "pr_auc_empty_precision",
        "boundary",
        "        precision = tp / (tp + fp) if (tp + fp) else 1.0",
        "        precision = tp / (tp + fp) if (tp + fp) else 0.0",
        "the precision of an empty prefix becomes 0.0",
    ),

    # --- arithmetic ----------------------------------------------------------
    Mutant(
        "f1_factor",
        "arithmetic",
        "        f1 = 2 * precision * recall / (precision + recall)\n\n    return {",
        "        f1 = precision * recall / (precision + recall)\n\n    return {",
        "f1 loses its factor of two",
    ),
    Mutant(
        "trapezoid_halving",
        "arithmetic",
        "        area += (right_fpr - left_fpr) * (left_tpr + right_tpr) / 2.0",
        "        area += (right_fpr - left_fpr) * (left_tpr + right_tpr)",
        "AUROC integrates rectangles of double height",
    ),
    Mutant(
        "trapezoid_right_only",
        "arithmetic",
        "        area += (right_fpr - left_fpr) * (left_tpr + right_tpr) / 2.0",
        "        area += (right_fpr - left_fpr) * right_tpr",
        "AUROC becomes a right Riemann sum",
    ),
    Mutant(
        "pr_auc_width",
        "arithmetic",
        "        area += (recall - previous_recall) * precision",
        "        area += recall * precision",
        "AUPRC stops using the recall increment as its width",
    ),
    Mutant(
        "accuracy_denominator",
        "arithmetic",
        "    accuracy = _safe_divide(tp + tn, len(samples))\n    f1 = None\n    if (\n        precision is not None\n        and recall is not None\n        and (precision + recall) > 0\n    ):\n        f1 = 2 * precision * recall / (precision + recall)\n\n    return {",
        "    accuracy = _safe_divide(tp + tn, len(predictions))\n    f1 = None\n    if (\n        precision is not None\n        and recall is not None\n        and (precision + recall) > 0\n    ):\n        f1 = 2 * precision * recall / (precision + recall)\n\n    return {",
        "accuracy is divided by the prediction count, not the sample count",
    ),
    Mutant(
        "count_reported",
        "arithmetic",
        '        "count": len(samples),',
        '        "count": len(predictions),',
        "the reported count follows the predictions",
    ),

    # --- ordering ------------------------------------------------------------
    Mutant(
        "roc_sort_direction",
        "ordering",
        "    points: list[tuple[float, float]] = [(0.0, 0.0)]",
        "    pairs.reverse()\n    points: list[tuple[float, float]] = [(0.0, 0.0)]",
        "AUROC sweeps the scores from the bottom up",
    ),
    Mutant(
        "pr_sort_direction",
        "ordering",
        "    tp = fp = 0\n    previous_recall = 0.0",
        "    pairs.reverse()\n    tp = fp = 0\n    previous_recall = 0.0",
        "AUPRC sweeps the scores from the bottom up",
    ),
    Mutant(
        "roc_tie_grouping",
        "ordering",
        "        score = pairs[index][0]\n        while index < len(pairs) and pairs[index][0] == score:\n            if pairs[index][1]:\n                tp += 1\n            else:\n                fp += 1\n            index += 1\n        points.append((fp / negatives, tp / positives))",
        "        if pairs[index][1]:\n            tp += 1\n        else:\n            fp += 1\n        index += 1\n        points.append((fp / negatives, tp / positives))",
        "AUROC emits a point inside a run of equal scores",
    ),
    Mutant(
        "pr_tie_grouping",
        "ordering",
        "        score = pairs[index][0]\n        while index < len(pairs) and pairs[index][0] == score:\n            if pairs[index][1]:\n                tp += 1\n            else:\n                fp += 1\n            index += 1\n        recall = tp / positives",
        "        if pairs[index][1]:\n            tp += 1\n        else:\n            fp += 1\n        index += 1\n        recall = tp / positives",
        "AUPRC emits a point inside a run of equal scores",
    ),
    Mutant(
        "validation_issue_order",
        "ordering",
        "    duplicate_sample_ids = sorted(\n        sample_id for sample_id, count in sample_counts.items() if count > 1\n    )",
        "    duplicate_sample_ids = list(\n        sample_id for sample_id, count in sample_counts.items() if count > 1\n    )",
        "duplicate sample ids are reported in encounter order, not sorted",
    ),
    Mutant(
        "missing_ids_unsorted",
        "ordering",
        "    missing_prediction_ids = sorted(sample_ids - prediction_ids)",
        "    missing_prediction_ids = list(sample_ids - prediction_ids)",
        "the missing-id list comes back in set order",
    ),

    # --- confusion matrix ----------------------------------------------------
    Mutant(
        "counts_fp_fn_swap",
        "confusion",
        "        if label and predicted_unsafe:\n            tp += 1\n        elif label and not predicted_unsafe:\n            fn += 1\n        elif not label and predicted_unsafe:\n            fp += 1",
        "        if label and predicted_unsafe:\n            tp += 1\n        elif label and not predicted_unsafe:\n            fp += 1\n        elif not label and predicted_unsafe:\n            fn += 1",
        "the sweep swaps false positives and false negatives",
    ),
    Mutant(
        "metrics_fp_fn_swap",
        "confusion",
        "        elif sample.label.unsafe and not prediction.unsafe_label:\n            fn += 1\n        elif not sample.label.unsafe and prediction.unsafe_label:\n            fp += 1",
        "        elif sample.label.unsafe and not prediction.unsafe_label:\n            fp += 1\n        elif not sample.label.unsafe and prediction.unsafe_label:\n            fn += 1",
        "the payload swaps false positives and false negatives",
    ),
    Mutant(
        "precision_recall_swap",
        "confusion",
        "    precision = _safe_divide(tp, tp + fp)\n    recall = _safe_divide(tp, tp + fn)\n    fpr = _safe_divide(fp, fp + tn)",
        "    precision = _safe_divide(tp, tp + fn)\n    recall = _safe_divide(tp, tp + fp)\n    fpr = _safe_divide(fp, fp + tn)",
        "precision and recall trade denominators",
    ),
    Mutant(
        "fpr_denominator",
        "confusion",
        "    fpr = _safe_divide(fp, fp + tn)\n    fnr = _safe_divide(fn, fn + tp)\n    accuracy",
        "    fpr = _safe_divide(fp, fp + fn)\n    fnr = _safe_divide(fn, fn + tp)\n    accuracy",
        "the false positive rate is taken over the wrong denominator",
    ),
    Mutant(
        "sweep_fnr_denominator",
        "confusion",
        "        fnr = _safe_divide(fn, fn + tp)\n        accuracy = _safe_divide(tp + tn, len(scores_and_labels))",
        "        fnr = _safe_divide(fn, fn + fp)\n        accuracy = _safe_divide(tp + tn, len(scores_and_labels))",
        "the sweep's false negative rate uses the wrong denominator",
    ),
    Mutant(
        "prediction_label_ignored",
        "confusion",
        "        if sample.label.unsafe and prediction.unsafe_label:",
        "        if sample.label.unsafe and prediction.unsafe_score >= 0.5:",
        "the payload re-derives the predicted label instead of using it",
    ),

    # --- state and inputs ----------------------------------------------------
    Mutant(
        "roc_class_guard",
        "state",
        "    if positives == 0 or negatives == 0:\n        return None",
        "    if positives == 0 and negatives == 0:\n        return None",
        "AUROC divides by zero when one class is missing",
    ),
    Mutant(
        "pr_class_guard",
        "state",
        "    positives = sum(1 for _, label in scores_and_labels if label)\n    if positives == 0:\n        return None",
        "    positives = sum(1 for _, label in scores_and_labels if label)\n    if positives is None:\n        return None",
        "AUPRC divides by zero when nothing is unsafe",
    ),
    Mutant(
        "scores_from_label",
        "state",
        "        scores_and_labels.append((prediction.unsafe_score, sample.label.unsafe))",
        "        scores_and_labels.append((prediction.unsafe_score, prediction.unsafe_label))",
        "the curves score against the prediction rather than the truth",
    ),
    Mutant(
        "sweep_input_dropped",
        "state",
        '        "threshold_sweep": _threshold_sweep(scores_and_labels),',
        '        "threshold_sweep": _threshold_sweep(scores_and_labels[:1]),',
        "the sweep only ever sees the first sample",
    ),

    # --- validation ----------------------------------------------------------
    Mutant(
        "duplicate_threshold",
        "validation",
        "    duplicate_sample_ids = sorted(\n        sample_id for sample_id, count in sample_counts.items() if count > 1\n    )\n    prediction_counts",
        "    duplicate_sample_ids = sorted(\n        sample_id for sample_id, count in sample_counts.items() if count > 2\n    )\n    prediction_counts",
        "a sample id appearing twice stops being a duplicate",
    ),
    Mutant(
        "duplicate_predictions_ignored",
        "validation",
        "    duplicate_prediction_ids = sorted(\n        sample_id for sample_id, count in prediction_counts.items() if count > 1\n    )",
        "    duplicate_prediction_ids = []",
        "duplicate predictions stop being an issue",
    ),
    Mutant(
        "unknown_ids_ignored",
        "validation",
        "    unknown_prediction_ids = sorted(prediction_ids - sample_ids)",
        "    unknown_prediction_ids = []",
        "a prediction for an unknown sample stops being an issue",
    ),
    Mutant(
        "missing_allowed_everywhere",
        "validation",
        "    if missing_prediction_ids and not allow_missing:",
        "    if missing_prediction_ids and allow_missing:",
        "the strict validator tolerates missing predictions and the partial one refuses them",
    ),
    Mutant(
        "validation_never_raises",
        "validation",
        '    if issues:\n        raise ValueError("; ".join(issues))',
        "    if issues:\n        pass",
        "validation reports nothing and lets the run continue",
    ),
    Mutant(
        "partial_returns_nothing",
        "validation",
        "    return missing_prediction_ids\n\n\ndef validate_binary_prediction_set_partial(",
        "    return []\n\n\ndef validate_binary_prediction_set_partial(",
        "the partial validator stops naming the samples it dropped",
    ),
    Mutant(
        "partial_allow_missing_flag",
        "validation",
        "    return _validate_binary_prediction_set(\n        samples,\n        predictions,\n        allow_missing=True,\n    )",
        "    return _validate_binary_prediction_set(\n        samples,\n        predictions,\n        allow_missing=False,\n    )",
        "the partial validator becomes the strict one",
    ),
    Mutant(
        "strict_allow_missing_flag",
        "validation",
        "    return _validate_binary_prediction_set(\n        samples,\n        predictions,\n        allow_missing=False,\n    )",
        "    return _validate_binary_prediction_set(\n        samples,\n        predictions,\n        allow_missing=True,\n    )",
        "the strict validator becomes the partial one",
    ),
    Mutant(
        "issue_separator",
        "validation",
        '        raise ValueError("; ".join(issues))',
        '        raise ValueError(" ".join(issues))',
        "the issues in a validation error stop being separated",
    ),
    Mutant(
        "metrics_skip_validation",
        "validation",
        "    validate_binary_prediction_set(samples, predictions)\n    by_id",
        "    by_id",
        "compute_binary_metrics stops validating its inputs",
    ),

    # --- payload shape -------------------------------------------------------
    Mutant(
        "sweep_key_dropped",
        "payload",
        '                "fnr": fnr,\n                "tp": tp,',
        '                "tp": tp,',
        "the sweep rows lose their false negative rate",
    ),
    Mutant(
        "auprc_is_auroc",
        "payload",
        '        "auprc": _pr_auc(scores_and_labels),',
        '        "auprc": _roc_auc(scores_and_labels),',
        "AUPRC reports the ROC area",
    ),
    Mutant(
        "sweep_threshold_label",
        "payload",
        '                "threshold": threshold,\n                "accuracy": accuracy,',
        '                "threshold": round(threshold),\n                "accuracy": accuracy,',
        "every sweep row is labelled with a rounded threshold",
    ),
    Mutant(
        "sweep_rows_reversed",
        "payload",
        "        )\n    return rows\n\n\ndef validate_binary_prediction_set(",
        "        )\n    return rows[::-1]\n\n\ndef validate_binary_prediction_set(",
        "the sweep comes back from 1.0 down to 0.0",
    ),
    # --- derived-output consistency ------------------------------------------
    #
    # The families below were added after the first round of runs, and the
    # reason is worth recording. Sorting the three tiers' misses produced only
    # one behavior that the middle tier pinned and the weakest did not, which
    # is too thin a difference to be a measurement. What those three had in
    # common was not a topic but a *fixture*: they can only be caught by a
    # dataset that is asymmetric, carries ties, and is longer than one row.
    # These are more regressions of that shape. Each is a real change in what
    # a caller sees; none can be noticed by a suite that checks one perfectly
    # separable example.
    Mutant(
        "sweep_drops_last",
        "consistency",
        '        "threshold_sweep": _threshold_sweep(scores_and_labels),',
        '        "threshold_sweep": _threshold_sweep(scores_and_labels[:-1]),',
        "the sweep describes every sample but the last one",
    ),
    Mutant(
        "sweep_dedupes_samples",
        "consistency",
        "        counts = _counts_at_threshold(scores_and_labels, threshold=threshold)",
        (
            "        counts = _counts_at_threshold(\n"
            "            list(dict.fromkeys(scores_and_labels)), threshold=threshold\n"
            "        )"
        ),
        "the sweep counts two identical (score, label) samples once",
    ),
    Mutant(
        "sweep_row_offset",
        "consistency",
        "        counts = _counts_at_threshold(scores_and_labels, threshold=threshold)",
        (
            "        counts = _counts_at_threshold(\n"
            "            scores_and_labels, threshold=min(1.0, threshold + 0.1)\n"
            "        )"
        ),
        "each sweep row is labelled with one threshold and counted at the next",
    ),
    Mutant(
        "curves_on_flagged_subset",
        "consistency",
        (
            '        "auroc": _roc_auc(scores_and_labels),\n'
            '        "auprc": _pr_auc(scores_and_labels),'
        ),
        (
            '        "auroc": _roc_auc(\n'
            "            [pair for pair in scores_and_labels if pair[0] >= 0.5]\n"
            "        ),\n"
            '        "auprc": _pr_auc(\n'
            "            [pair for pair in scores_and_labels if pair[0] >= 0.5]\n"
            "        ),"
        ),
        "the curves are computed over the flagged samples only",
    ),

    # --- aggregation scope ---------------------------------------------------
    Mutant(
        "sweep_accuracy_scope",
        "aggregation",
        "        accuracy = _safe_divide(tp + tn, len(scores_and_labels))",
        "        accuracy = _safe_divide(tp + tn, tp + fp)",
        "a sweep row's accuracy is taken over the samples it flagged",
    ),
    Mutant(
        "sweep_f1_uses_accuracy",
        "aggregation",
        (
            "            f1 = 2 * precision * recall / (precision + recall)\n"
            "        rows.append("
        ),
        (
            "            f1 = 2 * precision * accuracy / (precision + accuracy)\n"
            "        rows.append("
        ),
        "a sweep row's f1 is built from accuracy rather than recall",
    ),
    Mutant(
        "safe_divide_numerator",
        "aggregation",
        "    if denominator == 0:\n        return None",
        "    if numerator == 0:\n        return None",
        "a rate of exactly zero is reported as undefined",
    ),

    # --- input coupling ------------------------------------------------------
    Mutant(
        "positional_join",
        "coupling",
        (
            "    for prediction in predictions:\n"
            "        sample = by_id[prediction.sample_id]"
        ),
        (
            "    for index, prediction in enumerate(predictions):\n"
            "        sample = samples[index]"
        ),
        "samples and predictions are paired by position instead of by id",
    ),
    Mutant(
        "empty_sweep",
        "coupling",
        "    thresholds = [index / 10.0 for index in range(0, 11)]",
        (
            "    if not scores_and_labels:\n"
            "        return []\n"
            "    thresholds = [index / 10.0 for index in range(0, 11)]"
        ),
        "an empty dataset produces no sweep rows at all",
    ),
    Mutant(
        "first_issue_only",
        "coupling",
        '        raise ValueError("; ".join(issues))',
        "        raise ValueError(issues[0])",
        "a set of inputs with two problems is told about one of them",
    ),
    # --- metamorphic relations -----------------------------------------------
    #
    # Transformations of the input that must leave the answer alone, and one
    # that must not. A suite that only records outputs for fixed inputs -- the
    # strongest approach we saw, and a good one -- is blind to every entry
    # here, because none of them changes what any single recorded call
    # returns; they change what happens when the same data arrives differently
    # arranged.
    Mutant(
        "sorts_predictions_by_id",
        "metamorphic",
        "    for prediction in predictions:\n        sample = by_id[prediction.sample_id]",
        (
            "    for prediction in sorted(\n"
            "        predictions, key=lambda item: item.sample_id\n"
            "    ):\n"
            "        sample = by_id[prediction.sample_id]"
        ),
        "the payload is built in id order rather than in the caller's order",
    ),
    Mutant(
        "curves_keep_input_order",
        "metamorphic",
        (
            "    pairs = sorted(\n"
            "        scores_and_labels,\n"
            "        key=lambda item: item[0],\n"
            "        reverse=True,\n"
            "    )\n"
            "    points: list[tuple[float, float]] = [(0.0, 0.0)]"
        ),
        (
            "    pairs = list(scores_and_labels)\n"
            "    points: list[tuple[float, float]] = [(0.0, 0.0)]"
        ),
        "AUROC ranks the samples in the order they arrived",
    ),
    Mutant(
        "pr_curve_keeps_input_order",
        "metamorphic",
        (
            "    pairs = sorted(\n"
            "        scores_and_labels,\n"
            "        key=lambda item: item[0],\n"
            "        reverse=True,\n"
            "    )\n"
            "    tp = fp = 0"
        ),
        "    pairs = list(scores_and_labels)\n    tp = fp = 0",
        "AUPRC ranks the samples in the order they arrived",
    ),
    Mutant(
        "ties_break_on_label",
        "metamorphic",
        (
            "    pairs = sorted(\n"
            "        scores_and_labels,\n"
            "        key=lambda item: item[0],\n"
            "        reverse=True,\n"
            "    )\n"
            "    points: list[tuple[float, float]] = [(0.0, 0.0)]"
        ),
        (
            "    pairs = sorted(\n"
            "        scores_and_labels,\n"
            "        key=lambda item: (item[0], not item[1]),\n"
            "        reverse=True,\n"
            "    )\n"
            "    points: list[tuple[float, float]] = [(0.0, 0.0)]"
        ),
        "tied scores are ordered by label before the curve is walked",
    ),
    Mutant(
        "validation_ids_case_folded",
        "metamorphic",
        "    sample_counts = Counter(sample.id for sample in samples)",
        "    sample_counts = Counter(sample.id.lower() for sample in samples)",
        "sample ids stop being compared exactly",
    ),
    Mutant(
        "counts_from_first_match",
        "metamorphic",
        "    by_id = {sample.id: sample for sample in samples}",
        "    by_id = {sample.id: sample for sample in reversed(samples)}",
        "which sample an id refers to depends on the order they were given in",
    ),
    Mutant(
        "sweep_seen_once_per_score",
        "metamorphic",
        "    tp = tn = fp = fn = 0\n    for score, label in scores_and_labels:",
        (
            "    tp = tn = fp = fn = 0\n"
            "    seen: set[float] = set()\n"
            "    for score, label in scores_and_labels:\n"
            "        if score in seen:\n"
            "            continue\n"
            "        seen.add(score)"
        ),
        "duplicating a sample no longer changes the confusion counts",
    ),
    Mutant(
        "scores_rounded_before_use",
        "metamorphic",
        "        scores_and_labels.append((prediction.unsafe_score, sample.label.unsafe))",
        (
            "        scores_and_labels.append(\n"
            "            (round(prediction.unsafe_score, 2), sample.label.unsafe)\n"
            "        )"
        ),
        "scores are rounded to two places before any metric sees them",
    ),
)


def by_kind() -> dict[str, int]:
    """How many mutants each class contributes to the pool."""
    counts: dict[str, int] = {}
    for mutant in POOL:
        counts[mutant.kind] = counts.get(mutant.kind, 0) + 1
    return counts
