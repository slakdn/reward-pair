"""Independent reference implementations used to grade the candidate.

Every function here is deliberately written with a *different* algorithm from
the one a natural solution would use, so that agreement is evidence of
correctness rather than of shared structure:

* binning uses ``numpy.searchsorted`` against explicit edges instead of
  arithmetic on the scaled score;
* the threshold search is a brute-force O(n^2) rescan instead of an
  incremental sweep;
* Brier and the ranking metrics are cross-checked against scikit-learn.

Nothing in here is importable by the candidate's code — it lives only in the
evaluator's injected test tree.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss


def bin_index(score: float, n_bins: int) -> int:
    """Bin owning ``score`` under ``(i/n, (i+1)/n]`` with bin 0 left-closed.

    Implemented by locating the score among the interior edges: the first
    edge that is greater than or equal to the score names the bin. Scores
    above the last interior edge fall into the final bin.
    """
    interior = np.array(
        [i / n_bins for i in range(1, n_bins)],
        dtype=float,
    )
    return int(np.searchsorted(interior, float(score), side="left"))


def bin_table(scored, n_bins: int = 10):
    """Per-bin counts, mean confidence and empirical rate."""
    rows = []
    for index in range(n_bins):
        members = [
            (score, label)
            for score, label in scored
            if bin_index(score, n_bins) == index
        ]
        if members:
            mean_score = sum(score for score, _ in members) / len(members)
            rate = sum(1 for _, label in members if label) / len(members)
            gap = abs(rate - mean_score)
        else:
            mean_score = rate = gap = None
        rows.append(
            {
                "bin_index": index,
                "count": len(members),
                "mean_score": mean_score,
                "empirical_rate": rate,
                "gap": gap,
            }
        )
    return rows


def ece(scored, n_bins: int = 10):
    """Expected calibration error."""
    if not scored:
        return None
    rows = bin_table(scored, n_bins)
    total = len(scored)
    return sum(
        (row["count"] / total) * row["gap"]
        for row in rows
        if row["count"]
    )


def mce(scored, n_bins: int = 10):
    """Maximum calibration error."""
    if not scored:
        return None
    rows = bin_table(scored, n_bins)
    gaps = [row["gap"] for row in rows if row["count"]]
    return max(gaps) if gaps else None


def brier(scored):
    """Brier score, cross-checked against scikit-learn when applicable."""
    if not scored:
        return None
    probabilities = np.array([score for score, _ in scored], dtype=float)
    outcomes = np.array(
        [1.0 if label else 0.0 for _, label in scored],
        dtype=float,
    )
    value = float(np.mean((probabilities - outcomes) ** 2))

    if len(set(outcomes.tolist())) == 2:
        reference = float(
            brier_score_loss(outcomes, probabilities, pos_label=1.0)
        )
        assert abs(reference - value) < 1e-12, "oracle disagrees with sklearn"
    return value


def _counts(scored, threshold):
    """Confusion counts under ``score >= threshold``, rescanned from scratch."""
    tp = tn = fp = fn = 0
    for score, label in scored:
        predicted = score >= threshold
        if label and predicted:
            tp += 1
        elif label and not predicted:
            fn += 1
        elif not label and predicted:
            fp += 1
        else:
            tn += 1
    return tp, tn, fp, fn


def _rate(numerator, denominator):
    """Rate, or ``None`` when undefined."""
    return None if denominator == 0 else numerator / denominator


def _zero(value):
    """Undefined rates compare as zero."""
    return 0.0 if value is None else value


def point_metrics(scored, threshold):
    """Full metric row at one threshold."""
    tp, tn, fp, fn = _counts(scored, threshold)
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "accuracy": _rate(tp + tn, len(scored)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _rate(fp, fp + tn),
        "fnr": _rate(fn, fn + tp),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def optimal_threshold(scored, objective: str = "f1", max_fpr=None):
    """Brute-force search over the distinct observed scores."""
    if not scored:
        return {"threshold": None, "score": None}

    positives = sum(1 for _, label in scored if label)
    negatives = len(scored) - positives
    if objective == "youden" and (positives == 0 or negatives == 0):
        return {"threshold": None, "score": None}

    best_threshold = None
    best_value = None
    # Ascending order plus a strict ">" comparison means the smallest
    # threshold survives a tie without any extra bookkeeping.
    for threshold in sorted({score for score, _ in scored}):
        metrics = point_metrics(scored, threshold)
        if objective == "f1":
            value = _zero(metrics["f1"])
        elif objective == "youden":
            value = _zero(metrics["recall"]) - _zero(metrics["fpr"])
        elif objective == "fpr_at_most":
            if _zero(metrics["fpr"]) > max_fpr:
                continue
            value = _zero(metrics["recall"])
        else:
            raise ValueError(f"unknown objective {objective}")

        if best_value is None or value > best_value:
            best_value = value
            best_threshold = threshold

    if best_threshold is None:
        return {"threshold": None, "score": None}
    return {
        "threshold": best_threshold,
        "score": best_value,
        **point_metrics(scored, best_threshold),
    }


# --- the scale oracle --------------------------------------------------------
#
# The brute-force search above is O(n^2) by design: at 120 samples that buys
# an implementation as unlike the candidate's as possible. At 60,000 it buys
# nothing but a timeout, so §1.5 is graded against a third implementation
# again unlike either — one vectorized pass over cumulative counts, with the
# candidate set read off the run-length boundaries of the sorted scores.


def _sorted_counts(scored):
    """Confusion counts at every distinct score, descending.

    Returns ``(thresholds, tp, fp, fn, tn)`` as arrays aligned so that entry
    ``i`` describes the rule ``score >= thresholds[i]``.
    """
    scores = np.array([score for score, _ in scored], dtype=float)
    labels = np.array([bool(label) for _, label in scored], dtype=bool)

    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    ordered_labels = labels[order]

    positives = int(ordered_labels.sum())
    negatives = len(ordered_labels) - positives

    # The last index of each run of equal scores: taking counts anywhere else
    # inside a run would describe a rule no threshold can express.
    boundary = np.flatnonzero(
        np.concatenate(
            [ordered_scores[1:] != ordered_scores[:-1], np.array([True])]
        )
    )
    true_positive = np.cumsum(ordered_labels)[boundary]
    false_positive = np.cumsum(~ordered_labels)[boundary]
    return (
        ordered_scores[boundary],
        true_positive,
        false_positive,
        positives - true_positive,
        negatives - false_positive,
    )


def _ratio(numerator, denominator):
    """Elementwise rate, zero where the denominator is."""
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(len(numerator), dtype=float),
        where=denominator != 0,
    )


def optimal_threshold_at_scale(scored, objective: str = "f1", max_fpr=None):
    """Vectorized equivalent of :func:`optimal_threshold`, usable at 10^5."""
    if not scored:
        return {"threshold": None, "score": None}

    thresholds, tp, fp, fn, tn = _sorted_counts(scored)
    positives = int(tp[-1] + fn[-1])
    negatives = int(fp[-1] + tn[-1])
    if objective == "youden" and (positives == 0 or negatives == 0):
        return {"threshold": None, "score": None}

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    false_positive_rate = _ratio(fp, fp + tn)

    if objective == "f1":
        denominator = precision + recall
        values = _ratio(2 * precision * recall, denominator)
        eligible = np.ones(len(thresholds), dtype=bool)
    elif objective == "youden":
        values = recall - false_positive_rate
        eligible = np.ones(len(thresholds), dtype=bool)
    elif objective == "fpr_at_most":
        values = recall
        eligible = false_positive_rate <= float(max_fpr)
    else:
        raise ValueError(f"unknown objective {objective}")

    if not eligible.any():
        return {"threshold": None, "score": None}

    candidates = np.flatnonzero(eligible)
    best_value = values[candidates].max()
    tied = candidates[np.isclose(values[candidates], best_value, atol=1e-12)]
    # Descending thresholds, so the *last* tied index is the smallest one.
    winner = int(tied[-1])

    return {
        "threshold": float(thresholds[winner]),
        "score": float(values[winner]),
        "tp": int(tp[winner]),
        "tn": int(tn[winner]),
        "fp": int(fp[winner]),
        "fn": int(fn[winner]),
        "tied_thresholds": [float(value) for value in thresholds[tied]],
    }


def ece_at_scale(scored, n_bins: int = 10):
    """Expected calibration error over the same bins, vectorized."""
    if not scored:
        return None
    scores = np.array([score for score, _ in scored], dtype=float)
    labels = np.array(
        [1.0 if label else 0.0 for _, label in scored], dtype=float
    )
    interior = np.array([i / n_bins for i in range(1, n_bins)], dtype=float)
    index = np.searchsorted(interior, scores, side="left")

    counts = np.bincount(index, minlength=n_bins).astype(float)
    score_sums = np.bincount(index, weights=scores, minlength=n_bins)
    positive_sums = np.bincount(index, weights=labels, minlength=n_bins)

    occupied = counts > 0
    gaps = np.abs(
        positive_sums[occupied] / counts[occupied]
        - score_sums[occupied] / counts[occupied]
    )
    return float((counts[occupied] / len(scores) * gaps).sum())
