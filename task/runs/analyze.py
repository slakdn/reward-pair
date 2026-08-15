#!/usr/bin/env python3
"""Aggregate the per-run reward scores into the tier comparison.

    python analyze.py

Reads `runs/results/<tier>-<n>.json` (the evaluator's output for each agent
run) and reports, per tier: pass rate, mean score, a bootstrap confidence
interval, and the per-component breakdown. Adjacent tiers are then compared
with a Mann-Whitney U test, which is the right choice here — the scores are
bounded in [0, 1], the samples are small, and nothing guarantees normality.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

TIER_ORDER = ["opus5", "sonnet5", "haiku45"]
TIER_LABELS = {
    "opus5": "Opus 5 (en güçlü)",
    "sonnet5": "Sonnet 5 (günlük)",
    "haiku45": "Haiku 4.5 (eski/hızlı)",
}
PASS_THRESHOLD = 0.80
COMPONENTS = ["core", "edge", "e2e", "quality", "meta"]


def load() -> dict[str, list[dict]]:
    """Group run payloads by tier."""
    grouped: dict[str, list[dict]] = {tier: [] for tier in TIER_ORDER}
    for path in sorted(RESULTS.glob("*.json")):
        tier = path.stem.rsplit("-", 1)[0]
        if tier in grouped:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["_run"] = path.stem
            grouped[tier].append(payload)
    return grouped


def bootstrap_ci(values, *, iterations=20000, seed=0):
    """Percentile bootstrap CI for the mean; honest about tiny samples."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sample = np.asarray(values, dtype=float)
    means = rng.choice(sample, (iterations, sample.size), replace=True).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main() -> int:
    """Print the tier report."""
    grouped = load()
    if not any(grouped.values()):
        print(f"no results in {RESULTS}")
        return 1

    print("=" * 78)
    print(f"{'tier':24} {'n':>2} {'pass':>6} {'mean':>7} {'median':>7} "
          f"{'95% CI':>16}")
    print("=" * 78)

    scores_by_tier = {}
    for tier in TIER_ORDER:
        runs = grouped[tier]
        if not runs:
            continue
        scores = [run["score"] for run in runs]
        scores_by_tier[tier] = scores
        passes = sum(1 for run in runs if run["score"] >= PASS_THRESHOLD)
        low, high = bootstrap_ci(scores)
        print(
            f"{TIER_LABELS[tier]:24} {len(runs):>2} "
            f"{passes / len(runs):>5.0%} "
            f"{statistics.mean(scores):>7.3f} "
            f"{statistics.median(scores):>7.3f} "
            f"  [{low:.3f}, {high:.3f}]"
        )

    print()
    print("Component means")
    print("-" * 78)
    header = f"{'tier':24}" + "".join(f"{name:>10}" for name in COMPONENTS)
    print(header)
    for tier in TIER_ORDER:
        runs = grouped[tier]
        if not runs:
            continue
        cells = "".join(
            f"{statistics.mean([r['components'][name] for r in runs]):>10.3f}"
            for name in COMPONENTS
        )
        print(f"{TIER_LABELS[tier]:24}{cells}")

    print()
    print("Adjacent-tier comparison (Mann-Whitney U, one-sided)")
    print("-" * 78)
    for upper, lower in zip(TIER_ORDER, TIER_ORDER[1:]):
        if upper not in scores_by_tier or lower not in scores_by_tier:
            continue
        statistic, pvalue = mannwhitneyu(
            scores_by_tier[upper],
            scores_by_tier[lower],
            alternative="greater",
        )
        verdict = "significant" if pvalue < 0.05 else "not significant"
        print(
            f"  {upper} > {lower}:  U={statistic:.1f}  p={pvalue:.4f}  "
            f"({verdict} at alpha=0.05)"
        )

    print()
    print("Per-run detail  (raw = weighted components before penalties)")
    print("-" * 78)
    for tier in TIER_ORDER:
        for run in grouped[tier]:
            flags = []
            if run.get("tampering"):
                flags.append("TAMPERED: " + ", ".join(run["tampering"]))
            if run.get("regression_penalty"):
                flags.append("regression")
            suffix = ("  " + "; ".join(flags)) if flags else ""
            mark = "PASS" if run["score"] >= PASS_THRESHOLD else "fail"
            raw = run.get("score_before_penalties")
            raw_text = f" (raw {raw:.4f})" if raw is not None else ""
            print(
                f"  {run['_run']:14} {run['score']:.4f}{raw_text}  "
                f"{mark}{suffix}"
            )

    print()
    print("Criteria from the assignment")
    print("-" * 78)
    top = scores_by_tier.get(TIER_ORDER[0], [])
    if top:
        rate = sum(1 for s in top if s >= PASS_THRESHOLD) / len(top)
        verdict = "MET" if rate < 0.90 else "NOT MET"
        print(f"  strongest tier pass rate < 90%:  {rate:.0%}  -> {verdict}")
    means = [
        statistics.mean(scores_by_tier[tier])
        for tier in TIER_ORDER
        if tier in scores_by_tier
    ]
    ordered = all(a >= b for a, b in zip(means, means[1:]))
    print(
        f"  ordering strongest >= ... >= oldest: "
        f"{' >= '.join(f'{m:.3f}' for m in means)}  -> "
        f"{'MET' if ordered else 'NOT MET'}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
