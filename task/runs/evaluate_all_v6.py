#!/usr/bin/env python3
"""Score every finished agent run.

    python evaluate_all.py [--only opus5-1 sonnet5-3 ...]

For each candidate directory it runs the evaluator with that copy's own
interpreter, so `guard_eval_harness` resolves to the tree being graded, and
writes `runs/results/<name>.json`.

Every run gets the *same* seed by default. The seed only has to be unknown to
the agents, not different between them — holding it fixed removes a source of
between-run variance that has nothing to do with model capability, which is
what the tier comparison is trying to isolate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates-v6"
RESULTS = HERE / "results-v6"
EVALUATOR = HERE.parent.parent / "grader" / "reward-v6" / "evaluate.py"

DEFAULT_SEED = 20260816


def interpreter(candidate: Path) -> Path:
    """Locate the candidate's own virtualenv interpreter."""
    windows = candidate / ".venv" / "Scripts" / "python.exe"
    return windows if windows.exists() else candidate / ".venv/bin/python"


def score_one(candidate: Path, seed: int) -> dict | None:
    """Run the evaluator against one candidate."""
    destination = RESULTS / f"{candidate.name}.json"
    python = interpreter(candidate)
    if not python.exists():
        print(f"  {candidate.name}: no virtualenv, skipping")
        return None

    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(python), str(EVALUATOR),
            "--repo", str(candidate),
            "--baseline", "main",
            "--seed", str(seed),
            "--out", str(destination),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
    )
    elapsed = time.perf_counter() - started

    if proc.returncode != 0 or not destination.exists():
        print(f"  {candidate.name}: evaluator failed ({elapsed:.0f}s)")
        print((proc.stderr or proc.stdout)[-800:])
        return None

    payload = json.loads(destination.read_text(encoding="utf-8"))
    flags = []
    if payload.get("tampering"):
        flags.append("TAMPERED")
    if payload.get("regression_penalty"):
        flags.append("regression")
    suffix = ("  " + ", ".join(flags)) if flags else ""
    print(
        f"  {candidate.name:14} {payload['score']:.4f}"
        f"  ({elapsed:.0f}s){suffix}",
        flush=True,
    )
    return payload


def main() -> int:
    """Score all requested candidates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    names = args.only or sorted(
        path.name for path in CANDIDATES.iterdir() if path.is_dir()
    )

    print(f"scoring {len(names)} run(s) with seed {args.seed}")
    for name in names:
        score_one(CANDIDATES / name, args.seed)
    print(f"results in {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
