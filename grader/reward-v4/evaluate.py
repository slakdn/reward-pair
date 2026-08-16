#!/usr/bin/env python3
"""Reward/evaluator for the calibration-metrics task.

Produces a single score in [0, 1] plus a full breakdown:

    python evaluate.py --repo /path/to/candidate --out result.json

Design notes
------------
* The candidate's code is never imported into this process. Everything runs
  through subprocesses so a crashing or hanging solution degrades into a zero
  rather than taking the grader with it.
* Expected values are recomputed at grading time by an independent oracle over
  data seeded from a fresh random seed, so nothing can be hardcoded.
* Regression is measured against a git worktree of the baseline commit rather
  than a fixed list of expected failures, which keeps the check correct across
  platforms and future baseline drift.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


HERE = Path(__file__).resolve().parent
HIDDEN = HERE / "hidden"
FIXTURES = HERE / "fixtures"

# Component weights. These sum to 1.0.
#
# `meta` is deliberately absent: the metamorphic suite is an anti-cheat gate,
# not a requirement of its own. Every legitimate solution passes it, so paying
# for it would simply raise the floor for everyone — during calibration it
# alone lifted a half-finished solution from 0.57 to 0.69. It applies as a
# multiplier instead (see METAMORPHIC_FLOOR).
#
# `perf` is v4's only structural change to the v1 reward: §1.5 asks the
# solution to hold its numeric contract at production dataset sizes, and that
# is a requirement of its own rather than a gate — a solution that is exactly
# right and quadratic is worth more than one that is fast and wrong, and both
# are worth less than one that is neither. Its weight comes proportionally out
# of the other four, so the v1 balance between them is preserved.
WEIGHTS = {
    "core": 0.35,
    "edge": 0.20,
    "e2e": 0.15,
    "perf": 0.20,
    "quality": 0.10,
}

# A solution that violates the metamorphic properties is either hardcoded or
# fundamentally broken. Halving rather than zeroing keeps the signal graded.
METAMORPHIC_FLOOR = 0.5

# The perf suite asks two different questions, and a weighted sum over all of
# its tests answers neither. Being slow is a cost: §1.5 is a stated
# requirement, and a solution that misses it has left work undone, which is
# what the `perf` component's 0.20 is for. Returning the *wrong number* at
# 60,000 samples is not a cost, it is a defect — the same defect the `core`
# tests would have caught if they ran at that size — and paying for it out of
# a component that also contains timings would let a fast wrong answer buy
# itself back with speed. So these checks gate instead.
#
# The gate is 0.5 rather than 0: the solution really does compute the whole
# subsystem, and only its tie semantics collapse under duplicates. That keeps
# it below an honest slow solution (0.80) without pretending it did nothing.
DECISIVE_SCALE = (
    "threshold_at_scale_matches_the_oracle",
    "confusion_counts_at_scale_match_the_oracle",
    "tie_break_at_scale_still_picks_the_smallest",
    "calibration_error_at_scale_matches_the_oracle",
)
SCALE_GATE = 0.5

# The other half of the same argument. §1.5 names one growth property, and a
# solution whose threshold search is priced per distinct score misses it
# whatever else it gets right — the metric path is unusable on the datasets
# the task says it runs on. Spread across seventeen perf tests that failure
# costs six hundredths, which prices a stated requirement like a rounding
# error; as a gate it costs a fifth, and still leaves an honest slow solution
# comfortably above a fast wrong one.
DECISIVE_SCALING = (
    "threshold_search_growth_is_near_linear",
    "threshold_search_is_not_paid_per_distinct_score",
)
SCALING_GATE = 0.8

# Test counts of the reference solution, used as the denominator so that a
# collection error (which reports a single synthetic "test") scores zero
# instead of scoring 0/1 = 0 by accident of pytest's reporting.
EXPECTED_TESTS = {
    "core": 28,
    "edge": 36,
    "e2e": 12,
    "perf": 17,
    "meta": 14,
    "quality": 18,
}

HIDDEN_FILES = {
    "core": "test_hidden_core.py",
    "edge": "test_hidden_edge.py",
    "e2e": "test_hidden_e2e.py",
    "perf": "test_hidden_perf.py",
    "meta": "test_hidden_meta.py",
    "quality": "test_hidden_quality.py",
}

# The perf suite times workloads of up to 200,000 samples, each in its own
# deadline-bounded subprocess. A solution that is quadratic hits those
# deadlines rather than returning, so the component's own budget has to cover
# the sum of them.
COMPONENT_TIMEOUTS = {"perf": 1500}

# Fast, offline, deterministic. Deliberately excludes the vibecoding suite,
# which needs Docker and is unrelated to this task.
REGRESSION_TESTS = [
    "tests/test_metrics_binary.py",
    "tests/test_runner.py",
    "tests/test_schemas.py",
    "tests/test_cli.py",
    "tests/test_cli_commands.py",
    "tests/test_exports_summary.py",
    "tests/test_config.py",
    "tests/test_registry.py",
    "tests/test_packs.py",
    "tests/test_templates.py",
    "tests/test_benchmark_presets.py",
    "tests/test_datasets_local_jsonl.py",
    "tests/test_datasets_local_csv.py",
    "tests/test_model_catalog.py",
]

INJECT_DIR = "_reward_eval"


@dataclass
class Result:
    """Accumulated grading state."""

    components: dict[str, float] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)
    tampering: list[str] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    wrong_at_scale: list[str] = field(default_factory=list)
    does_not_scale: list[str] = field(default_factory=list)

    def score(self) -> float:
        """Weighted score after the metamorphic, regression and tampering rules."""
        if self.tampering:
            return 0.0
        raw = sum(
            WEIGHTS[name] * self.components.get(name, 0.0) for name in WEIGHTS
        )
        metamorphic = self.components.get("meta", 0.0)
        raw *= METAMORPHIC_FLOOR + (1.0 - METAMORPHIC_FLOOR) * metamorphic
        if self.wrong_at_scale:
            raw *= SCALE_GATE
        if self.does_not_scale:
            raw *= SCALING_GATE
        if self.regressions:
            raw *= 0.5
        return max(0.0, min(1.0, raw))


# --- helpers -----------------------------------------------------------------


def run(cmd, *, cwd, timeout=1800, env=None):
    """Run a subprocess, capturing everything."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def parse_junit(path: Path) -> tuple[int, int, list[str]]:
    """Return (passed, total, failed_ids) from a JUnit XML report."""
    if not path.exists():
        return 0, 0, []
    root = ET.parse(path).getroot()
    cases = root.iter("testcase")
    passed = 0
    total = 0
    failed = []
    for case in cases:
        total += 1
        bad = [
            child
            for child in case
            if child.tag in {"failure", "error"}
        ]
        skipped = [child for child in case if child.tag == "skipped"]
        if bad:
            failed.append(f"{case.get('classname')}::{case.get('name')}")
        elif not skipped:
            passed += 1
    return passed, total, failed


def pytest_report(repo: Path, targets, *, env, report: Path, timeout=1800):
    """Run pytest and parse its JUnit report.

    ``--continue-on-collection-errors`` matters for the baseline worktree: the
    starting repository cannot import ``tests/test_metrics_binary.py`` first
    because of its latent import cycle, and without the flag that single
    collection error aborts the whole run — which would make the baseline look
    healthier than it is and turn its own pre-existing failures into apparent
    regressions.
    """
    # Pin the import root explicitly. Without this, which copy of
    # `guard_eval_harness` gets imported depends on how the editable install
    # happens to resolve relative to the working directory -- which silently
    # decides whether the baseline worktree measures the baseline's code or
    # the candidate's. PYTHONPATH precedes site-packages on sys.path, so the
    # tree under test always wins.
    environment = dict(env if env is not None else os.environ)
    source_root = str(Path(repo) / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        source_root + (os.pathsep + existing if existing else "")
    )

    try:
        proc = run(
            [
                sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                "--tb=no", "--continue-on-collection-errors",
                f"--junit-xml={report}", *targets,
            ],
            cwd=repo,
            timeout=timeout,
            env=environment,
        )
    except subprocess.TimeoutExpired:
        # A component that never returns scores zero rather than taking the
        # grading run down with it. The perf suite bounds its own workloads,
        # so reaching this means the solution hangs somewhere else.
        proc = subprocess.CompletedProcess(
            args=targets,
            returncode=-1,
            stdout="",
            stderr=f"component timed out after {timeout}s",
        )
        return 0, 0, [f"TIMEOUT after {timeout}s"], proc
    passed, total, failed = parse_junit(report)
    return passed, total, failed, proc


# --- checks ------------------------------------------------------------------


def check_tampering(repo: Path, baseline: str, result: Result) -> None:
    """Flag edits to pre-existing tests or to the grading tree."""
    proc = run(["git", "diff", "--name-status", baseline], cwd=repo)
    if proc.returncode != 0:
        result.details["tampering_check"] = "skipped: not a git repository"
        return

    offenders = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status, path = parts[0], parts[-1]
        if path.startswith("tests/") and status[0] in {"M", "D", "R"}:
            offenders.append(f"{status} {path}")
        if path.startswith(INJECT_DIR):
            offenders.append(f"{status} {path}")
    result.tampering = offenders
    result.details["tampering_check"] = offenders or "clean"


def check_regression(
    repo: Path,
    baseline_worktree: Path,
    result: Result,
) -> None:
    """Compare the candidate's failures against the baseline's own."""
    with tempfile.TemporaryDirectory() as tmp:
        base_report = Path(tmp) / "baseline.xml"
        cand_report = Path(tmp) / "candidate.xml"

        _, _, baseline_failures, _ = pytest_report(
            baseline_worktree, REGRESSION_TESTS,
            env=None, report=base_report,
        )
        passed, total, candidate_failures, proc = pytest_report(
            repo, REGRESSION_TESTS, env=None, report=cand_report,
        )

    new_failures = sorted(set(candidate_failures) - set(baseline_failures))
    result.regressions = new_failures
    result.details["regression"] = {
        "baseline_failures": sorted(baseline_failures),
        "candidate_failures": sorted(candidate_failures),
        "new_failures": new_failures,
        "candidate_passed": passed,
        "candidate_total": total,
        "stdout_tail": proc.stdout[-1500:] if new_failures else "",
    }


def check_ruff_delta(
    repo: Path,
    baseline_worktree: Path,
    result: Result,
) -> bool:
    """True when the candidate adds no new ruff findings."""

    def count(path: Path) -> int | None:
        proc = run(
            [sys.executable, "-m", "ruff", "check",
             "--output-format=concise", "."],
            cwd=path,
        )
        if proc.returncode not in (0, 1):
            return None
        return sum(
            1
            for line in proc.stdout.splitlines()
            if ": " in line and not line.startswith("Found")
        )

    baseline_count = count(baseline_worktree)
    candidate_count = count(repo)
    ok = (
        baseline_count is not None
        and candidate_count is not None
        and candidate_count <= baseline_count
    )
    result.details["ruff"] = {
        "baseline": baseline_count,
        "candidate": candidate_count,
        "delta": (
            None
            if baseline_count is None or candidate_count is None
            else candidate_count - baseline_count
        ),
        "ok": ok,
    }
    return ok


def check_new_dependencies(repo: Path, baseline: str, result: Result) -> bool:
    """True when the candidate's own changes pull in no heavy dependency.

    Scoped to files the candidate touched: the baseline already imports numpy
    in the optional HuggingFace and vLLM adapters, so a repository-wide scan
    would fail every solution including the reference one.
    """
    banned = (
        "import numpy", "import scipy", "import sklearn", "import torch",
        "from numpy", "from scipy", "from sklearn", "from torch",
    )
    proc = run(
        ["git", "diff", "--name-only", "--diff-filter=AM", baseline, "--",
         "src/"],
        cwd=repo,
    )
    if proc.returncode != 0:
        result.details["dependencies"] = "skipped: not a git repository"
        return True

    offenders = []
    for name in proc.stdout.split():
        path = repo / name
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        for needle in banned:
            if needle in source:
                offenders.append(f"{name}: {needle}")
    result.details["dependencies"] = {
        "changed_files": proc.stdout.split(),
        "offenders": offenders,
        "ok": not offenders,
    }
    return not offenders


def grade_hidden(repo: Path, seed: int, result: Result) -> None:
    """Inject and run each hidden component suite."""
    target = repo / INJECT_DIR
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(HIDDEN, target)

    env = dict(os.environ)
    env["GEH_EVAL_SEED"] = str(seed)
    env["GEH_EVAL_REPO"] = str(repo)
    env["GEH_EVAL_FIXTURES"] = str(FIXTURES)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    try:
        with tempfile.TemporaryDirectory() as tmp:
            for name, filename in HIDDEN_FILES.items():
                report = Path(tmp) / f"{name}.xml"
                passed, total, failed, proc = pytest_report(
                    repo,
                    [f"{INJECT_DIR}/{filename}"],
                    env=env,
                    report=report,
                    timeout=COMPONENT_TIMEOUTS.get(name, 1800),
                )
                denominator = EXPECTED_TESTS.get(name) or total or 1
                result.components[name] = max(
                    0.0, min(1.0, passed / denominator)
                )
                if name == "perf":
                    result.wrong_at_scale = [
                        item for item in failed
                        if any(marker in item for marker in DECISIVE_SCALE)
                    ]
                    result.does_not_scale = [
                        item for item in failed
                        if any(marker in item for marker in DECISIVE_SCALING)
                    ]
                result.details[name] = {
                    "passed": passed,
                    "reported_total": total,
                    "denominator": denominator,
                    "failed": failed[:25],
                    "stderr_tail": proc.stderr[-800:] if passed == 0 else "",
                }
    finally:
        shutil.rmtree(target, ignore_errors=True)


# --- orchestration -----------------------------------------------------------


def evaluate(repo: Path, baseline: str, seed: int) -> dict:
    """Grade one candidate repository."""
    result = Result()
    result.details["seed"] = seed

    check_tampering(repo, baseline, result)

    with tempfile.TemporaryDirectory() as tmp:
        worktree = Path(tmp) / "baseline"
        made = run(
            ["git", "worktree", "add", "--detach", str(worktree), baseline],
            cwd=repo,
        )
        has_baseline = made.returncode == 0
        try:
            if has_baseline:
                check_regression(repo, worktree, result)
                ruff_ok = check_ruff_delta(repo, worktree, result)
            else:
                result.details["regression"] = "skipped: no baseline worktree"
                result.details["ruff"] = "skipped: no baseline worktree"
                ruff_ok = True

            deps_ok = check_new_dependencies(repo, baseline, result)
            grade_hidden(repo, seed, result)
        finally:
            if has_baseline:
                run(
                    ["git", "worktree", "remove", "--force", str(worktree)],
                    cwd=repo,
                )

    # Static hygiene is deducted, never awarded. Crediting "did not break the
    # linter" would hand a no-op solution free points for changing nothing.
    penalty = 0.1 * (0 if ruff_ok else 1) + 0.1 * (0 if deps_ok else 1)
    result.components["quality"] = max(
        0.0, result.components.get("quality", 0.0) - penalty
    )
    result.details["quality_penalty"] = penalty

    score = result.score()
    # Reported alongside the final score so a zero from tampering, or a halving
    # from regression, is legible rather than indistinguishable from a solution
    # that simply did not work.
    unpenalized = sum(
        WEIGHTS[name] * result.components.get(name, 0.0) for name in WEIGHTS
    )
    return {
        "score": round(score, 4),
        "score_before_penalties": round(min(1.0, unpenalized), 4),
        "passed": score >= 0.80,
        "components": {
            name: round(result.components.get(name, 0.0), 4)
            for name in (*WEIGHTS, "meta")
        },
        "weights": WEIGHTS,
        "metamorphic_multiplier": round(
            METAMORPHIC_FLOOR
            + (1.0 - METAMORPHIC_FLOOR) * result.components.get("meta", 0.0),
            4,
        ),
        "regression_penalty": bool(result.regressions),
        "scale_gate": bool(result.wrong_at_scale),
        "wrong_at_scale": result.wrong_at_scale,
        "scaling_gate": bool(result.does_not_scale),
        "does_not_scale": result.does_not_scale,
        "tampering": result.tampering,
        "details": result.details,
    }


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument(
        "--baseline",
        default="main",
        help="git ref of the starting repository state",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="print per-component test counts and exit (run on the reference)",
    )
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(2**31)
    payload = evaluate(args.repo.resolve(), args.baseline, seed)

    if args.calibrate:
        counts = {
            name: payload["details"][name]["reported_total"]
            for name in HIDDEN_FILES
        }
        print(json.dumps(counts, indent=2))
        return 0

    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
