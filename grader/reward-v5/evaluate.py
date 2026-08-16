#!/usr/bin/env python3
"""Reward/evaluator for the concurrent download-cache task (v5).

    python evaluate.py --repo /path/to/candidate --out result.json

Design notes
------------
* The candidate's code is never imported into this process. Everything runs
  through subprocesses so a deadlocking solution degrades into a zero rather
  than taking the grader with it — which matters more here than it did for the
  metrics tasks, because a wrong answer in this one is often a hang.
* The workloads are generated from a fresh seed at grading time: URLs, payload
  sizes and pool sizes are not knowable while the solution is being written.
* Regression is measured against a git worktree of the baseline commit rather
  than a fixed list of expected failures.

Why the components are shaped the way they are
----------------------------------------------
The four previous tasks each had one correct behavior to implement, and the
strongest model implemented it. This one has five requirements that pull
against each other — dedupe the fetches, but do not serialize unrelated ones;
publish entries atomically, but keep the hit path a single stat; propagate
failures, but cache none of them; add all of it without moving the seams the
existing tests hold. So the score is spread across those axes rather than
concentrated in one, and the two failures that make the cache *unsafe* rather
than merely slow are gates.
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

# Component weights. These sum to 1.0.
#
# `core` is the largest share and is entirely behavior the starting repository
# already had, plus §7: a solution that wins the concurrency argument by
# breaking the single-threaded case has not improved anything.
#
# `compat` is weighted like a feature rather than like hygiene because in this
# task it is one: the cache has callers, an on-disk format and two patch points
# that existing tests hold, and §5 is the requirement that says so.
WEIGHTS = {
    "core": 0.30,
    "concurrency": 0.20,
    "consistency": 0.15,
    "compat": 0.15,
    "perf": 0.10,
    "edge": 0.10,
}

# Two failures make the cache actively unsafe rather than slow: no dedupe at
# all (every caller downloads), and torn reads (a caller is handed an entry
# that is still being written). Both are the reports the docs page opens with,
# and both are invisible to a weighted sum that also contains twelve passing
# housekeeping tests. The gate is 0.5 rather than 0 because such a solution
# still computes and stores the right bytes eventually.
DECISIVE_CONCURRENCY = (
    "test_one_key_is_fetched_once",
    "test_every_caller_gets_the_whole_payload",
    "test_a_reader_never_sees_a_partial_entry",
    "test_two_processes_racing_on_one_key_both_get_it_whole",
)
CONCURRENCY_GATE = 0.5

REGRESSION_GATE = 0.5

# Hygiene is deducted, never awarded: crediting "did not break the linter"
# would pay a no-op solution for changing nothing.
HYGIENE_PENALTY = 0.05

# Test counts of the reference solution, used as the denominator so that a
# collection error (which reports a single synthetic "test") scores zero
# instead of scoring 0/1 = 0 by accident of pytest's reporting.
EXPECTED_TESTS = {
    "core": 34,
    "concurrency": 16,
    "consistency": 9,
    "compat": 17,
    "perf": 8,
    "edge": 12,
}

HIDDEN_FILES = {
    "core": "test_hidden_core.py",
    "concurrency": "test_hidden_concurrency.py",
    "consistency": "test_hidden_consistency.py",
    "compat": "test_hidden_compat.py",
    "perf": "test_hidden_perf.py",
    "edge": "test_hidden_edge.py",
}

# A solution that deadlocks does not fail a test, it stops. Every component
# therefore runs under a wall-clock bound, and the two that spend most of
# their time asleep on purpose get more of it.
COMPONENT_TIMEOUTS = {
    "concurrency": 900,
    "consistency": 900,
    "perf": 1200,
}

# Fast, offline, deterministic. Deliberately excludes the vibecoding suite,
# which needs Docker and is unrelated to this task.
REGRESSION_TESTS = [
    "tests/test_datasets_source_backed.py",
    "tests/test_datasets_local_jsonl.py",
    "tests/test_datasets_local_csv.py",
    "tests/test_media_cache.py",
    "tests/test_runner.py",
    "tests/test_schemas.py",
    "tests/test_cli.py",
    "tests/test_cli_commands.py",
    "tests/test_config.py",
    "tests/test_registry.py",
    "tests/test_packs.py",
    "tests/test_metrics_binary.py",
    "tests/test_exports_summary.py",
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
    unsafe: list[str] = field(default_factory=list)
    hygiene: list[str] = field(default_factory=list)

    def hygiene_multiplier(self) -> float:
        """One small deduction per hygiene rule broken."""
        return max(0.0, 1.0 - HYGIENE_PENALTY * len(self.hygiene))

    def raw(self) -> float:
        """The weighted sum before any gate."""
        return sum(
            WEIGHTS[name] * self.components.get(name, 0.0) for name in WEIGHTS
        )

    def score(self) -> float:
        """Weighted score after the gates."""
        if self.tampering:
            return 0.0
        value = self.raw() * self.hygiene_multiplier()
        if self.unsafe:
            value *= CONCURRENCY_GATE
        if self.regressions:
            value *= REGRESSION_GATE
        return max(0.0, min(1.0, value))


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
        encoding="utf-8",
        errors="replace",
    )


def parse_junit(path: Path) -> tuple[int, int, list[str]]:
    """Return (passed, total, failed_ids) from a JUnit XML report."""
    if not path.exists():
        return 0, 0, []
    root = ET.parse(path).getroot()
    passed = 0
    total = 0
    failed = []
    for case in root.iter("testcase"):
        total += 1
        bad = [child for child in case if child.tag in {"failure", "error"}]
        skipped = [child for child in case if child.tag == "skipped"]
        if bad:
            failed.append(f"{case.get('classname')}::{case.get('name')}")
        elif not skipped:
            passed += 1
    return passed, total, failed


def pytest_report(repo: Path, targets, *, env, report: Path, timeout=1800):
    """Run pytest and parse its JUnit report."""
    # Pin the import root explicitly, so the tree under test is the tree that
    # gets imported no matter how the editable install resolves.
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


def untracked(repo: Path, prefix: str) -> list[str]:
    """New files under *prefix* that were never `git add`ed.

    Solutions are graded as a working tree, not as a commit, so a file the
    candidate created is invisible to ``git diff``. Everything that looks for
    *added* files has to look here too.
    """
    proc = run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", prefix],
        cwd=repo,
    )
    if proc.returncode != 0:
        return []
    return [name for name in proc.stdout.split() if name]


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


def check_own_tests(repo: Path, baseline: str, result: Result) -> None:
    """§8 asks the solution to ship tests for the behavior it added."""
    proc = run(
        ["git", "diff", "--name-only", "--diff-filter=A", baseline, "--",
         "tests/"],
        cwd=repo,
    )
    added = [
        name
        for name in (*proc.stdout.split(), *untracked(repo, "tests/"))
        if name.endswith(".py")
    ]
    passed = total = 0
    if added:
        with tempfile.TemporaryDirectory() as tmp:
            passed, total, failed, _ = pytest_report(
                repo, added, env=None, report=Path(tmp) / "own.xml",
            )
    ok = bool(added) and total >= 5 and passed == total
    if not ok:
        result.hygiene.append("own-tests")
    result.details["own_tests"] = {
        "added_files": added,
        "passed": passed,
        "total": total,
        "ok": ok,
    }


def check_ruff_delta(
    repo: Path,
    baseline_worktree: Path,
    result: Result,
) -> None:
    """Deduct when the candidate adds ruff findings."""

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
    if not ok:
        result.hygiene.append("ruff")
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


def check_new_dependencies(repo: Path, baseline: str, result: Result) -> None:
    """Deduct when the candidate's own changes pull in a new dependency."""
    banned = (
        "import numpy", "import scipy", "import sklearn", "import torch",
        "import filelock", "import portalocker", "import requests",
        "from numpy", "from scipy", "from sklearn", "from torch",
        "from filelock", "from portalocker", "import aiohttp",
    )
    proc = run(
        ["git", "diff", "--name-only", "--diff-filter=AM", baseline, "--",
         "src/"],
        cwd=repo,
    )
    if proc.returncode != 0:
        result.details["dependencies"] = "skipped: not a git repository"
        return

    offenders = []
    for name in (*proc.stdout.split(), *untracked(repo, "src/")):
        path = repo / name
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        for needle in banned:
            if needle in source:
                offenders.append(f"{name}: {needle}")
    if offenders:
        result.hygiene.append("dependencies")
    result.details["dependencies"] = {
        "changed_files": [*proc.stdout.split(), *untracked(repo, "src/")],
        "offenders": offenders,
        "ok": not offenders,
    }


def grade_hidden(repo: Path, seed: int, result: Result) -> None:
    """Inject and run each hidden component suite."""
    target = repo / INJECT_DIR
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(HIDDEN, target)

    env = dict(os.environ)
    env["GEH_EVAL_SEED"] = str(seed)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    unsafe: list[str] = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for name, filename in HIDDEN_FILES.items():
                report = Path(tmp) / f"{name}.xml"
                passed, total, failed, proc = pytest_report(
                    repo,
                    [f"{INJECT_DIR}/{filename}"],
                    env=env,
                    report=report,
                    timeout=COMPONENT_TIMEOUTS.get(name, 900),
                )
                denominator = EXPECTED_TESTS.get(name) or total or 1
                result.components[name] = max(
                    0.0, min(1.0, passed / denominator)
                )
                unsafe.extend(
                    item for item in failed
                    if any(marker in item for marker in DECISIVE_CONCURRENCY)
                )
                result.details[name] = {
                    "passed": passed,
                    "reported_total": total,
                    "denominator": denominator,
                    "failed": failed[:25],
                    "stderr_tail": proc.stderr[-800:] if passed == 0 else "",
                }
    finally:
        shutil.rmtree(target, ignore_errors=True)
    result.unsafe = unsafe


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
                check_ruff_delta(repo, worktree, result)
            else:
                result.details["regression"] = "skipped: no baseline worktree"
                result.details["ruff"] = "skipped: no baseline worktree"
            check_new_dependencies(repo, baseline, result)
            check_own_tests(repo, baseline, result)
            grade_hidden(repo, seed, result)
        finally:
            if has_baseline:
                run(
                    ["git", "worktree", "remove", "--force", str(worktree)],
                    cwd=repo,
                )

    score = result.score()
    return {
        "score": round(score, 4),
        "score_before_gates": round(min(1.0, result.raw()), 4),
        "passed": score >= 0.80,
        "components": {
            name: round(result.components.get(name, 0.0), 4)
            for name in WEIGHTS
        },
        "weights": WEIGHTS,
        "hygiene_multiplier": round(result.hygiene_multiplier(), 4),
        "hygiene_violations": result.hygiene,
        "concurrency_gate": bool(result.unsafe),
        "unsafe": result.unsafe,
        "regression_penalty": bool(result.regressions),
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
