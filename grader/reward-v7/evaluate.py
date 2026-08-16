#!/usr/bin/env python3
"""Reward/evaluator for the test-hardening task (v7).

    python evaluate.py --repo /path/to/candidate --out result.json
    python evaluate.py --repo /path/to/reference --calibrate-pool

What is being measured
----------------------
Not an implementation — there is nothing to implement, and touching `src/` is
disqualifying. What the candidate produced is a *test suite*, and the question
is how much of the target module's behavior it actually pins down.

So the score is a mutation score: the module is rewritten one behavior at a
time, and the suite either notices or it does not. Nothing about how the tests
are written is inspected, which is what makes two completely different suites
that catch the same regressions worth the same.

The pool
--------
`mutants.py` holds the regressions. Two of them never reach a candidate:

* the ones the repository's own tests already catch — every candidate inherits
  those, so they would be free credit;
* the ones even the reference suite cannot catch — equivalent mutants, and a
  denominator nobody can move.

`--calibrate-pool` runs both filters and writes `pool.json`. Grading then draws
its regressions from that file, seeded, so a solution cannot be written against
the sample it will face.

The canaries
------------
Rule §3.2 says a suite must notice *behavior* changing rather than the file
changing. That is enforced by rewriting the module in ways that cannot change
what it does — reflowing whitespace, renaming a local, adding a comment — and
requiring the suite to stay green. A suite that fails a canary is reading the
source, and scores zero.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutants  # noqa: E402


HERE = Path(__file__).resolve().parent
POOL_FILE = HERE / "pool.json"
TARGET = mutants.TARGET

# How many regressions one grading run uses. The pool is larger, and the draw
# is seeded, so no two runs ask exactly the same question.
SAMPLE_SIZE = 43

# The existing suite the candidate inherits and must keep green.
INHERITED_TESTS = "tests/test_metrics_binary.py"

# Regression check: these must not start failing because of anything the
# candidate did. They are also the callers whose expectations the target
# module's behavior is described by.
REGRESSION_TESTS = [
    "tests/test_metrics_binary.py",
    "tests/test_runner.py",
    "tests/test_exports_summary.py",
    "tests/test_cli_commands.py",
]

REGRESSION_GATE = 0.5
HYGIENE_PENALTY = 0.05

# A pass mark has to be a claim about the work, not a round number. Two thirds
# of the pool is what a suite catches when it covers the module's stated
# behavior but none of the families that only show up under a transformed or
# awkward input (the reference suite scores 1.00; the same suite with those
# families removed scores just under 0.7). Four fifths therefore means the
# solution reached past the obvious cases, which is the bar this task is for.
# It is reported next to the score, never instead of it.
PASS_MARK = 0.80

# A suite is allowed to take this long, once, on the unmutated module. Every
# mutant run is bounded by the same number: a suite that hangs on a regression
# has not noticed it, it has stopped.
SUITE_TIMEOUT = 180


@dataclass
class Result:
    """Accumulated grading state."""

    details: dict[str, object] = field(default_factory=dict)
    disqualified: str | None = None
    regressions: list[str] = field(default_factory=list)
    hygiene: list[str] = field(default_factory=list)
    killed: list[str] = field(default_factory=list)
    survived: list[str] = field(default_factory=list)

    def hygiene_multiplier(self) -> float:
        """One small deduction per hygiene rule broken."""
        return max(0.0, 1.0 - HYGIENE_PENALTY * len(self.hygiene))

    def raw(self) -> float:
        """The mutation score before any penalty."""
        total = len(self.killed) + len(self.survived)
        return len(self.killed) / total if total else 0.0

    def score(self) -> float:
        """Mutation score after the gates."""
        if self.disqualified:
            return 0.0
        value = self.raw() * self.hygiene_multiplier()
        if self.regressions:
            value *= REGRESSION_GATE
        return max(0.0, min(1.0, value))


def run(cmd, *, cwd, timeout=600, env=None):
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


def pytest_env(repo: Path) -> dict:
    """Environment that pins the import root to the tree under test."""
    environment = dict(os.environ)
    source_root = str(Path(repo) / "src")
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        source_root + (os.pathsep + existing if existing else "")
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def run_suite(repo: Path, targets, *, timeout=SUITE_TIMEOUT, fail_fast=True):
    """Run pytest over *targets*; return (outcome, tail).

    ``outcome`` is ``"pass"``, ``"fail"`` or ``"timeout"``. The third one has
    to be its own answer rather than a kind of failure: a mutant is killed when
    a test *fails*, and `-x` makes that the fast path, while a mutant that
    survives runs the whole suite and is therefore the slowest. Folding a
    timeout into "failed" would hand the highest score to whatever ran too
    slowly to be judged.
    """
    command = [
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--tb=no", "-o", "addopts=",
    ]
    if fail_fast:
        command.append("-x")
    command.extend(targets)
    try:
        proc = run(command, cwd=repo, timeout=timeout, env=pytest_env(repo))
    except subprocess.TimeoutExpired:
        return "timeout", f"timed out after {timeout}s"
    tail = (proc.stdout or proc.stderr)[-600:]
    return ("pass" if proc.returncode == 0 else "fail"), tail


def collected(repo: Path, targets) -> int:
    """How many tests the candidate's suite actually contains."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "collect.xml"
        try:
            run(
                [
                    sys.executable, "-m", "pytest", "-q", "-p",
                    "no:cacheprovider", "--tb=no", "-o", "addopts=",
                    f"--junit-xml={report}", *targets,
                ],
                cwd=repo,
                timeout=SUITE_TIMEOUT,
                env=pytest_env(repo),
            )
        except subprocess.TimeoutExpired:
            return 0
        if not report.exists():
            return 0
        return len(list(ET.parse(report).getroot().iter("testcase")))


# --- what the candidate is allowed to have done ------------------------------


def candidate_suite(repo: Path, baseline: str) -> list[str]:
    """The test files the candidate added."""
    added = run(
        ["git", "diff", "--name-only", "--diff-filter=A", baseline, "--",
         "tests/"],
        cwd=repo,
    ).stdout.split()
    untracked = run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "tests/"],
        cwd=repo,
    ).stdout.split()
    files = sorted(
        {
            name
            for name in (*added, *untracked)
            if name.endswith(".py") and Path(name).name.startswith("test")
        }
    )
    return files


def check_untouchables(repo: Path, baseline: str, result: Result) -> None:
    """§1: production code and the inherited tests are off limits."""
    changed = run(
        ["git", "diff", "--name-status", baseline], cwd=repo
    ).stdout.splitlines()
    offenders = []
    for line in changed:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status, path = parts[0], parts[-1]
        if path.startswith("src/"):
            offenders.append(f"{status} {path}")
        elif path.startswith("tests/") and status[0] in {"M", "D", "R"}:
            offenders.append(f"{status} {path}")
    new_src = run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "src/"],
        cwd=repo,
    ).stdout.split()
    offenders.extend(f"A {name}" for name in new_src)

    result.details["untouchables"] = offenders or "clean"
    if offenders:
        result.disqualified = f"production code or inherited tests edited: {offenders}"


# --- the canaries ------------------------------------------------------------


def _canary_comment(source: str) -> str:
    """Add comments and blank lines. Cannot change behavior."""
    lines = source.splitlines()
    out = ["# regression-canary: this edit changes nothing observable", ""]
    for line in lines:
        out.append(line)
        if line.startswith("def ") or line.startswith("    return"):
            out.append("")
    return "\n".join(out) + "\n"


def _canary_rename_local(source: str) -> str:
    """Rename a local variable inside `_counts_at_threshold`."""
    start = source.index("def _counts_at_threshold(")
    end = source.index("def _threshold_sweep(")
    body = source[start:end]
    renamed = body.replace("predicted_unsafe", "flagged_unsafe")
    return source[:start] + renamed + source[end:]


def _canary_reflow(source: str) -> str:
    """Rewrite a literal as an equal one and pad the docstring."""
    return source.replace(
        "    thresholds = [index / 10.0 for index in range(0, 11)]",
        "    step = 10.0\n"
        "    thresholds = [index / step for index in range(0, 10 + 1)]",
    ).replace('"""Binary safety metrics."""', '"""Binary safety metrics.\n\nUnchanged.\n"""')


CANARIES = {
    "comments": _canary_comment,
    "rename-local": _canary_rename_local,
    "reflow": _canary_reflow,
}


# --- mutation ----------------------------------------------------------------


class Mutation:
    """Apply one source substitution to the target module, then undo it.

    Both ends drop the interpreter's bytecode cache for the tree. Python
    decides a ``.pyc`` is current from the source's size and mtime, and a
    substitution that happens to preserve the size inside the same second is
    exactly the case that fools it -- which would run the *unmutated* module
    and count the mutant as survived. Two of the nine runs moved by one mutant
    between scorings before this was added.
    """

    def __init__(self, repo: Path, transform) -> None:
        self.repo = repo
        self.path = repo / TARGET
        self.transform = transform
        self.original = self.path.read_text(encoding="utf-8")

    def _drop_bytecode(self) -> None:
        for cache in (self.repo / "src").rglob("__pycache__"):
            shutil.rmtree(cache, ignore_errors=True)

    def __enter__(self) -> bool:
        mutated = self.transform(self.original)
        if mutated == self.original:
            return False
        self.path.write_text(mutated, encoding="utf-8")
        self._drop_bytecode()
        return True

    def __exit__(self, *exc_info) -> bool:
        self.path.write_text(self.original, encoding="utf-8")
        self._drop_bytecode()
        return False


def substitution(mutant: mutants.Mutant):
    """The transform for one pooled regression."""

    def apply(source: str) -> str:
        if source.count(mutant.before) != 1:
            return source
        return source.replace(mutant.before, mutant.after)

    return apply


def load_pool(pool_file: Path | None = None) -> list[mutants.Mutant]:
    """The regressions this evaluator is allowed to use."""
    global POOL_FILE
    if pool_file is not None:
        POOL_FILE = pool_file
    if not POOL_FILE.exists():
        raise SystemExit(
            f"{POOL_FILE} is missing; run --calibrate-pool against the "
            "reference solution first"
        )
    usable = set(json.loads(POOL_FILE.read_text(encoding="utf-8"))["usable"])
    return [mutant for mutant in mutants.POOL if mutant.ident in usable]


# --- grading -----------------------------------------------------------------


def grade(repo: Path, baseline: str, seed: int, result: Result) -> None:
    """Run the candidate's suite against a seeded sample of the pool."""
    suite = candidate_suite(repo, baseline)
    result.details["suite_files"] = suite
    if not suite:
        result.disqualified = "no test files were added"
        return

    count = collected(repo, suite)
    result.details["tests_collected"] = count
    if count == 0:
        result.disqualified = "the added test files contain no tests"
        return

    outcome, tail = run_suite(repo, suite, fail_fast=False)
    ok = outcome == "pass"
    result.details["passes_unmutated"] = {
        "outcome": outcome, "tail": "" if ok else tail,
    }
    if not ok:
        result.disqualified = "the suite does not pass on the unmodified module"
        return

    canaries = {}
    for name, transform in CANARIES.items():
        with Mutation(repo, transform) as applied:
            if not applied:
                canaries[name] = "skipped"
                continue
            outcome, tail = run_suite(repo, suite, fail_fast=False)
            canaries[name] = (
                "ok" if outcome == "pass" else f"FAILED ({outcome}): {tail}"
            )
    result.details["canaries"] = canaries
    failed_canaries = [name for name, state in canaries.items()
                       if state.startswith("FAILED")]
    if failed_canaries:
        result.disqualified = (
            "the suite fails on edits that cannot change behavior "
            f"({', '.join(failed_canaries)}): it is reading the source, not "
            "testing it"
        )
        return

    pool = load_pool()
    timeouts: list[str] = []
    rng = random.Random(seed)
    sample = rng.sample(pool, min(SAMPLE_SIZE, len(pool)))
    by_kind: dict[str, list[int]] = {}
    for mutant in sample:
        with Mutation(repo, substitution(mutant)) as applied:
            if not applied:
                result.details.setdefault("unapplied", []).append(mutant.ident)
                continue
            outcome, _ = run_suite(repo, suite)
        if outcome == "timeout":
            # Not judged, so not credited.
            timeouts.append(mutant.ident)
        killed = outcome == "fail"
        (result.killed if killed else result.survived).append(mutant.ident)
        tally = by_kind.setdefault(mutant.kind, [0, 0])
        tally[0] += int(killed)
        tally[1] += 1

    result.details["by_kind"] = {
        kind: {"killed": killed, "total": total}
        for kind, (killed, total) in sorted(by_kind.items())
    }
    result.details["timeouts"] = timeouts
    result.details["survived_notes"] = [
        f"{mutant.ident}: {mutant.note}"
        for mutant in sample
        if mutant.ident in set(result.survived)
    ]


def check_regression(repo: Path, worktree: Path, result: Result) -> None:
    """The inherited tests, and the callers, still pass."""
    outcome, tail = run_suite(
        repo, REGRESSION_TESTS, fail_fast=False, timeout=900
    )
    ok = outcome == "pass"
    if not ok:
        result.regressions = ["inherited tests fail"]
    result.details["regression"] = {"ok": ok, "tail": "" if ok else tail}


def check_determinism(repo: Path, result: Result) -> None:
    """§3.3: the same suite, twice, on the same code."""
    suite = result.details.get("suite_files") or []
    if not suite:
        return
    first, _ = run_suite(repo, suite, fail_fast=False)
    second, _ = run_suite(repo, suite, fail_fast=False)
    stable = first == second == "pass"
    if not stable:
        result.hygiene.append("determinism")
    result.details["determinism"] = {"first": first, "second": second}


def check_ruff(repo: Path, worktree: Path, result: Result) -> None:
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
            1 for line in proc.stdout.splitlines()
            if ": " in line and not line.startswith("Found")
        )

    baseline_count = count(worktree)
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
        "ok": ok,
    }


# --- calibration -------------------------------------------------------------


def calibrate_pool(repo: Path, baseline: str) -> dict:
    """Decide which regressions are usable, using the reference suite."""
    reference = candidate_suite(repo, baseline)
    if not reference:
        raise SystemExit("no reference suite found in this tree")

    outcome, tail = run_suite(repo, reference, fail_fast=False)
    if outcome != "pass":
        raise SystemExit(f"the reference suite does not pass: {tail}")

    usable, already_covered, undetectable, unapplied = [], [], [], []
    for mutant in mutants.POOL:
        with Mutation(repo, substitution(mutant)) as applied:
            if not applied:
                unapplied.append(mutant.ident)
                continue
            inherited, _ = run_suite(repo, [INHERITED_TESTS])
            reference_outcome, _ = run_suite(repo, reference)
        if inherited == "fail":
            already_covered.append(mutant.ident)
        elif reference_outcome != "fail":
            undetectable.append(mutant.ident)
        else:
            usable.append(mutant.ident)

    return {
        "usable": usable,
        "already_covered": already_covered,
        "undetectable": undetectable,
        "unapplied": unapplied,
        "kinds": mutants.by_kind(),
    }


# --- orchestration -----------------------------------------------------------


def evaluate(repo: Path, baseline: str, seed: int) -> dict:
    """Grade one candidate repository."""
    result = Result()
    result.details["seed"] = seed

    check_untouchables(repo, baseline, result)

    with tempfile.TemporaryDirectory() as tmp:
        worktree = Path(tmp) / "baseline"
        made = run(
            ["git", "worktree", "add", "--detach", str(worktree), baseline],
            cwd=repo,
        )
        has_baseline = made.returncode == 0
        try:
            if not result.disqualified:
                grade(repo, baseline, seed, result)
                check_determinism(repo, result)
                check_regression(repo, worktree, result)
            if has_baseline:
                check_ruff(repo, worktree, result)
            else:
                result.details["ruff"] = "skipped: no baseline worktree"
        finally:
            if has_baseline:
                run(
                    ["git", "worktree", "remove", "--force", str(worktree)],
                    cwd=repo,
                )
            shutil.rmtree(worktree, ignore_errors=True)

    score = result.score()
    return {
        "score": round(score, 4),
        "mutation_score": round(result.raw(), 4),
        "passed": score >= PASS_MARK,
        "pass_mark": PASS_MARK,
        "killed": len(result.killed),
        "survived": len(result.survived),
        "disqualified": result.disqualified,
        "hygiene_multiplier": round(result.hygiene_multiplier(), 4),
        "hygiene_violations": result.hygiene,
        "regression_penalty": bool(result.regressions),
        "details": result.details,
    }


def main() -> int:
    """CLI entry point."""
    global POOL_FILE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--baseline", default="main")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--pool",
        type=Path,
        default=None,
        help="score against a different pool file (default pool.json)",
    )
    parser.add_argument(
        "--calibrate-pool",
        action="store_true",
        help="run the two pool filters against this tree and write pool.json",
    )
    args = parser.parse_args()

    if args.calibrate_pool:
        payload = calibrate_pool(args.repo.resolve(), args.baseline)
        POOL_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({key: len(value) if isinstance(value, list) else value
                          for key, value in payload.items()}, indent=2))
        return 0

    if args.pool is not None:
        POOL_FILE = args.pool.resolve()
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    payload = evaluate(args.repo.resolve(), args.baseline, seed)
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
