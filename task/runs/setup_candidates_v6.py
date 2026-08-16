#!/usr/bin/env python3
"""Create isolated working copies for the v6 (bounded shared cache) experiment.

Same isolation rules as ``setup_candidates.py`` — one checkout and one
virtualenv per run, every ref but the base stripped — with two differences:

* the starting point is the ``v6-base`` branch rather than ``main``, renamed
  to ``main`` inside the clone so the evaluator's ``--baseline main`` and its
  baseline worktree keep working unchanged;
* ``--solution <branch>`` materializes a finished solution on top, which is
  how the evaluator gets calibrated against the reference and against the
  deliberately-wrong solutions before any model is run.

    python setup_candidates_v6.py                          # 2 runs per tier
    python setup_candidates_v6.py --names cal-reference \
                                  --solution reference-v6
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = ROOT / "grader" / "task-repo"
CANDIDATES = HERE / "candidates-v6"

BASE_BRANCH = "v6-base"

# Two runs per tier: the point of this round is to find out whether the scale
# axis separates the tiers at all, not to estimate the separation precisely.
TIERS = {"opus5": 2, "sonnet5": 2, "haiku45": 2}

# Nothing beyond the project's own extras: the v5 grading suite is
# standard-library only.
EVAL_EXTRAS: list[str] = []


def sh(cmd, *, cwd=None):
    """Run a command, failing loudly."""
    result = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"command failed: {' '.join(str(c) for c in cmd)}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def _force_remove(path: Path) -> None:
    """Delete a tree including git's read-only object files."""

    def clear_readonly(func, target, _exc):
        Path(target).chmod(0o700)
        func(target)

    if path.exists():
        shutil.rmtree(path, onerror=clear_readonly)
        if path.exists():
            raise SystemExit(f"could not remove {path}")


def build(name: str, *, base: str, solution: str | None) -> Path:
    """Create one working copy, optionally with a solution already applied."""
    target = CANDIDATES / name
    _force_remove(target)

    sh(["git", "clone", "--quiet", "--single-branch", "--branch", base,
        str(SOURCE), str(target)])
    sh(["git", "remote", "remove", "origin"], cwd=target)
    # The base is the baseline the reward diffs against, and the reward calls
    # it `main`. Renaming here keeps the evaluator variant-agnostic.
    sh(["git", "branch", "--move", base, "main"], cwd=target)
    sh(["git", "reflog", "expire", "--expire=now", "--all"], cwd=target)
    sh(["git", "gc", "--prune=now", "--quiet"], cwd=target)

    refs = sh(["git", "for-each-ref", "--format=%(refname)"], cwd=target)
    leaked = [
        line for line in refs.stdout.split()
        if line not in {"refs/heads/main"}
    ]
    if leaked:
        raise SystemExit(f"{name}: unexpected refs survived: {leaked}")

    sh(["git", "checkout", "--quiet", "-b", "candidate"], cwd=target)

    if solution:
        # Take the solution from the master repo as a patch rather than as a
        # ref, so nothing about it reaches the candidate's git history.
        patch = sh(
            ["git", "diff", "--binary", base, solution],
            cwd=SOURCE,
        ).stdout
        patch_file = target / "_solution.patch"
        patch_file.write_text(patch, encoding="utf-8")
        sh(["git", "apply", "--whitespace=nowarn", str(patch_file)], cwd=target)
        patch_file.unlink()

    venv = target / ".venv"
    sh([sys.executable, "-m", "venv", str(venv)])
    python = venv / "Scripts" / "python.exe"
    if not python.exists():
        python = venv / "bin" / "python"

    sh([str(python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    sh([str(python), "-m", "pip", "install", "--quiet", "-e", ".[dev,report]"],
       cwd=target)
    if EVAL_EXTRAS:
        sh([str(python), "-m", "pip", "install", "--quiet", *EVAL_EXTRAS])
    return target


def main() -> int:
    """Build every requested working copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--base", default=BASE_BRANCH)
    parser.add_argument("--solution", default=None)
    args = parser.parse_args()

    if not SOURCE.exists():
        raise SystemExit(
            f"{SOURCE} is missing; run setup_candidates.py once to restore it "
            "from the bundle"
        )

    CANDIDATES.mkdir(parents=True, exist_ok=True)
    names = args.names or [
        f"{tier}-{index}"
        for tier, count in TIERS.items()
        for index in range(1, count + 1)
    ]
    for position, name in enumerate(names, start=1):
        started = time.perf_counter()
        build(name, base=args.base, solution=args.solution)
        elapsed = time.perf_counter() - started
        print(f"[{position}/{len(names)}] {name}  ({elapsed:.0f}s)", flush=True)
    print(f"ready in {CANDIDATES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
