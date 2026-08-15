#!/usr/bin/env python3
"""Create one isolated working copy per model run.

Each run needs its own checkout *and* its own virtualenv. A shared editable
install resolves ``guard_eval_harness`` to whichever tree it was installed
from, so fifteen agents editing fifteen copies against one install would all
be importing the same code and silently corrupting each other's results.

Layout produced:

    runs/candidates/<tier>-<n>/          clone of task-repo, branch `candidate`
    runs/candidates/<tier>-<n>/.venv/    that copy installed editable

`main` is left untouched in every clone so the evaluator can diff against it
and materialize a baseline worktree, regardless of whether the agent commits.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = ROOT / "grader" / "task-repo"
BUNDLE = ROOT / "grader" / "task-repo-all-branches.bundle"
CANDIDATES = HERE / "candidates"

TIERS = {
    "opus5": 5,
    "sonnet5": 5,
    "haiku45": 5,
}

# scikit-learn/numpy back the evaluator's oracle. They are deliberately absent
# from the repository's own dependencies, and the reward checks that the
# candidate never imports them under src/.
EVAL_EXTRAS = ["scikit-learn>=1.4", "numpy>=1.26"]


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


def build(name: str) -> Path:
    """Create one candidate working copy."""
    target = CANDIDATES / name
    _force_remove(target)

    # `--single-branch` plus dropping the remote is not tidiness: a plain
    # clone carries origin/reference-solution and every synthetic branch with
    # it, so one `git log --all` would hand the agent the answer key.
    sh(["git", "clone", "--quiet", "--single-branch", "--branch", "main",
        str(SOURCE), str(target)])
    sh(["git", "remote", "remove", "origin"], cwd=target)
    sh(["git", "reflog", "expire", "--expire=now", "--all"], cwd=target)
    sh(["git", "gc", "--prune=now", "--quiet"], cwd=target)

    refs = sh(["git", "for-each-ref", "--format=%(refname)"], cwd=target)
    leaked = [
        line for line in refs.stdout.split()
        if line not in {"refs/heads/main"}
    ]
    if leaked:
        raise SystemExit(f"{name}: unexpected refs survived: {leaked}")

    # Work on a branch so `main` stays pinned at the starting state even if
    # the agent commits.
    sh(["git", "checkout", "--quiet", "-b", "candidate"], cwd=target)

    venv = target / ".venv"
    sh([sys.executable, "-m", "venv", str(venv)])
    python = venv / "Scripts" / "python.exe"
    if not python.exists():
        python = venv / "bin" / "python"

    sh([str(python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
    sh([str(python), "-m", "pip", "install", "--quiet", "-e", ".[dev,report]"],
       cwd=target)
    sh([str(python), "-m", "pip", "install", "--quiet", *EVAL_EXTRAS])
    return target


def ensure_source() -> None:
    """Materialize the master repository if only the bundle is present.

    A fresh clone of the deliverable ships every branch as a git bundle rather
    than as a working copy, because a nested checkout would be recorded as a
    broken gitlink. Restore it on first use so this script works straight out
    of the clone.
    """
    if SOURCE.exists():
        return
    if not BUNDLE.exists():
        raise SystemExit(
            f"neither {SOURCE} nor {BUNDLE} is present; nothing to clone from"
        )
    print(f"restoring {SOURCE.name} from the bundle", flush=True)
    sh(["git", "clone", "--quiet", str(BUNDLE), str(SOURCE)])
    # `git clone` from a bundle leaves every branch under refs/remotes/origin;
    # give each one a local name so `--branch main` and friends resolve.
    listing = sh(
        ["git", "for-each-ref", "--format=%(refname:short)",
         "refs/remotes/origin"],
        cwd=SOURCE,
    )
    for remote_ref in listing.stdout.split():
        local = remote_ref.split("origin/", 1)[-1]
        if local in {"HEAD", ""}:
            continue
        subprocess.run(
            ["git", "branch", "--force", local, remote_ref],
            cwd=SOURCE, capture_output=True, text=True,
        )


def main() -> int:
    """Build every candidate directory."""
    ensure_source()
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    names = [
        f"{tier}-{index}"
        for tier, count in TIERS.items()
        for index in range(1, count + 1)
    ]
    for position, name in enumerate(names, start=1):
        started = time.perf_counter()
        build(name)
        elapsed = time.perf_counter() - started
        print(f"[{position}/{len(names)}] {name}  ({elapsed:.0f}s)", flush=True)
    print("all candidates ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
