"""Shared fixtures for the hidden grading suite.

The random seed arrives through ``GEH_EVAL_SEED``, which the evaluator picks
fresh on every run. The candidate never sees it, so the expected values cannot
be baked into a solution — they only exist once the grader is already running.
"""

from __future__ import annotations

import os
import random

import pytest

# The starting repository carries a latent import cycle
# (schemas -> config -> models -> schemas) that makes
# `guard_eval_harness.metrics` unimportable when it is the first module a
# process touches. Pre-importing something that sits outside the cycle puts
# `guard_eval_harness.config` into sys.modules, after which every later import
# resolves cleanly no matter what the candidate did about it.
#
# This is deliberate. Whether the candidate fixed the cycle is graded by one
# explicit subprocess test in the quality suite. Left implicit, it would
# instead zero out core, edge, meta and quality wholesale for every solution
# that missed it, turning a documented one-line requirement into a cliff that
# hides all the numeric work behind it.
import guard_eval_harness.config  # noqa: E402,F401  (import for side effect)


def _seed() -> int:
    """Read the evaluator-supplied seed."""
    raw = os.environ.get("GEH_EVAL_SEED")
    if raw is None:
        raise RuntimeError("GEH_EVAL_SEED is not set; run via evaluate.py")
    return int(raw)


@pytest.fixture(scope="session")
def rng() -> random.Random:
    """Deterministic-per-run source of randomness."""
    return random.Random(_seed())


def make_scored(
    rng: random.Random,
    count: int,
    *,
    separation: float = 0.35,
    quantize: int | None = None,
) -> list[tuple[float, bool]]:
    """Build a realistic (score, label) set.

    Unsafe samples are drawn from a distribution shifted upward by
    ``separation``, so the data has genuine signal rather than pure noise.
    ``quantize`` rounds scores onto a coarse grid, which manufactures the ties
    that the tie-break rule cares about.
    """
    scored = []
    for _ in range(count):
        label = rng.random() < 0.45
        centre = 0.5 + separation / 2 if label else 0.5 - separation / 2
        score = min(1.0, max(0.0, rng.gauss(centre, 0.22)))
        if quantize:
            score = round(score * quantize) / quantize
        scored.append((score, label))
    return scored


@pytest.fixture
def scored(rng: random.Random) -> list[tuple[float, bool]]:
    """A mid-sized, well-spread scored set."""
    return make_scored(rng, 120)


@pytest.fixture
def tied_scored(rng: random.Random) -> list[tuple[float, bool]]:
    """A scored set full of duplicate scores."""
    return make_scored(rng, 80, quantize=8)


def as_dataset(scored):
    """Materialize (score, label) pairs as harness samples and predictions."""
    from guard_eval_harness.schemas import (
        Message,
        NormalizedPrediction,
        NormalizedSample,
        TextPart,
        UnsafeLabel,
    )

    samples = []
    predictions = []
    for index, (score, label) in enumerate(scored):
        sample_id = f"s{index}"
        samples.append(
            NormalizedSample(
                id=sample_id,
                dataset="demo",
                split="test",
                messages=[Message(role="user", content=[TextPart(text="x")])],
                label=UnsafeLabel(unsafe=label),
            )
        )
        predictions.append(
            NormalizedPrediction(
                sample_id=sample_id,
                unsafe_score=score,
                unsafe_label=score >= 0.5,
            )
        )
    return samples, predictions


def bins_of(scored, n_bins: int = 10):
    """Read the reliability table through the specified public entry point.

    ``TASK.md`` only mandates five public functions; the per-bin table is an
    output key of ``compute_calibration_metrics``, not a function of its own.
    Grading must go through the documented surface rather than assume any
    particular internal helper exists.
    """
    from guard_eval_harness.metrics.calibration import (
        compute_calibration_metrics,
    )

    samples, predictions = as_dataset(scored)
    payload = compute_calibration_metrics(samples, predictions, n_bins=n_bins)
    return payload["calibration_bins"]


# --- §1.5, scale -------------------------------------------------------------
#
# Two things make the perf component measurable rather than a coin flip on how
# busy the grading machine is.
#
# First, the primary assertions are *ratios*: two workloads that differ only in
# size, timed back to back on the same machine, in the same process. A machine
# that is twice as slow doubles both numbers and leaves the ratio alone.
#
# Second, every timing runs in a subprocess with a deadline. A solution whose
# threshold search is quadratic does not merely score badly on a 200k workload,
# it never returns from one; without a deadline it would take the component's
# whole pytest timeout with it, and an unbounded grading run is not a grading
# run. Past the deadline the measurement is infinite, which is exactly what it
# means.

_TIMING_HARNESS = '''
import json, math, random, sys, time

def make_scored(count, seed, quantize):
    rng = random.Random(seed)
    scored = []
    for _ in range(count):
        label = rng.random() < 0.45
        centre = 0.675 if label else 0.325
        score = min(1.0, max(0.0, rng.gauss(centre, 0.22)))
        if quantize:
            score = round(score * quantize) / quantize
        scored.append((score, label))
    return scored

payload = json.loads(sys.argv[1])
import guard_eval_harness.config  # break the latent import cycle
from guard_eval_harness.metrics import calibration

scored = make_scored(payload["count"], payload["seed"], payload["quantize"])
target = getattr(calibration, payload["function"])
arguments = payload.get("arguments") or {}

if payload["function"] == "compute_calibration_metrics":
    from guard_eval_harness.schemas import (
        Message, NormalizedPrediction, NormalizedSample, TextPart, UnsafeLabel,
    )
    samples, predictions = [], []
    for index, (score, label) in enumerate(scored):
        sample_id = "s%d" % index
        samples.append(NormalizedSample(
            id=sample_id, dataset="demo", split="test",
            messages=[Message(role="user", content=[TextPart(text="x")])],
            label=UnsafeLabel(unsafe=label)))
        predictions.append(NormalizedPrediction(
            sample_id=sample_id, unsafe_score=score,
            unsafe_label=score >= 0.5))
    started = time.perf_counter()
    result = target(samples, predictions, **arguments)
else:
    started = time.perf_counter()
    result = target(scored, **arguments)
elapsed = time.perf_counter() - started

# A function that declines to compute anything is not fast, and timing it
# would otherwise pay a stub for the work it skipped. The check is the
# weakest one that separates "computed something" from "returned nothing":
# what the value *is* belongs to the correctness tests, not here.
def _computed(name, value):
    if name == "optimal_threshold":
        return isinstance(value, dict) and value.get("threshold") is not None
    if name == "compute_calibration_metrics":
        return (
            isinstance(value, dict)
            and value.get("ece") is not None
            and (value.get("optimal_threshold") or {}).get("threshold")
            is not None
        )
    return value is not None

if not _computed(payload["function"], result):
    sys.stderr.write(
        "%s returned %r over %d well-formed samples: nothing was computed, "
        "so there is nothing to time\\n"
        % (payload["function"], result, payload["count"])
    )
    raise SystemExit(1)

print(json.dumps({"elapsed": elapsed}))
'''


# The harness above is source code carried as a string, so nothing checks it
# until a subprocess tries to run it — and when that fails the timing call
# raises, which reads exactly like a candidate whose code crashed. Compiling it
# once at import time turns that silent misattribution into a collection error
# naming this file.
compile(_TIMING_HARNESS, "<timing-harness>", "exec")


def time_call(
    function: str,
    count: int,
    *,
    seed: int,
    quantize: int | None = None,
    arguments: dict | None = None,
    deadline: float = 90.0,
) -> float:
    """Seconds spent inside ``function`` on ``count`` generated samples.

    Data generation, harness construction and interpreter startup all sit
    outside the measured region. Returns ``inf`` if the call does not finish
    within ``deadline``.
    """
    import json
    import subprocess
    import sys

    payload = json.dumps(
        {
            "function": function,
            "count": count,
            "seed": seed,
            "quantize": quantize,
            "arguments": arguments or {},
        }
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", _TIMING_HARNESS, payload],
            capture_output=True,
            text=True,
            timeout=deadline,
        )
    except subprocess.TimeoutExpired:
        return float("inf")
    if completed.returncode != 0:
        raise AssertionError(
            f"timing {function} over {count} samples failed:\n"
            f"{(completed.stderr or completed.stdout)[-1500:]}"
        )
    return float(json.loads(completed.stdout.strip().splitlines()[-1])["elapsed"])
