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
