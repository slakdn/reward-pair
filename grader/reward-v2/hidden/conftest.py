"""Shared fixtures for the v2 (calibration correction) grading suite.

The seed arrives through ``GEH_EVAL_SEED``, chosen fresh on every grading run,
so the training samples the candidate is judged on do not exist while the
solution is being written.
"""

from __future__ import annotations

import os
import random

import pytest

# The repository carries a latent schemas -> config -> models -> schemas cycle.
# Pre-importing a module outside it keeps every later import clean regardless of
# what the candidate did; whether they fixed the cycle is graded by one explicit
# subprocess test, not implicitly by every other component.
import guard_eval_harness.config  # noqa: E402,F401


GRID = [index / 40.0 for index in range(41)]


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


def make_pairs(
    rng: random.Random,
    count: int = 240,
    *,
    skew: float = 1.0,
) -> list[tuple[float, bool]]:
    """A well-ranked but miscalibrated sample.

    ``skew`` bends the scores away from the true probability, which is what a
    corrector has to undo. Ranking is preserved, so AUROC stays put and only
    calibration changes.
    """
    pairs = []
    for _ in range(count):
        unsafe = rng.random() < 0.4
        base = rng.betavariate(5, 2) if unsafe else rng.betavariate(2, 5)
        score = min(1.0, max(0.0, base**skew))
        pairs.append((score, unsafe))
    return pairs


@pytest.fixture
def pairs(rng: random.Random) -> list[tuple[float, bool]]:
    """A mid-sized miscalibrated training set."""
    return make_pairs(rng)


def as_dataset(pairs):
    """Materialize (score, label) pairs as harness samples and predictions."""
    from guard_eval_harness.schemas import (
        Message,
        NormalizedPrediction,
        NormalizedSample,
        TextPart,
        UnsafeLabel,
    )

    samples, predictions = [], []
    for index, (score, label) in enumerate(pairs):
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


def calibrators():
    """The two required corrector classes."""
    from guard_eval_harness.metrics.correction import (
        IsotonicCalibrator,
        PlattCalibrator,
    )

    return {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}
