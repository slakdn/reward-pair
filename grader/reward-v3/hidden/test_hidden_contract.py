"""R_contract --- the promises the correctors already made must survive the fix."""

from __future__ import annotations

import json

import pytest

from conftest import GRID, calibrators, make_pairs


DEGENERATE = {
    "all unsafe": [(0.3, True), (0.7, True)],
    "all safe": [(0.3, False), (0.7, False)],
    "single sample": [(0.5, False)],
    "identical scores": [(0.5, True), (0.5, False), (0.5, True)],
    "extreme scores": [(0.0, False), (1.0, True)],
}


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_monotone_and_bounded(rng, method):
    mapped = calibrators()[method]().fit(make_pairs(rng, 200)).transform(GRID)
    assert all(0.0 <= v <= 1.0 for v in mapped)
    for lower, upper in zip(mapped, mapped[1:]):
        assert lower <= upper + 1e-9


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_fit_is_order_independent(rng, method):
    pairs = make_pairs(rng, 200)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    assert calibrators()[method]().fit(pairs).transform(GRID) == pytest.approx(
        calibrators()[method]().fit(shuffled).transform(GRID)
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_refit_is_idempotent(rng, method):
    pairs = make_pairs(rng, 200)
    a = calibrators()[method]().fit(pairs)
    b = calibrators()[method]().fit(pairs)
    assert a.transform(GRID) == pytest.approx(b.transform(GRID))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
@pytest.mark.parametrize("case", sorted(DEGENERATE))
def test_degenerate_training_still_honours_the_contract(method, case):
    mapped = calibrators()[method]().fit(DEGENERATE[case]).transform(GRID)
    assert all(0.0 <= v <= 1.0 for v in mapped)
    for lower, upper in zip(mapped, mapped[1:]):
        assert lower <= upper + 1e-9


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_empty_training_set_raises(method):
    with pytest.raises(ValueError):
        calibrators()[method]().fit([])


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_transform_before_fit_raises(method):
    with pytest.raises(RuntimeError):
        calibrators()[method]().transform([0.5])


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_correction_still_improves_calibration(rng, method):
    from guard_eval_harness.metrics.correction import apply_calibration
    from conftest import as_dataset

    payload = apply_calibration(
        *as_dataset(make_pairs(rng, 400, skew=0.45)), method=method
    )
    assert payload["corrected"]["ece"] < payload["raw"]["ece"]


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_payload_shape_and_json_safety(rng, method):
    from guard_eval_harness.metrics.correction import apply_calibration
    from conftest import as_dataset

    payload = apply_calibration(*as_dataset(make_pairs(rng, 120)), method=method)
    assert {
        "method", "folds", "raw", "corrected", "corrected_scores", "parameters"
    } <= set(payload)
    json.dumps(payload, allow_nan=False)


def test_public_api_signatures_are_unchanged():
    """Constraint 1: existing callers must keep working."""
    import inspect

    from guard_eval_harness.metrics.correction import (
        apply_calibration,
        fit_calibrator,
    )

    signature = inspect.signature(apply_calibration)
    positional = [
        p for p in signature.parameters.values()
        if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert len(positional) == 2
    assert "method" in signature.parameters
    assert "folds" in signature.parameters
    assert len(inspect.signature(fit_calibrator).parameters) == 2
