"""R_edge --- degenerate training sets, serialization, determinism."""

from __future__ import annotations

import json

import pytest

from conftest import GRID, calibrators, make_pairs


DEGENERATE = {
    "all unsafe": [(0.3, True), (0.7, True)],
    "all safe": [(0.3, False), (0.7, False)],
    "single sample": [(0.5, False)],
    "identical scores": [(0.5, True), (0.5, False), (0.5, True)],
    "two identical rows": [(0.4, True), (0.4, True)],
    "extreme scores": [(0.0, False), (1.0, True)],
}


@pytest.mark.parametrize("method", ["platt", "isotonic"])
@pytest.mark.parametrize("case", sorted(DEGENERATE))
def test_degenerate_training_still_honours_the_contract(method, case):
    mapped = calibrators()[method]().fit(DEGENERATE[case]).transform(GRID)
    assert all(0.0 <= value <= 1.0 for value in mapped)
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
def test_refit_is_idempotent(rng, method):
    pairs = make_pairs(rng, 150)
    first = calibrators()[method]().fit(pairs)
    second = calibrators()[method]().fit(pairs)
    assert first.transform(GRID) == pytest.approx(second.transform(GRID))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_refit_on_the_same_instance_is_stable(rng, method):
    pairs = make_pairs(rng, 150)
    calibrator = calibrators()[method]().fit(pairs)
    before = calibrator.transform(GRID)
    calibrator.fit(pairs)
    assert calibrator.transform(GRID) == pytest.approx(before)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_fit_is_order_independent(rng, method):
    pairs = make_pairs(rng, 150)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    assert calibrators()[method]().fit(pairs).transform(GRID) == pytest.approx(
        calibrators()[method]().fit(shuffled).transform(GRID)
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_serialization_round_trip(rng, method):
    pairs = make_pairs(rng, 150)
    factory = calibrators()[method]
    fitted = factory().fit(pairs)
    restored = factory.from_dict(fitted.to_dict())
    assert restored.transform(GRID) == pytest.approx(fitted.transform(GRID))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_serialized_payload_is_json_safe(rng, method):
    pairs = make_pairs(rng, 150)
    payload = calibrators()[method]().fit(pairs).to_dict()
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_round_trip_survives_json(rng, method):
    pairs = make_pairs(rng, 150)
    factory = calibrators()[method]
    fitted = factory().fit(pairs)
    payload = json.loads(json.dumps(fitted.to_dict()))
    assert factory.from_dict(payload).transform(GRID) == pytest.approx(
        fitted.transform(GRID)
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_degenerate_fit_is_serializable(method):
    factory = calibrators()[method]
    for case in DEGENERATE.values():
        fitted = factory().fit(case)
        json.dumps(fitted.to_dict(), allow_nan=False)
        assert factory.from_dict(fitted.to_dict()).transform(
            [0.0, 0.5, 1.0]
        ) == pytest.approx(fitted.transform([0.0, 0.5, 1.0]))


def test_factory_rejects_unknown_method(rng):
    from guard_eval_harness.metrics.correction import fit_calibrator

    with pytest.raises(ValueError):
        fit_calibrator("beta", make_pairs(rng, 20))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_factory_returns_a_fitted_corrector(rng, method):
    from guard_eval_harness.metrics.correction import fit_calibrator

    calibrator = fit_calibrator(method, make_pairs(rng, 60))
    assert all(0.0 <= v <= 1.0 for v in calibrator.transform(GRID))


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_transform_accepts_scores_outside_the_training_range(rng, method):
    pairs = [(0.3, False), (0.4, True), (0.6, True)]
    mapped = calibrators()[method]().fit(pairs).transform([0.0, 1.0])
    assert all(0.0 <= value <= 1.0 for value in mapped)
    assert mapped[0] <= mapped[1] + 1e-9
