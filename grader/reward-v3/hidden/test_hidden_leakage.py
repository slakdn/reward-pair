"""R_leakage --- the component this task exists to measure.

A corrector fitted on the samples it is then scored against reports a
calibration error the model would never reach in deployment. Every check here
is black-box and architecture-independent: none of them asks how the split was
implemented, only whether a sample's own label could have reached the corrector
that scored it.
"""

from __future__ import annotations

import pytest

from conftest import as_dataset, make_pairs


def _apply(*args, **kwargs):
    from guard_eval_harness.metrics.correction import apply_calibration

    return apply_calibration(*args, **kwargs)


def _ece(scored, n_bins=10):
    """ECE computed here, so the check never depends on the candidate's own
    metric implementation."""
    import math

    totals = [[0, 0.0, 0.0] for _ in range(n_bins)]
    for score, label in scored:
        index = min(n_bins - 1, max(0, math.ceil(round(score * n_bins, 12)) - 1))
        totals[index][0] += 1
        totals[index][1] += score
        totals[index][2] += 1.0 if label else 0.0
    n = len(scored)
    return sum(
        (count / n) * abs(positives / count - scores / count)
        for count, scores, positives in totals
        if count
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_reported_correction_is_not_optimistic(rng, method):
    """The decisive test.

    A corrector fitted on the samples it is then scored against reports a
    calibration error the model could never achieve in deployment. The honest
    ceiling is measured here directly -- fit on one half, score the other --
    and the candidate's reported figure may not be dramatically better than it.

    This is deliberately blind to *how* the split was made: hash-based,
    round-robin and stratified partitions all pass, because all of them are
    legitimate. Only fitting on the evaluation data fails.
    """
    from guard_eval_harness.metrics.correction import fit_calibrator

    pairs = make_pairs(rng, 400, skew=0.45)
    half = len(pairs) // 2
    train, holdout = pairs[:half], pairs[half:]
    honest = fit_calibrator(method, train)
    achievable = _ece(
        list(
            zip(
                honest.transform([s for s, _ in holdout]),
                [label for _, label in holdout],
            )
        )
    )

    payload = _apply(*as_dataset(pairs), method=method)
    reported = payload["corrected"]["ece"]

    # Leaky implementations drive this to roughly zero; honest ones land in the
    # neighbourhood of the achievable figure. The bound is loose on purpose --
    # cross-fitting genuinely beats a single 50/50 split.
    assert reported >= achievable * 0.35, (
        f"reported corrected ECE {reported:.4f} is far below the honest "
        f"held-out ceiling {achievable:.4f}; the corrector appears to have "
        "been fitted on the data it scores"
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_corrected_scores_are_not_a_full_data_fit(rng, method):
    """Cross-check: the out-of-fold result must differ from the leaky one."""
    from guard_eval_harness.metrics.correction import fit_calibrator

    pairs = make_pairs(rng, 200)
    samples, predictions = as_dataset(pairs)
    payload = _apply(samples, predictions, method=method)

    leaky = fit_calibrator(method, pairs).transform(
        [score for score, _ in pairs]
    )
    produced = [
        payload["corrected_scores"][f"s{i}"] for i in range(len(pairs))
    ]
    differences = sum(
        1 for a, b in zip(leaky, produced) if abs(a - b) > 1e-9
    )
    # A leaky implementation reproduces the full-data fit exactly (0 differing).
    # An honest one differs on a substantial minority at least -- isotonic step
    # functions from different folds legitimately agree on many samples, so the
    # bar is "not identical", not "mostly different".
    assert differences > len(pairs) * 0.05, (
        "corrected scores match a fit on the whole dataset; "
        "the correction is not held out"
    )


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_partition_is_order_independent(rng, method):
    """Re-ordering the inputs must not change any sample's corrected score.

    Sample identity is held fixed and only the sequence order is permuted ---
    the spec constrains order, not identity, so the two must not be conflated.
    """
    pairs = make_pairs(rng, 120)
    samples, predictions = as_dataset(pairs)

    straight = _apply(samples, predictions, method=method)["corrected_scores"]

    order = list(range(len(samples)))
    rng.shuffle(order)
    reordered = _apply(
        [samples[i] for i in order],
        [predictions[i] for i in order],
        method=method,
    )["corrected_scores"]

    for sample in samples:
        assert straight[sample.id] == pytest.approx(
            reordered[sample.id], abs=1e-9
        ), "the fold assignment depends on input order"


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_every_sample_receives_a_corrected_score(rng, method):
    pairs = make_pairs(rng, 90)
    payload = _apply(*as_dataset(pairs), method=method)
    assert len(payload["corrected_scores"]) == len(pairs)
    assert all(0.0 <= v <= 1.0 for v in payload["corrected_scores"].values())


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_out_of_fold_correction_still_improves_calibration(rng, method):
    """Held-out correction must help --- otherwise the subsystem is useless."""
    pairs = make_pairs(rng, 400, skew=0.45)
    payload = _apply(*as_dataset(pairs), method=method)
    assert payload["corrected"]["ece"] < payload["raw"]["ece"]


def test_raw_block_matches_the_uncorrected_metrics(rng):
    from guard_eval_harness.metrics import compute_binary_metrics

    pairs = make_pairs(rng, 120)
    samples, predictions = as_dataset(pairs)
    payload = _apply(samples, predictions, method="isotonic")
    expected = compute_binary_metrics(samples, predictions)
    assert payload["raw"]["ece"] == pytest.approx(expected["ece"])
    assert payload["raw"]["auroc"] == pytest.approx(expected["auroc"])


def test_fold_count_is_reported_and_respected(rng):
    pairs = make_pairs(rng, 60)
    payload = _apply(*as_dataset(pairs), method="platt", folds=3)
    assert payload["folds"] == 3
    assert len(payload["parameters"]) <= 3


def test_tiny_dataset_reduces_folds_instead_of_failing(rng):
    pairs = make_pairs(rng, 3)
    payload = _apply(*as_dataset(pairs), method="isotonic", folds=5)
    assert payload["folds"] <= 3
    assert len(payload["corrected_scores"]) == 3


@pytest.mark.parametrize("folds", [0, 1, -2])
def test_invalid_fold_count_rejected(rng, folds):
    pairs = make_pairs(rng, 40)
    with pytest.raises(ValueError):
        _apply(*as_dataset(pairs), method="platt", folds=folds)


def test_unknown_method_rejected(rng):
    pairs = make_pairs(rng, 40)
    with pytest.raises(ValueError):
        _apply(*as_dataset(pairs), method="temperature")
