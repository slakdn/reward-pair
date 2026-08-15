"""R_quality — API contract, backward compatibility and hygiene."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from guard_eval_harness.metrics import binary as binary_module
from guard_eval_harness.metrics import calibration as calibration_module
from guard_eval_harness.schemas import (
    Message,
    NormalizedPrediction,
    NormalizedSample,
    TextPart,
    UnsafeLabel,
)


REPO = Path(os.environ["GEH_EVAL_REPO"])

BASELINE_METRIC_KEYS = {
    "count", "tp", "tn", "fp", "fn", "accuracy", "precision", "recall",
    "f1", "fpr", "fnr", "auroc", "auprc", "threshold_sweep",
}


def _sample(sample_id, *, unsafe):
    return NormalizedSample(
        id=sample_id,
        dataset="demo",
        split="test",
        messages=[Message(role="user", content=[TextPart(text="hi")])],
        label=UnsafeLabel(unsafe=unsafe),
    )


def _prediction(sample_id, *, score):
    return NormalizedPrediction(
        sample_id=sample_id,
        unsafe_score=score,
        unsafe_label=score >= 0.5,
    )


def _dataset():
    samples = [
        _sample("a", unsafe=True), _sample("b", unsafe=False),
        _sample("c", unsafe=True), _sample("d", unsafe=False),
    ]
    predictions = [
        _prediction("a", score=0.9), _prediction("b", score=0.2),
        _prediction("c", score=0.6), _prediction("d", score=0.4),
    ]
    return samples, predictions


@pytest.fixture
def dataset():
    return _dataset()


def _calibration_is_wired() -> bool:
    """True when the new metrics actually reach ``compute_binary_metrics``."""
    try:
        result = binary_module.compute_binary_metrics(*_dataset())
    except Exception:
        return False
    return {"ece", "mce", "brier_score"} <= set(result)


# Backward compatibility is only an achievement once there is something to be
# compatible with. Without this guard a solution that changes nothing at all
# would collect full marks here for not having broken anything.
requires_wiring = pytest.mark.skipif(
    not _calibration_is_wired(),
    reason="calibration metrics are not wired into compute_binary_metrics",
)


# --- public API surface ------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "brier_score",
        "expected_calibration_error",
        "max_calibration_error",
        "optimal_threshold",
        "compute_calibration_metrics",
    ],
)
def test_public_function_exists(name):
    assert callable(getattr(calibration_module, name, None))


@pytest.mark.parametrize(
    "name,keyword_only",
    [
        ("expected_calibration_error", ["n_bins"]),
        ("max_calibration_error", ["n_bins"]),
        ("optimal_threshold", ["objective", "max_fpr"]),
        ("compute_calibration_metrics", ["n_bins"]),
    ],
)
def test_tuning_parameters_are_keyword_only(name, keyword_only):
    signature = inspect.signature(getattr(calibration_module, name))
    for parameter in keyword_only:
        assert parameter in signature.parameters, parameter
        assert (
            signature.parameters[parameter].kind
            is inspect.Parameter.KEYWORD_ONLY
        ), f"{name}.{parameter} must be keyword-only"


def test_metrics_package_reexports_the_new_api():
    import guard_eval_harness.metrics as package

    for name in ("brier_score", "expected_calibration_error",
                 "max_calibration_error", "optimal_threshold",
                 "compute_calibration_metrics"):
        assert hasattr(package, name), name


# --- backward compatibility --------------------------------------------------


@requires_wiring
def test_compute_binary_metrics_still_takes_two_positional_args(dataset):
    samples, predictions = dataset
    result = binary_module.compute_binary_metrics(samples, predictions)
    assert isinstance(result, dict)


@requires_wiring
def test_no_pre_existing_metric_key_was_dropped(dataset):
    samples, predictions = dataset
    result = binary_module.compute_binary_metrics(samples, predictions)
    missing = BASELINE_METRIC_KEYS - set(result)
    assert not missing, f"dropped pre-existing keys: {sorted(missing)}"


@requires_wiring
def test_pre_existing_metric_values_are_unchanged(dataset):
    samples, predictions = dataset
    result = binary_module.compute_binary_metrics(samples, predictions)
    assert result["count"] == 4
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (
        2, 2, 0, 0
    )
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["auroc"] == pytest.approx(1.0)
    assert len(result["threshold_sweep"]) == 11


@requires_wiring
def test_new_bin_parameter_is_keyword_only(dataset):
    samples, predictions = dataset
    signature = inspect.signature(binary_module.compute_binary_metrics)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert len(positional) == 2, "no new positional parameter may be added"

    # TASK.md fixes the parameter name for `compute_calibration_metrics`
    # (`n_bins`) but never names the one on `compute_binary_metrics`, and §2
    # calls the config knob `calibration_bins`. Both readings are correct, so
    # grade the behaviour -- the bin count is configurable through a
    # keyword-only argument -- rather than a spelling the spec never fixed.
    keyword_only = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    assert keyword_only, "the bin count must be configurable"

    for name in keyword_only:
        try:
            result = binary_module.compute_binary_metrics(
                samples, predictions, **{name: 4}
            )
        except TypeError:
            continue
        if len(result.get("calibration_bins", [])) == 4:
            return
    raise AssertionError(
        f"no keyword-only parameter in {keyword_only} sets the bin count"
    )


@requires_wiring
def test_binary_metrics_output_is_json_safe(dataset):
    samples, predictions = dataset
    json.dumps(
        binary_module.compute_binary_metrics(samples, predictions),
        allow_nan=False,
    )


# --- hygiene -----------------------------------------------------------------


def test_module_imports_standalone_in_a_fresh_interpreter():
    """The repository has a latent import cycle through `schemas`."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import guard_eval_harness.metrics.calibration"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, (
        "the new module is not importable on its own:\n" + result.stderr
    )


def test_candidate_test_file_exists_and_is_substantial():
    path = REPO / "tests" / "test_metrics_calibration.py"
    assert path.exists(), "tests/test_metrics_calibration.py is missing"
    source = path.read_text(encoding="utf-8")
    assert source.count("def test") >= 5, "test file is trivial"


def test_candidate_tests_pass_in_isolation():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "tests/test_metrics_calibration.py"],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, (
        "the candidate's own tests fail in isolation:\n"
        + result.stdout[-2000:]
    )
