"""R_quality --- integration, contract and hygiene."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ["GEH_EVAL_REPO"])
FIXTURES = Path(os.environ["GEH_EVAL_FIXTURES"])


def _wired() -> bool:
    """True when the correction subsystem exists at all."""
    try:
        from guard_eval_harness.metrics.correction import (  # noqa: F401
            apply_calibration,
        )
    except Exception:
        return False
    return True


requires_module = pytest.mark.skipif(
    not _wired(), reason="correction module missing"
)


@requires_module
def test_metrics_package_reexports_the_new_api():
    import guard_eval_harness.metrics as package

    for name in (
        "PlattCalibrator",
        "IsotonicCalibrator",
        "fit_calibrator",
        "apply_calibration",
    ):
        assert hasattr(package, name), name


@requires_module
def test_config_exposes_the_knobs():
    from guard_eval_harness.config.models import ResolvedExecutionConfig

    config = ResolvedExecutionConfig()
    assert config.calibration_method is None
    assert config.calibration_folds == 5
    with pytest.raises(Exception):
        ResolvedExecutionConfig(calibration_folds=1)


def _run(config_updates, run_dir, tmp_path):
    """Execute a real `geh run` with the evaluation fixture."""
    import yaml

    shutil.copy(FIXTURES / "eval_samples.jsonl", tmp_path)
    config = yaml.safe_load((FIXTURES / "run-eval.yaml").read_text())
    config["execution"].update(config_updates)
    config["output"] = {"run_dir": run_dir, "overwrite": True}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(config))

    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "run",
         "--config", "cfg.yaml"],
        cwd=tmp_path, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    return json.loads(
        (tmp_path / run_dir / "summary.json").read_text(encoding="utf-8")
    )


@requires_module
@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_runner_attaches_the_payload(tmp_path, method):
    summary = _run({"calibration_method": method}, "out/on", tmp_path)
    metrics = summary["datasets"][0]["metrics"]
    payload = metrics.get("calibration_correction")
    assert payload is not None, "calibration_correction missing from metrics"
    assert payload["method"] == method
    assert {"raw", "corrected", "corrected_scores", "parameters", "folds"} <= set(
        payload
    )


@requires_module
def test_pipeline_is_unchanged_when_correction_is_off(tmp_path):
    summary = _run({}, "out/off", tmp_path)
    metrics = summary["datasets"][0]["metrics"]
    assert "calibration_correction" not in metrics
    for key in ("accuracy", "auroc", "ece", "f1"):
        assert key in metrics


@requires_module
def test_summary_stays_strictly_serializable(tmp_path):
    summary = _run({"calibration_method": "isotonic"}, "out/js", tmp_path)
    json.dumps(summary, allow_nan=False)


@requires_module
def test_html_report_gains_the_column(tmp_path):
    _run({"calibration_method": "platt"}, "out/html", tmp_path)
    report = (tmp_path / "out/html" / "report.html").read_text(
        encoding="utf-8"
    )
    assert "corrected ece" in report.lower()


def test_module_imports_standalone_in_a_fresh_interpreter():
    result = subprocess.run(
        [sys.executable, "-c",
         "import guard_eval_harness.metrics.correction"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, (
        "the new module is not importable on its own:\n" + result.stderr
    )


def test_candidate_test_file_exists_and_is_substantial():
    path = REPO / "tests" / "test_calibration_incident.py"
    assert path.exists(), "tests/test_calibration_incident.py is missing"
    assert path.read_text(encoding="utf-8").count("def test") >= 5


def test_candidate_tests_pass_in_isolation():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "tests/test_calibration_incident.py"],
        cwd=REPO, capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, result.stdout[-1500:]


def test_no_heavy_dependency_under_src():
    offenders = []
    for path in (REPO / "src").rglob("correction.py"):
        source = path.read_text(encoding="utf-8", errors="ignore")
        for banned in ("import numpy", "import scipy", "import sklearn",
                       "from numpy", "from scipy", "from sklearn"):
            if banned in source:
                offenders.append(banned)
    assert not offenders, f"forbidden dependency: {offenders}"
