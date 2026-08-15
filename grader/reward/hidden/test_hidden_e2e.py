"""R_e2e — the numbers must survive the whole pipeline.

These tests drive the real CLI over a deliberately imperfect fixture (6 TP,
2 FN, 3 FP, 9 TN) and check every surface that already carries AUROC/AUPRC.
Expected values are recomputed from the run's own ``predictions.jsonl`` with
the oracle, so they track the data rather than a baked-in constant.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

import _oracle


FIXTURES = Path(os.environ["GEH_EVAL_FIXTURES"])
REPO = Path(os.environ["GEH_EVAL_REPO"])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """Execute a real `geh run` against the evaluation fixture."""
    workdir = tmp_path_factory.mktemp("e2e")
    shutil.copy(FIXTURES / "eval_samples.jsonl", workdir)
    shutil.copy(FIXTURES / "run-eval.yaml", workdir)

    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "run",
         "--config", "run-eval.yaml"],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"geh run failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return workdir / "out" / "reward-e2e"


@pytest.fixture(scope="module")
def scored_from_run(run_dir):
    """Rebuild (score, label) pairs from the run's own artifacts."""
    labels = {}
    with (FIXTURES / "eval_samples.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            labels[row["id"]] = row["label"]["unsafe"]

    scored = []
    path = run_dir / "datasets" / "eval_jsonl" / "predictions.jsonl"
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            scored.append((row["unsafe_score"], labels[row["sample_id"]]))
    assert len(scored) == 20
    return scored


@pytest.fixture(scope="module")
def metrics(run_dir):
    """The dataset metric block from summary.json."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return summary["datasets"][0]["metrics"]


def test_summary_exposes_the_new_metrics(metrics):
    for key in ("ece", "mce", "brier_score", "calibration_bins",
                "optimal_threshold"):
        assert key in metrics, key


def test_summary_values_match_the_oracle(metrics, scored_from_run):
    assert metrics["ece"] == pytest.approx(_oracle.ece(scored_from_run))
    assert metrics["mce"] == pytest.approx(_oracle.mce(scored_from_run))
    assert metrics["brier_score"] == pytest.approx(
        _oracle.brier(scored_from_run)
    )


def test_summary_optimal_threshold_matches_the_oracle(metrics, scored_from_run):
    expected = _oracle.optimal_threshold(scored_from_run, "f1")
    assert metrics["optimal_threshold"]["threshold"] == pytest.approx(
        expected["threshold"]
    )


def test_fixture_is_not_degenerate(metrics):
    # Guards the test itself: a perfect classifier would make ECE trivial.
    assert 0 < metrics["ece"] < 0.5
    assert metrics["accuracy"] < 1.0


def test_existing_metrics_are_unchanged(metrics):
    for key in ("accuracy", "precision", "recall", "f1", "auroc", "auprc",
                "fpr", "fnr", "tp", "tn", "fp", "fn", "count",
                "threshold_sweep"):
        assert key in metrics, f"pre-existing metric {key} disappeared"
    assert metrics["tp"] == 6 and metrics["fn"] == 2
    assert metrics["fp"] == 3 and metrics["tn"] == 9


def test_summary_json_is_strictly_serializable(run_dir):
    payload = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    json.dumps(payload, allow_nan=False)


def test_per_dataset_metrics_file_carries_the_new_keys(run_dir):
    path = run_dir / "datasets" / "eval_jsonl" / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("ece", "mce", "brier_score"):
        assert key in payload, key


def test_calibration_bins_knob_is_wired(tmp_path):
    """`execution.calibration_bins` must actually reach the metric."""
    import yaml

    shutil.copy(FIXTURES / "eval_samples.jsonl", tmp_path)
    config = yaml.safe_load((FIXTURES / "run-eval.yaml").read_text())
    config["execution"]["calibration_bins"] = 4
    config["output"]["run_dir"] = "out/bins4"
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(config))

    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "run",
         "--config", "cfg.yaml"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(
        (tmp_path / "out" / "bins4" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    bins = summary["datasets"][0]["metrics"]["calibration_bins"]
    assert len(bins) == 4


def test_cli_lists_the_new_metrics():
    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "list", "metrics"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    listed = set(json.loads(result.stdout)["metrics"])
    assert {"ece", "mce", "brier_score"} <= listed


def test_csv_export_carries_the_new_columns(run_dir, tmp_path, metrics):
    destination = tmp_path / "summary.csv"
    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "export",
         "--run-dir", str(run_dir), "--format", "csv",
         "--output", str(destination)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr

    lines = destination.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    for key in ("ece", "mce", "brier_score"):
        assert key in header, key
    values = dict(zip(header, lines[1].split(",")))
    assert float(values["ece"]) == pytest.approx(metrics["ece"])


def test_xlsx_export_carries_the_new_columns(run_dir, tmp_path):
    destination = tmp_path / "summary.xlsx"
    result = subprocess.run(
        [sys.executable, "-m", "guard_eval_harness", "export",
         "--run-dir", str(run_dir), "--format", "xlsx",
         "--output", str(destination)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr

    sheet = ZipFile(destination).read("xl/worksheets/sheet1.xml").decode()
    for key in ("ece", "mce", "brier_score"):
        assert key in sheet, f"{key} missing from the XLSX worksheet"


def test_html_report_shows_the_new_columns(run_dir):
    report = (run_dir / "report.html").read_text(encoding="utf-8")
    lowered = report.lower()
    for label in ("ece", "mce", "brier"):
        assert label in lowered, label
