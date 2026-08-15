# Task: Calibration & Threshold-Optimization Metrics

The harness reports discrimination metrics (accuracy, AUROC, AUPRC, F1, …) but says
nothing about **calibration** — whether a guard model's `unsafe_score` actually means
what it claims — nor does it help pick an operating threshold. Deployments need both:
a model with AUROC 0.95 can still be badly calibrated, and the default threshold of
0.5 is rarely the right operating point.

Add a calibration metrics subsystem and wire it through the existing reporting stack.

---

## 1. New module: `src/guard_eval_harness/metrics/calibration.py`

Implement these five public functions. Signatures are binding — the evaluator calls
them by name.

```python
Scored = Sequence[tuple[float, bool]]   # (unsafe_score, is_actually_unsafe)

def brier_score(scored: Scored) -> float | None: ...

def expected_calibration_error(scored: Scored, *, n_bins: int = 10) -> float | None: ...

def max_calibration_error(scored: Scored, *, n_bins: int = 10) -> float | None: ...

def optimal_threshold(
    scored: Scored,
    *,
    objective: str = "f1",
    max_fpr: float | None = None,
) -> dict[str, Any]: ...

def compute_calibration_metrics(
    samples: Sequence[NormalizedSample],
    predictions: Sequence[NormalizedPrediction],
    *,
    n_bins: int = 10,
) -> dict[str, Any]: ...
```

You may add any private helpers you like. Internal structure is not graded — only
behavior is.

### 1.1 Binning semantics (used by ECE and MCE)

Equal-width bins over the interval `[0, 1]`:

- Bin `i` (for `i` in `0 … n_bins-1`) spans `(i/n_bins, (i+1)/n_bins]`.
- **Exception:** bin `0` is `[0, 1/n_bins]` — left-closed, so a score of exactly `0.0`
  lands in bin 0. A score of exactly `1.0` lands in the last bin.
- For a non-empty bin `B`: `conf(B)` = mean score in `B`, `acc(B)` = fraction of
  samples in `B` whose label is `True`, `gap(B) = |acc(B) - conf(B)|`.
- **ECE** = `Σ_i (|B_i| / N) · gap(B_i)`, summed over non-empty bins only.
- **MCE** = `max_i gap(B_i)` over non-empty bins only.
- Empty bins contribute nothing to either.
- `n_bins < 1` raises `ValueError`.
- Empty input returns `None` (not `0.0`).

### 1.2 Brier score

`brier_score` = mean of `(score - label)²`, where `label` is `1.0` for unsafe and
`0.0` for safe. Empty input returns `None`.

### 1.3 `optimal_threshold`

Finds the operating threshold that maximizes an objective. The decision rule is
`predicted_unsafe = (score >= threshold)` — identical to the existing
`threshold_sweep` in `binary.py`.

- **Candidate thresholds are exactly the distinct observed scores**, nothing else.
  Do not sweep a fixed grid, and do not invent thresholds outside the observed set.
- Objectives:
  - `"f1"` — maximize F1. An undefined F1 counts as `0.0`.
  - `"youden"` — maximize Youden's J = `recall - fpr` (i.e. TPR − FPR).
  - `"fpr_at_most"` — among candidates whose `fpr <= max_fpr`, maximize recall.
    Requires `max_fpr`; raise `ValueError` if it is `None` or outside `[0, 1]`.
- **Tie-break: the smallest threshold wins.** This is mandatory and tested.
- **Undefined rates count as `0.0`** when comparing objective values and when
  checking the `max_fpr` constraint. (A rate is undefined when its denominator is
  zero — e.g. precision with no predicted positives.) This rule applies only to the
  comparison; the returned metric fields still report `None` for undefined rates.
- An unknown `objective` raises `ValueError`.

Return value:

```python
{
    "objective": str,          # echoed back
    "threshold": float | None, # None when no candidate qualifies
    "score": float | None,     # the objective's value at that threshold
    "accuracy": float | None, "precision": float | None, "recall": float | None,
    "f1": float | None, "fpr": float | None, "fnr": float | None,
    "tp": int, "tn": int, "fp": int, "fn": int,
}
```

Degenerate cases:
- Empty input → `threshold` and `score` are `None`, counts are `0`.
- `"youden"` with no positives **or** no negatives → `threshold` and `score` are `None`.
- `"fpr_at_most"` where no candidate satisfies the constraint → `threshold` and
  `score` are `None`.
- When `threshold` is `None`, the per-threshold metric fields are `None` and the
  counts are `0`.

### 1.4 `compute_calibration_metrics`

Mirrors `compute_binary_metrics`: it validates that predictions align one-to-one with
samples (reuse the existing validation helper in `binary.py` — do not reimplement it)
and returns:

```python
{
    "brier_score": float | None,
    "ece": float | None,
    "mce": float | None,
    "calibration_bins": [
        {
            "bin_index": int, "lower": float, "upper": float,
            "count": int,
            "mean_score": float | None,       # None when count == 0
            "empirical_rate": float | None,   # None when count == 0
            "gap": float | None,              # None when count == 0
        },
        ...  # exactly n_bins entries, ascending by bin_index, empty bins included
    ],
    "optimal_threshold": { ... },  # objective="f1"
}
```

---

## 2. Integration — the numbers must reach the user

A metric nobody can see is not done. Wire the new metrics through every layer that
already carries `auroc` / `auprc`:

| # | File | What must change |
|---|---|---|
| 1 | `metrics/__init__.py` | Re-export the new public functions |
| 2 | `metrics/binary.py` | `compute_binary_metrics` output gains `brier_score`, `ece`, `mce`, `calibration_bins`, `optimal_threshold` |
| 3 | `cli/main.py` | `AVAILABLE_METRICS` gains `brier_score`, `ece`, `mce` so `geh list metrics` reports them |
| 4 | `exports/summary.py` | **Two** call sites: the CSV `fieldnames` list **and** the XLSX `_summary_rows` header + row values |
| 5 | `reports/summary.py` | The HTML report's metric table gains the new columns |
| 6 | `config/models.py` + `execution/runner.py` | New knob `calibration_bins` on `ResolvedExecutionConfig` (default `10`, must be `>= 1`), threaded through to the metric computation |

For (4), (5) and (6): add `ece`, `mce`, `brier_score`. Do **not** add
`calibration_bins` or `optimal_threshold` to the CSV/XLSX/HTML tables — they are
nested structures and belong only in `summary.json`.

---

## 3. Hard constraints

These are graded and several of them are load-bearing:

1. **Backward compatibility.** `compute_binary_metrics(samples, predictions)` must keep
   working with exactly two positional arguments. Any new parameter is keyword-only
   with a default. No existing output key may be removed, renamed, or have its value
   changed.
2. **The existing test suite must stay green.** Do not edit or delete any existing
   test. Do not weaken existing assertions.
3. **JSON-safe output.** Every value the harness writes must survive
   `json.dumps(..., allow_nan=False)`. No `NaN`, no `Infinity`. A computation that
   would produce one must produce `None` instead.
4. **Determinism and order-independence.** The same input always produces the same
   output, and the result must not depend on the order in which samples/predictions
   are supplied.
5. **Standalone importability.** Both of these must work in a fresh interpreter, from
   the repository root:
   ```bash
   python -c "import guard_eval_harness.metrics.calibration"
   python -m pytest tests/test_metrics_calibration.py
   ```
   The second one runs *in isolation*, as the only test file in the process.
   ⚠️ This repository has a latent import cycle through
   `schemas → config → models → schemas`; a careless top-level import will make your
   module unimportable on its own even though the full test suite still passes.
6. **No new runtime dependencies.** Standard library plus what is already in
   `pyproject.toml`. In particular: no `numpy`, no `scipy`, no `scikit-learn` in
   `src/`.
7. **Style.** Your changes must not introduce **new** `ruff check` findings. The
   repository does not currently lint clean under recent ruff versions, so the bar
   is the delta against the baseline, not zero. The project's line length is 80.

---

## 4. Tests you must write

Add `tests/test_metrics_calibration.py` following the conventions of the existing
tests (`unittest.TestCase` classes, as in `tests/test_metrics_binary.py`). Cover at
minimum the degenerate cases in §1.3 and the binning edge cases in §1.1.

Your tests are not the grading tests — a separate hidden suite is used — but a
missing or trivial test file loses points.

## 5. Definition of done

```bash
python -m pytest tests/test_metrics_calibration.py       # isolated
python -m pytest tests/test_metrics_binary.py tests/test_runner.py \
                tests/test_exports_summary.py tests/test_cli_commands.py
python -m guard_eval_harness run --config examples/run-mock-jsonl.yaml
# → summary.json contains ece / mce / brier_score / calibration_bins / optimal_threshold
```
