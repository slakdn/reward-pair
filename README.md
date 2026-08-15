# Coding Task / Reward Pair

A coding-agent task and its automated reward, built on
[`Virtue-Research/guard-eval-harness`](https://github.com/Virtue-Research/guard-eval-harness)
@ `f0c8575` (MIT), and evaluated across three model tiers.

**Start here: [`task/docs/REPORT.pdf`](task/docs/REPORT.pdf)** — 3 pages, the whole story.
For how the code is organised and why, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Headline result

| Tier | n | pass rate | mean | 95% CI |
|---|---|---|---|---|
| Opus 5 | 5 | 100% | 1.000 | [1.000, 1.000] |
| Sonnet 5 | 5 | 100% | 0.996 | [0.992, 1.000] |
| Haiku 4.5 | 5 | 60% | 0.568 | [0.189, 0.947] |

Mann–Whitney U (one-sided): Sonnet > Haiku `p = 0.005` ✓ · Opus > Sonnet `p = 0.089` ✗

| Assignment criterion | Outcome |
|---|---|
| Strongest tier pass rate < 90% | ✗ **Not met** — Opus 5 at 100% |
| Ordering strongest > daily > older | ✓ **Met** — 1.000 > 0.996 > 0.568 |
| Significant adjacent-tier difference | ~ **Partly** — lower pair yes, upper pair ceilinged |

The strongest-model target is not met, and the report is built around *why*: three
independent hypotheses about the cause were tested — including two purpose-built
replacement tasks — and all three were falsified. The task class is ceilinged; the
evaluator is not permissive.

---

## Deliverables

| Assignment asks for | Where |
|---|---|
| Starting repository | [`task/start-repo/`](task/start-repo/) |
| Task prompt | [`task/docs/PROMPT.md`](task/docs/PROMPT.md) |
| Task requirements | [`task/start-repo/TASK.md`](task/start-repo/TASK.md) |
| Reference solution | [`grader/solution/`](grader/solution/) — 706 lines / 10 files |
| Reward / evaluator | [`grader/reward/`](grader/reward/) — 108 hidden tests |
| Three-tier results | [`task/runs/results/`](task/runs/results/) + [`analysis.txt`](task/runs/analysis.txt) |
| Report | [`task/docs/REPORT.pdf`](task/docs/REPORT.pdf) (`.tex`, and `.md` in Turkish) |

### Layout

[`ARCHITECTURE.md`](ARCHITECTURE.md) walks through how a scoring run flows, what each
hidden suite grades, and the design decisions embedded in the harness.

```
task/
  start-repo/          the repository handed to the agent (TASK.md at its root)
  docs/                PROMPT · BASELINE · RUBRIC · CALIBRATION · REPORT
  runs/
    setup_candidates.py    builds isolated per-run checkouts + venvs
    evaluate_all*.py       scores every run with the candidate's own interpreter
    analyze.py             tier stats, bootstrap CIs, Mann-Whitney U
    results/               v1 scores (15 runs)
    results-v2/ -v3/       the two follow-up experiments
    agent-solutions/       v3 agent diffs, as evidence

grader/                  ► never reachable from the agent's tree
  reward/                v1 evaluator: evaluate.py + hidden/ + independent oracle
  reward-v2/ reward-v3/  the follow-up evaluators
  solution/              reference solution patch + notes
  task-repo-all-branches.bundle
                         every branch: reference, main-hard, v2/v3 bases and
                         references, and 6 synthetic calibration solutions
  RUBRIC.md CALIBRATION.md
```

Restore the multi-branch master repository with:

```bash
git clone grader/task-repo-all-branches.bundle task-repo
git -C task-repo branch -a
```

---

## The task

Add a **calibration metrics subsystem** (ECE, MCE, Brier) and **threshold optimization** to
a safety-evaluation harness, then wire it through six reporting surfaces. The numeric
contract is exact — bin boundaries `(i/n, (i+1)/n]` with bin 0 left-closed, candidate
thresholds drawn only from observed scores, ties broken toward the smallest threshold,
specified return values for every degenerate case — while the discovery and integration
burden is left to the agent.

## The reward

```
raw   = 0.40·core + 0.25·edge + 0.25·e2e + 0.10·quality
raw  *= 0.5 + 0.5·meta      # metamorphic gate: passing earns nothing, failing costs
raw  *= 0.5                 # if a new regression appears
score = 0.0                 # if tampering is detected
pass  = score >= 0.80
```

**Anti-hardcoding, three layers.** A seed generated at grading time, so the expected values
do not exist while the solution is being written; an independent oracle written with
deliberately different algorithms (`searchsorted` binning, brute-force O(n²) threshold
search, Brier cross-checked against scikit-learn); and metamorphic tests that assert
relationships rather than numbers.

**Regression** is measured against a git worktree of the baseline commit — candidate
failures minus baseline failures — which absorbs platform differences automatically.

**The evaluator was calibrated before any model ran**, against seven synthetic solutions:

| | | | | | |
|---|---|---|---|---|---|
| Reference **1.000** | Happy-path only **0.568** | Regressing **0.497** | Hardcoded **0.285** | Stubs **0.045** | No-op / tampering **0.000** |

Hardcoded (0.285) < happy-path (0.568): an honest partial solution outscores a faking one.
That step caught six evaluator defects, two of which were direct violations of the
assignment's own reward requirements. See [`grader/CALIBRATION.md`](grader/CALIBRATION.md).

---

## Reproducing

Requires Python 3.10+ (3.11 used here). A Linux container is the intended target; the runs
reported here were done on Windows, and the baseline comparison absorbs the platform
differences (see the report's Limitations).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. build one isolated checkout + venv per run
python task/runs/setup_candidates.py

# 2. hand task/start-repo to an agent (prompt in task/docs/PROMPT.md),
#    let it work inside its own candidate directory

# 3. score every finished run
python task/runs/evaluate_all.py

# 4. tier statistics
python task/runs/analyze.py
```

Scoring a single repository directly:

```bash
python grader/reward/evaluate.py --repo <path> --baseline main --out result.json
```

---

## A note on this repository

It contains the **answer key**: the reference solution, the hidden test suites and the
synthetic calibration branches. That is deliberate — the assignment asks for the evaluator
and the reference solution as deliverables. It does mean the task cannot be reused against
a model that can read this repository.
