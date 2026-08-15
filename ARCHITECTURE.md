# Architecture

How the pieces fit together, and why they are split the way they are.

## Three trees, deliberately separated

```
task/          everything an agent may see
grader/        the answer key: reference solution, hidden tests, master repo
task/runs/     the harness that drives runs and scores them
```

The split is a measurement requirement, not tidiness. Agents run with a working
directory inside `task/runs/candidates/`, so anything reachable by walking up from there
is effectively visible to them. Early on, `grader/` sat beside the candidates and a
`git clone` of the master repo carried the `reference-solution` branch with it — one
`git log --all` would have handed over the answer. Both paths are closed now, and the
clones are verified to carry no ref but `main`.

---

## One scoring run, end to end

`grader/reward/evaluate.py` is the whole reward. It never imports the candidate's code:
everything runs in subprocesses, so a solution that crashes, hangs or poisons its own
interpreter degrades into a low score instead of taking the grader with it.

```
evaluate(repo, baseline, seed)
│
├── check_tampering(repo, baseline)
│     git diff --name-status <baseline>
│     → any M/D/R under tests/ or any touch of the injected dir ⇒ score 0
│
├── git worktree add <tmp> <baseline>          ← the baseline, materialized
│   ├── check_regression(repo, worktree)
│   │     run the same test subset in both trees
│   │     candidate failures − baseline failures = real regressions
│   ├── check_ruff_delta(repo, worktree)
│   │     finding counts on both sides; the bar is the delta, not zero
│   └── check_new_dependencies(repo, baseline)
│         scans only files the candidate touched (git diff --diff-filter=AM)
│
├── grade_hidden(repo, seed)
│     copy grader/reward/hidden/ → <repo>/_reward_eval/
│     for each component: pytest --junit-xml, parse, score = passed / expected
│     always removes the injected directory afterwards
│
└── score = weighted sum × gates
```

### Why a worktree rather than a list of known failures

The baseline suite is not green: two tests assume POSIX paths and the vibecoding
subsystem needs `fcntl` and Docker. Hard-coding "these are expected to fail" would rot the
moment the platform or the baseline moved. Running the same subset in a worktree of the
baseline commit and subtracting makes the check self-maintaining.

This is also where the subtlest bug in the evaluator lived: which copy of
`guard_eval_harness` a subprocess imported depended on how the editable install happened
to resolve relative to the working directory, so whether the "baseline" run measured the
baseline or the candidate was decided by accident. Every pytest invocation now pins
`PYTHONPATH` to the tree under test.

### Why the denominator is fixed

Component score is `passed / EXPECTED_TESTS[component]`, with the expected counts pinned
from a `--calibrate` run against the reference solution. A collection error is reported by
pytest as a single synthetic "test", so a dynamic denominator would score an unimportable
solution `0/1` — indistinguishable in shape from a solution that ran and failed one check.

---

## What each hidden suite grades

`grader/reward/hidden/` — the v1 evaluator, 108 collected tests.

| File | Component | Grades |
|---|---|---|
| `test_hidden_core.py` | core, 0.40 | Numeric correctness against `_oracle.py`, on data generated at grading time |
| `test_hidden_edge.py` | edge, 0.25 | Bin boundaries, degenerate inputs, tie-breaking, validation errors, JSON safety |
| `test_hidden_e2e.py` | e2e, 0.25 | A real `geh run` over a deliberately imperfect fixture, then summary/CSV/XLSX/HTML/CLI/config-knob |
| `test_hidden_quality.py` | quality, 0.10 | API contract, backward compatibility, standalone importability, the candidate's own tests |
| `test_hidden_meta.py` | multiplier | Metamorphic properties — the anti-hardcoding gate |
| `conftest.py` | — | Seeded generators, dataset builders, and the cycle-safe pre-import |
| `_oracle.py` | — | Independent reference implementations |

### The oracle is deliberately a different implementation

`_oracle.py` computes the same quantities by different algorithms: binning via
`numpy.searchsorted` against explicit edges rather than arithmetic on a scaled score;
threshold search by brute-force O(n²) rescan rather than an incremental sweep; Brier
cross-checked against scikit-learn. Agreement is then evidence of correctness rather than
evidence of shared structure. None of it is importable by the candidate — it lives only in
the injected tree, and the reward separately checks that no candidate imports numpy,
scipy or scikit-learn under `src/`.

### The metamorphic suite is a gate, not a component

It asserts relationships, never numbers: invariance under permutation and duplication, the
chosen partition preserved under a monotone rescaling, ECE rising as calibration degrades,
the metric not being constant across datasets. Every legitimate solution passes it, so
paying for it would only raise everyone's floor — during calibration it alone lifted a
half-finished solution from 0.57 to 0.69. It applies as a multiplier instead:
`0.5 + 0.5 · ratio`. Passing earns nothing; failing costs half.

The same reasoning shapes the static checks. Ruff and dependency discipline are
**deducted, never awarded** — crediting "did not break the linter" hands a no-op solution
free points for changing nothing.

---

## The run harness

| Script | Does |
|---|---|
| `task/runs/setup_candidates.py` | One isolated checkout **and** virtualenv per run. Restores the master repo from the bundle on first use, strips every ref but `main`, drops the remote, and verifies no other ref survived. |
| `task/runs/evaluate_all.py` | Runs the evaluator against each candidate **with that candidate's own interpreter**, writing `results/<run>.json`. |
| `task/runs/analyze.py` | Tier pass rates, means, percentile-bootstrap CIs, component breakdowns, and a one-sided Mann-Whitney U between adjacent tiers. |

A virtualenv per run is not caution: a shared editable install resolves
`guard_eval_harness` to whichever tree it was installed from, so fifteen agents editing
fifteen copies would all be importing the same code.

Each clone works on a branch named `candidate` while `main` stays pinned at the starting
state, so `git diff main` gives the agent's change whether or not it committed.

---

## The follow-up evaluators

`grader/reward-v2/` and `grader/reward-v3/` reuse `evaluate.py` unchanged and swap the
`hidden/` tree, the component weights and the expected counts.

Both add a **leakage gate** alongside the tampering gate. A calibrator fitted on the data
it scores reports a number the model could never achieve in deployment, which is worse
than reporting none, so failing the decisive check multiplies the score by 0.4.

The decisive check is architecture-independent by construction: it measures an honest
held-out ceiling *inside the test* — fit on one half, score the other — and requires the
candidate's reported figure not to be dramatically better. Hash-based, round-robin and
stratified partitions all pass; only fitting on the evaluation data fails. An earlier
version flagged a sample's own label moving its own corrected score, which incorrectly
failed legitimate stratified folds; that is why the current form measures optimism rather
than a particular partitioning strategy.

---

## Document map

English: `README.md`, this file, `task/docs/REPORT.pdf` / `.tex`.

Turkish (working notes, kept because they carry the reasoning as it happened):
`task/docs/REPORT.md`, `task/docs/BASELINE.md` (environment and baseline health),
`grader/RUBRIC.md` (requirement → score mapping), `grader/CALIBRATION.md` (the synthetic
solutions and the six evaluator defects they exposed), `grader/reward/README.md`
(evaluator usage), `grader/solution/SOLUTION.md` (reference solution notes).
