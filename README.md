# Coding task and reward pair

A coding task for agents, an automatic grader for it, and the runs that show the grader
separates model tiers.

The final pair is **V7**: the agent is asked to write a test suite that catches changes
in one module, and the reward is the share of real regressions the suite notices.

| Model | Runs | Mean | Pass rate (≥0.80) |
|---|---|---|---|
| Opus 5 | 0.884, 0.930, 0.907 | **0.907** | 3/3 |
| Sonnet 5 | 0.814, 0.814, 0.791 | **0.806** | 2/3 |
| Haiku 4.5 | 0.674, 0.721, 0.698 | **0.698** | 0/3 |

Reference suite 1.000, happy-path suite 0.023. Full write-up in
[`task/docs/REPORT.pdf`](task/docs/REPORT.pdf) (3 pages, also as `.md` and `.tex`).

## Where things are

```
grader/
  task-repo-all-branches.bundle   the working repository, all branches, as one file
  reward-v7/                      the grader for the final pair  <-- start here
    evaluate.py                   scoring: gates, canaries, mutation runs
    mutants.py                    61 hand-written regressions, with notes
    pool.json                     which 43 of them are usable, and why the rest are not
    pool-preexpansion.json        the 31 the pool held before it was expanded, so the
                                  report can show how much of the spread was designed in
  reward-v4/ v5/ v6/              graders for the earlier rounds
  EXPERIMENT-V4/V5/V6.md          what each round tried and what it measured
  RUBRIC.md  CALIBRATION.md       grading rubric and the calibration procedure
task/
  docs/REPORT.{md,tex,pdf}        the report
  docs/PROMPT.md, PROMPT-v5..v7   the exact message each agent run received
  docs/BASELINE.md                state of the repository before any task
  runs/setup_candidates_v7.py     builds one isolated checkout + venv per run
  runs/evaluate_all_v7.py         scores every finished run
  runs/results-v7/                per-run scores
  runs/final-v7-*.json            the numbers in the report (full 43-mutant pool)
  runs/pre-v7-*.json              the same suites against the pre-expansion pool
  runs/agent-solutions-v7/        the nine test suites the models actually wrote
  runs/run_manifest.json          what is known about each run, and what is not
  runs/make_prompt.py             prints the exact message one run was given
```

## Reproducing a run

```bash
# 1. restore the working repository from the bundle (once)
git clone -b v7-base grader/task-repo-all-branches.bundle grader/task-repo

# 2. build an isolated checkout with its own virtualenv
py -3.11 task/runs/setup_candidates_v7.py --names opus5-1

# 3. give an agent the message this prints, and nothing else
py -3.11 task/runs/make_prompt.py opus5-1

# 4. score it
py -3.11 task/runs/evaluate_all_v7.py --only opus5-1
```

The per-run checkouts are not in git — fifteen of them with their virtualenvs come to
tens of gigabytes. What is kept is the scores, the graders, and the bundle they were
produced from.

## The short version of the method

1. Pick a repository with real behaviour and thin tests: `guard-eval-harness`, MIT.
2. Write the task so the implementation is off limits. The agent writes tests only.
3. Grade by mutation: change one behaviour in the module, see whether the suite notices.
4. Filter the mutation pool twice — drop what the repository's own tests already catch,
   and drop what even the reference suite cannot catch.
5. Guard against gaming: a suite that reads the source instead of testing it fails a
   canary rewrite that cannot change behaviour, and scores zero.
6. Calibrate on deliberately broken solutions before running any model.

Six earlier rounds asked for an implementation instead, and each was harder than the
last. All six left the strongest model at the ceiling. Section 2 of the report explains
why that is a finding rather than a failed attempt.
