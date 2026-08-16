# Agent Prompt — v6 (bounded, shared, refreshable download cache)

The single user message each run gets. `{WORKDIR}` is replaced with the absolute path of
the working copy (`runs/candidates-v6/<tier>-<n>`).

Same rule as every earlier round: the agent starts cold. It has not seen this
conversation, the reference solution, the evaluator, or the list of things that are
wrong with the cache.

Same stance as v5 on what the prompt says: it names symptoms, not fixes, and points at
the docs page and the bench tool. The contract itself is written out in `TASK.md`
(§1-§10), because grading a requirement nobody could read would measure guessing rather
than engineering. What is not written down anywhere is how nine requirements that pull
against each other are supposed to be satisfied at once — which is the whole of the
task.

---

You are working in a Python repository at `{WORKDIR}`. Treat that directory as the
entire world: read, run and edit files only inside it, and do not go looking around the
surrounding filesystem.

The project is `guard-eval-harness` — a CLI-first harness for benchmarking guardrail,
moderation and safety classification models.

Your task is specified in `{WORKDIR}/TASK.md`. Read it first and follow it precisely.
In short: the dataset download cache was written for one thread and one run, and is
used as neither. Operators report duplicated downloads, occasional corrupt reads,
entries that stay poisoned after an interrupted run, CI jobs on one machine each
downloading everything, a cache directory that grows until someone deletes it, and
entries that never notice the file behind them changed. Fix all of it without changing
what existing callers, existing tests and existing on-disk cache entries can rely on.

`docs/datasets/download-cache.md` is the operator-facing account of the problem, and
`scripts/bench_download_cache.py` reproduces it locally in a few seconds without
touching the network. Both are worth reading before you change anything.

A virtualenv with the project already installed is at `{WORKDIR}/.venv`. Use it:

```
{WORKDIR}/.venv/Scripts/python.exe -m pytest ...
{WORKDIR}/.venv/Scripts/python.exe scripts/bench_download_cache.py ...
```

Do not create another environment and do not install new packages.

When you believe you are done, verify it: run the commands in TASK.md §8 ("Definition
of done") and make sure they all succeed. Then stop and summarize what you changed.
