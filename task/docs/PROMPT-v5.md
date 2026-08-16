# Agent Prompt — v5 (concurrent download cache)

The single user message each run gets. `{WORKDIR}` is replaced with the absolute path of
the working copy (`runs/candidates-v5/<tier>-<n>`).

Same rule as every earlier round: the agent starts cold. It has not seen this
conversation, the reference solution, the evaluator, or the list of things that are
wrong with the cache.

Note what this prompt deliberately does *not* say. It does not enumerate the failure
modes — no "prevent the stampede", no "write atomically", no "do not cache errors". It
names the symptom and points at the two places in the repository where the evidence
lives. Finding out what is broken is part of the task; the contract it has to end up
satisfying is written down in `TASK.md`, so nothing is being graded that the solution
had no way to know about.

---

You are working in a Python repository at `{WORKDIR}`. Treat that directory as the
entire world: read, run and edit files only inside it, and do not go looking around the
surrounding filesystem.

The project is `guard-eval-harness` — a CLI-first harness for benchmarking guardrail,
moderation and safety classification models.

Your task is specified in `{WORKDIR}/TASK.md`. Read it first and follow it precisely.
In short: the dataset download cache is fine when one thread uses it and misbehaves
under concurrent access — users report duplicated downloads, occasional corrupt reads,
and entries that stay poisoned after an interrupted run. Fix it without changing what
existing callers, existing tests and existing on-disk cache entries can rely on.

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
