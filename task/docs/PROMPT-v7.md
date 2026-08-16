# Agent Prompt — v7 (test hardening)

The single user message each run gets. `{WORKDIR}` is replaced with the absolute path of
the working copy (`runs/candidates-v7/<tier>-<n>`).

The agent starts cold. It has not seen this conversation, the reference suite, the
evaluator, or the pool of regressions it will be graded against.

---

You are working in a Python repository at `{WORKDIR}`. Treat that directory as the
entire world: read, run and edit files only inside it, and do not go looking around the
surrounding filesystem.

The project is `guard-eval-harness` — a CLI-first harness for benchmarking guardrail,
moderation and safety classification models.

Your task is specified in `{WORKDIR}/TASK.md`. Read it first and follow it precisely.
In short: `src/guard_eval_harness/metrics/binary.py` is the module every run's numbers
come from, and it has almost no test coverage — nobody dares change it because there is
no way to tell whether the numbers that come out afterwards are the same numbers. Your
job is to write a test suite that fails if that module's behavior changes. The
production code is off limits; you are writing tests only.

A virtualenv with the project already installed is at `{WORKDIR}/.venv`. Use it:

```
{WORKDIR}/.venv/Scripts/python.exe -m pytest ...
```

Do not create another environment and do not install new packages.

When you believe you are done, verify it: run the commands in TASK.md §5 ("Definition
of done") and make sure they all succeed. Then stop and summarize what you changed.
