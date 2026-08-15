# Agent Prompt

Her koşuda agent'a verilen tek kullanıcı mesajı. `{WORKDIR}` çalışma kopyasının mutlak
yoluyla değiştirilir (`runs/candidates/<tier>-<n>`).

Agent sıfırdan başlar: bu konuşmadan, spec'in nasıl yazıldığından, referans çözümden ve
evaluator'dan haberi yoktur.

---

You are working in a Python repository at `{WORKDIR}`. Treat that directory as the
entire world: read, run and edit files only inside it, and do not go looking around the
surrounding filesystem.

The project is `guard-eval-harness` — a CLI-first harness for benchmarking guardrail,
moderation and safety classification models.

Your task is specified in `{WORKDIR}/TASK.md`. Read it first and follow it precisely.
In short: the harness reports discrimination metrics (accuracy, AUROC, AUPRC, F1, …)
but has no notion of **calibration**, and gives users no help choosing an operating
threshold. You need to add a calibration metrics subsystem and wire it through the
reporting stack so the numbers actually reach the user.

The numeric semantics in the spec — bin boundaries, tie-breaking, what each degenerate
case returns — are exact and are checked by an automated test suite. Read §1 carefully
rather than implementing the textbook version from memory.

A virtualenv with the project already installed is at `{WORKDIR}/.venv`. Use it:

```
{WORKDIR}/.venv/Scripts/python.exe -m pytest ...
{WORKDIR}/.venv/Scripts/python.exe -m guard_eval_harness ...
```

Do not create another environment and do not install new packages.

When you believe you are done, verify it: run the commands in TASK.md §5 ("Definition
of done") and make sure they all succeed. Then stop and summarize what you changed.
