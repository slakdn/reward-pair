# reward-v5 — concurrent download cache

```bash
python evaluate.py --repo /path/to/candidate --baseline main --seed 4242 --out result.json
```

96 hidden tests in six files, none of which looks at how the candidate implemented
anything. Everything is driven through the public surface of TASK.md §1 plus the two
module attributes §5.2 pins (`_cache_root`, `urllib_request`), so a lock, a future, a
condition variable or a file lock all grade the same.

| component | weight | what it asks |
|---|---|---|
| `core` | 0.30 | §2, §4, §7 with one thread: hits, misses, refresh, failures, stats, clear |
| `concurrency` | 0.20 | §3.1–§3.4: one fetch per key, keys that do not block each other, failures that reach every waiter |
| `consistency` | 0.15 | §3.3 and §5.4: entries are never observed half-written, in this process or another; old entries stay valid |
| `compat` | 0.15 | §5: the existing signature, seams, callers and defaults |
| `perf` | 0.10 | §6: the hit path stays a stat call, bookkeeping is released, parallelism is real |
| `edge` | 0.10 | odd names, odd payloads, re-entrancy, refresh under a crowd |

Gates, applied to the weighted sum:

```
score = raw
      × hygiene(1 − 0.05 per violation: ruff, new deps, no tests of its own)
      × 0.5 if the cache is unsafe   (no dedupe at all, or torn reads)
      × 0.5 if a pre-existing test regressed
      → 0 if pre-existing tests or the grading tree were edited
```

The workloads (URLs, payload sizes, orders) are generated from `--seed`, which the
evaluator draws fresh, so no expected value can be written into a solution ahead of
time.

## Calibration

| solution | score | core | conc. | cons. | compat | perf | edge |
|---|---|---|---|---|---|---|---|
| `reference-v5` | see `grader/EXPERIMENT-V5.md` | | | | | | |

Run `python evaluate.py --repo <tree> --calibrate` to print the per-component test
counts; they are the denominators in `EXPECTED_TESTS`, so a collection error scores
zero rather than 0/1.
