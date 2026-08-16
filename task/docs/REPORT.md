# Coding Task and Reward Pair

**Repository:** `Virtue-Research/guard-eval-harness` (MIT, 37k lines of source)
**Task:** write tests that catch changes in `metrics/binary.py`
**Reward:** mutation score over 43 real regressions (61 written, 18 filtered out)
**Models:** Opus 5, Sonnet 5, Haiku 4.5 — three runs each

## 1. Results

| Model | Run 1 | Run 2 | Run 3 | Mean | SD | Pass rate (≥0.80) | Tests written |
|---|---|---|---|---|---|---|---|
| Opus 5 | 0.884 | 0.930 | 0.907 | **0.907** | 0.019 | 3/3 | 59, 85, 72 |
| Sonnet 5 | 0.814 | 0.814 | 0.791 | **0.806** | 0.011 | 2/3 | 41, 32, 34 |
| Haiku 4.5 | 0.674 | 0.721 | 0.698 | **0.698** | 0.019 | 0/3 | 67, 68, 69 |

The order is the same in all three rounds and the ranges do not overlap. Two more points
fix the scale: the reference suite scores 1.000 (43/43) and a happy-path suite scores
0.023 (1/43). No run hit the per-mutant timeout; the evaluator records that count, and it
is zero everywhere.

The pass mark is 0.80, which is the evaluator's own `passed` field. It is the point at
which a suite has to have reached past the module's obvious behaviour: strip the families
that only appear under a transformed or awkward input, and even the reference suite lands
just under 0.70. Both readings are given above because the mean is the better argument
for a continuous score and the pass rate is the one the grader emits.

Against the assignment's criteria:

- correct order (Opus > Sonnet > Haiku): **yes**, in every round, on both metrics;
- gaps large enough to mean something (0.10 and 0.11, against a within-tier SD of 0.02):
  **yes**;
- repeatable: **yes**, three runs each;
- strongest model below 0.90: **borderline** — the mean is 0.907 and one of the three
  runs is 0.884.

### How much of the spread was designed in

The pool was expanded twice (§5.3). Scoring every suite against the pool as it stood
*before* either expansion answers the obvious question about that:

| Model | 31-mutant pool (pre-expansion) | 43-mutant pool (final) |
|---|---|---|
| Opus 5 | 0.978 | 0.907 |
| Sonnet 5 | 0.871 | 0.806 |
| Haiku 4.5 | 0.785 | 0.698 |

The expansion moved all three tiers down by roughly the same amount and left the ordering
and the gaps intact. What it bought was headroom: on the old pool the strongest tier was
at 0.978, close enough to the ceiling that the measurement had nowhere to go.

## 2. Why this task, and not an implementation task

We first tried six implementation tasks. Each one was harder than the last. None of them
separated the models.

| | What the task asked for | Opus |
|---|---|---|
| V1 | add a calibration metrics subsystem | 1.00 (5 runs) |
| V2 | add Platt/isotonic calibration with leakage rules | 1.00 (3 runs) |
| V3 | find and fix a reported defect | 1.00, 0.98, 1.00 |
| V4 | keep the metrics correct and fast at 200k samples | 1.00 |
| V5 | make a cache safe under concurrent use | 1.00 |
| V6 | the same cache, plus TTL, LRU eviction, cross-process locking | 0.99 |

All six had the same shape. The task states a correct behaviour. The model writes code
for it. Hidden tests check the code. Opus solves that shape every time.

The evaluators were not the problem. In every round we also graded deliberately broken
solutions, and they scored far below the models. In V6 the perfect V5 solution scored
0.61. The tool measured; there was nothing to measure.

So V7 changes the shape. The code is already correct and cannot be touched. The model
has to work out which behaviours matter and prove it with tests.

## 3. The task

`src/guard_eval_harness/metrics/binary.py` produces every number a run reports: the
confusion matrix, AUROC, AUPRC, a threshold sweep, and the checks that decide if a run
is valid. It is 264 lines. Its test file is 69 lines and holds two tests.

The agent gets one instruction: write tests that fail if this module's behaviour changes.

- `src/**` cannot be edited. The code is the specification.
- The existing test file cannot be edited and must keep passing.
- Tests must be deterministic, independent, fast, and must test behaviour, not source
  text.

The prompt does not list what to test. It points at the module, the docs page, the
callers, and the runner tests.

## 4. The reward

We change one behaviour in the module, run the candidate's tests, and see if anything
fails. The score is the share of changes the suite catches.

**The pool.** We wrote 61 changes by hand, so each one can be read and confirmed to be a
real change in behaviour. Two filters then run:

- 12 were dropped because the repository's own tests already catch them. Every candidate
  inherits those tests, so they would be free points.
- 6 were dropped because even the reference suite cannot catch them. They do not change
  behaviour. Example: `len(samples)` to `len(predictions)`, where validation has already
  proved the two are equal.

That leaves 43. A grading run uses 32 of them, picked by a seed the candidate never sees;
the numbers in this report use all 43, so the runs can be compared exactly.

**The canary check.** We also rewrite the module in three ways that cannot change
behaviour: add comments, rename a local variable, replace a number with an equal
expression. A suite that fails on any of these is reading the file instead of testing it,
and scores zero. We verified this with a synthetic solution that hashes the source file:
it scores zero.

**The gates.** Editing `src/` or the inherited tests scores zero. A suite that fails on
the unchanged module scores zero. Breaking the inherited tests halves the score. Lint or
determinism problems cost 5% each.

**Many solutions are correct.** The evaluator never looks at how a test is written. In
run 2, Opus saved full outputs for 15 inputs to a JSON file and compared against it.
Sonnet wrote 32 assertions by hand. Both were graded the same way.

## 5. What we did not do

1. **No hidden requirements.** The task file states that the score is a mutation score.
   It does not say which changes we use, but a suite can still score 43/43 without
   knowing, because every change comes from behaviour the module already has. The
   reference suite does exactly that.
2. **No platform trivia.** In V5, a Windows file-rename rule cost Opus a drop to 0.48.
   That measures knowledge of Windows, not engineering, so we fixed the tests. We
   applied the same rule in V7.
3. **We report how the pool grew, twice.** After the first round Sonnet and Haiku
   differed by one change out of 31. We did not look at scores to pick new ones. We
   looked at the three changes Sonnet caught and Haiku missed and found a shared shape:
   all three need test data that is asymmetric, has tied scores, and is longer than one
   row. Ten more changes with that shape took the gap from 1 to 5. Later, for the same
   reason, we added eight changes that only appear when the *input* is transformed —
   reordered, renamed, duplicated, rounded — because a suite that records outputs for
   fixed inputs is blind to them. Three of those eight survived the filters. Both
   additions shape the spread on purpose, and the score should be read with that in mind.
4. **No tuning for a model.** No change was written so that a given model would miss it.
   Every change has to pass both pool filters.

## 6. Where the difference comes from

Counts below are over all three runs of each tier, so each family total is three times
its size in the pool.

| Group of changes | Opus | Sonnet | Haiku |
|---|---|---|---|
| sort order and tied scores | 12/12 | 8/12 | 4/12 |
| derived output stays consistent with the payload | 7/9 | 6/9 | 3/9 |
| denominators and what they are taken over | 9/9 | 8/9 | 6/9 |
| matching by id, empty input, two faults at once | 7/9 | 6/9 | 4/9 |
| the confusion matrix itself | 17/18 | 12/18 | 14/18 |
| validation messages and rules | 30/30 | 28/30 | 25/30 |
| input transformed but the answer must not change | 2/9 | 3/9 | 3/9 |
| arithmetic, boundaries, output shape | full | full | near full |

Three things stand out.

All three tiers are near perfect on arithmetic, simple boundaries and output shape. The
separation comes from the data the tests are built on, not from knowledge of metrics.

Haiku wrote the most tests in every round (67, 68, 69) and caught the fewest changes.
Sonnet caught more with 32–41 tests than Haiku did with 69. Test count is not the
variable; whether the data can tell two behaviours apart is.

The metamorphic family is the one nobody handles: 2/9, 3/9, 3/9. A suite that pins
outputs for fixed inputs cannot see a change that only shows up when the same data
arrives reordered, renamed or duplicated. This is where the strongest suites lose their
points, and it is why Opus sits at 0.907 rather than 0.97.

One thing the score does not show: all three Opus runs built their own mutation test
harness without being asked (27, 37 and 58 changes), ran their suite against it, and
explained why the ones they missed were not real changes — the same conclusion our own
filter reached. Sonnet tried two to five by hand. Haiku tried none.

## 7. Limits

- Three runs per model, one machine, one prompt. Enough to order the tiers; not enough
  for a confidence interval.
- **The generating half is barely instrumented.** The scoring half records everything —
  per-mutant outcomes, timeouts, canaries, gates. The runs themselves were agent sessions,
  and what survives of them is the model, the tool-call count, the wall clock and the
  final suite (`task/runs/run_manifest.json`, `task/runs/agent-solutions-v7/`). No
  transcripts, no stop reasons, no token counts. Every session ended by reporting its own
  definition-of-done checks, so none of them was cut short — but that is an inference from
  what they wrote, not a recorded fact, and a future round should capture the stream.
- Two measurement bugs were found and fixed while writing this up, both in the grader
  rather than in a solution. A per-mutant timeout was counted as a kill, which would have
  credited the slowest path — and the slowest path is a *surviving* mutant, because `-x`
  makes a real kill fast. And a mutation that preserved the file's size inside the same
  second could leave Python running the cached bytecode of the unmutated module, which
  moved two runs by one mutant between scorings. The pool is now scored with the bytecode
  cache dropped around every mutation, and both are visible in the output.
- A mutation score depends on its pool. Compare models under one pool; do not read the
  absolute number as a property of the model.
- Only one module was measured. Another module could give a different spread.
- Opus's mean sits just above the 0.90 line. Extending the metamorphic family further
  would push it below, but every added change must still be a real regression that the
  reference catches, and five of the eight we wrote were dropped for failing that test.
