# Coding Task and Reward Pair

**Repository:** `Virtue-Research/guard-eval-harness` (MIT, 37k lines of source)
**Task:** write tests that catch changes in `metrics/binary.py`
**Reward:** mutation score over 40 real regressions
**Models:** Opus 5, Sonnet 5, Haiku 4.5 — two runs each

## 1. Results

| Model | Run 1 | Run 2 | Mean | Tests written |
|---|---|---|---|---|
| Opus 5 | 0.950 | 0.975 | **0.963** | 59, 85 |
| Sonnet 5 | 0.825 | 0.850 | **0.838** | 41, 32 |
| Haiku 4.5 | 0.700 | 0.750 | **0.725** | 67, 68 |

The order is the same in both rounds. The gaps are large and the ranges do not overlap.
Variance inside a tier is about ±0.025.

Two more points fix the scale. The reference solution scores 1.000. A test suite that
only checks the happy path scores 0.025.

Three of the four discrimination criteria are met: correct order, clear gaps,
repeatable. The fourth is not: the strongest model should score below 0.90, and Opus
scores 0.963.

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

**The pool.** We wrote 53 changes by hand, so each one can be read and confirmed to be a
real change in behaviour. Two filters then run:

- 10 were dropped because the repository's own tests already catch them. Every candidate
  inherits those tests, so they would be free points.
- 3 were dropped because even the reference suite cannot catch them. They do not change
  behaviour. Example: `len(samples)` to `len(predictions)`, where validation has already
  proved the two are equal.

That leaves 40. A grading run uses 32 of them, picked by a seed the candidate never sees.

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
   It does not say which changes we use, but a suite can still score 40/40 without
   knowing, because every change comes from behaviour the module already has. The
   reference suite does exactly that.
2. **No platform trivia.** In V5, a Windows file-rename rule cost Opus a drop to 0.48.
   That measures knowledge of Windows, not engineering, so we fixed the tests. We
   applied the same rule in V7.
3. **We report how the pool grew.** After the first round Sonnet and Haiku differed by
   one change out of 31. We did not look at the scores to pick new ones. We looked at the
   three changes Sonnet caught and Haiku missed, and found they share a shape: all three
   need test data that is asymmetric, has tied scores, and is longer than one row. We
   wrote ten more real changes with that shape. The gap grew from 1 to 5. This shaped the
   spread on purpose, and the score should be read with that in mind.
4. **No tuning for a model.** No change was written so that a given model would miss it.
   Every change has to pass both pool filters.

## 6. Where the difference comes from

All three models score full marks on several groups: arithmetic, simple boundaries,
output shape. The difference comes from the test data they choose.

| Group of changes | Opus | Sonnet | Haiku |
|---|---|---|---|
| derived output stays consistent with the payload | 3/3 | 2/3 | 0/3, 2/3 |
| denominators and what they are taken over | 3/3 | 2–3/3 | 1–2/3 |
| sort order and tied scores | 4/4 | 2–3/4 | 1–2/4 |
| matching by id, empty input, two faults at once | 2–3/3 | 2/3 | 1–2/3 |

Haiku wrote the most tests in both runs and caught the fewest changes. Sonnet caught more
with 32 tests than Haiku did with 68. The number of tests is not what matters. What
matters is whether the data in them can tell two behaviours apart. A sweep that quietly
drops the last sample, or merges two identical samples, cannot be caught with one clean,
perfectly separated example.

One thing the score does not show: both Opus runs built their own mutation test harness
without being asked, ran 37 and 58 changes through it, and explained why the ones they
missed were not real changes. Sonnet tried five by hand. Haiku tried none.

## 7. Limits

- Two runs per model. Five would give a better estimate of variance.
- Opus is at 0.963, above the 0.90 target. The two changes it missed do not form a group,
  so there is no obvious next step that stays honest. The most promising one is to add
  changes that only show up when the input is transformed: reorder it, rename the ids,
  duplicate rows. Opus's saved-output approach is blind to that.
- A mutation score depends on its pool. Compare models under one pool; do not read the
  absolute number as a property of the model.
- Only one module was measured. Another module could give a different spread.
