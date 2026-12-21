# Research: Test-split evaluation

Decisions behind [plan.md](plan.md). Written on 2026-12-21, before any test-split data
was read.

## R1. Refit on all 8 training animals; the seed rule

**Decision.** Each recipe is refit through its existing fold fitter. The fold is a
`FinalFold` that holds out no animal and trains on all 8:

- **CatBoost** (`catboost_model.make_fit_fold(params)`):
  - screening on all 8 animals, with screening seed 0 as in development;
  - then a fit with the source run's `catboost.*` params;
  - for seed *s*, `random_seed = s`. Seed 0 is the development value.
- **U-Net** (`unet.make_fit_fold(recordings, seed=s, params)`):
  - the source run's `unet_*` params, the same number of steps;
  - `fold_seed` for a fold with no held-out animal is `s × 1000 + 8` (8 is the number of
    training animals). This continues the development rule, under which the held-out
    animal's index is 0–7, so no refit shares a seed with a development fold.

**Rationale.**
- A frozen pipeline is deployed as one model trained on all training data.
- The stage-2 settings were chosen on single-model traces, so a fold ensemble would be
  scored by a setting tuned for a different kind of trace.
- No early stopping exists, so the recipe transfers unchanged.

**Alternatives.**
- Average the 8 development fold models: rejected (above).
- Refit with 7 animals: rejected, because it discards training data with no gain.

## R2. Pre-registration

**Decision.** `final.definition()` rebuilds the frozen definition from logged runs. It
holds:

- **Pipelines**, each with:
  - name, role, family;
  - source stage-1 run, stage-2 candidate run and summary run;
  - recipe params as logged;
  - seed and final seed;
  - post-processing setting (from the stage-2 run's `frozen_setting.json`, or the
    provisional setting);
  - trace width.
- **Scoring and signal settings:** the scoring parameters, the signal settings, and the
  data cache key.
- **Data:** the training and test recording IDs.
- **Code:** a content hash of `src/mouse_seizure/*.py` and the driver.
- **Planned outputs:** the metrics, the comparisons, and the benchmark numbers.

`preregister` writes it as canonical JSON (sorted keys) with a SHA-256 of the content.
`run` refuses before reading any test-split data unless all of these hold:
1. The file is tracked by git and identical to `HEAD`.
2. Its hash verifies.
3. It equals a freshly built definition.

The run records the commit and the hash.

**Rationale.** A committed file, checked by the run itself, makes "frozen before the
split was opened" verifiable from the repository history. Including the code hash means
a code change after pre-registration needs a new, visible pre-registration.

**Alternatives.** An MLflow-only record: rejected, because it is not part of the public
history.

## R3. Run once

**Decision.**
- `run` opens an attempt parent run tagged `run_kind = test_attempt` and
  `preregistration_hash`.
- Order: refit all 8 models → predict all test recordings → score → log the comparisons
  → tag `complete = true`.
- `run` refuses if any run in `test-split` is tagged `complete = true`, and prints it.
- Incomplete attempts (crash, interrupt) are marked `FAILED` and listed in the next
  attempt's record (`previous_attempts`).
- A restart recomputes everything under the identical pre-registration.

**Rationale.** The spec's edge cases. Between attempts nothing can change: a changed
definition fails the pre-registration check.

## R4. Rehearsal

**Decision.** For each recipe:
1. Build the fold `train_M1` (train on the other 7, evaluate `train_M1`, as feature 006's
   reproduction check did).
2. Refit through the same `final.refit` used by `run`, with the development seed rule
   for that fold.
3. Predict with `final.predict`.
4. Score with `final.score` under two settings:
   - the fold's own nested choice (from the stage-2 run's `fold_choices.parquet`);
   - the provisional setting.

It passes only if all of these hold:
- the trace equals the logged out-of-fold trace bit for bit (as stored, float32);
- every event metric equals the logged value exactly: the stage-2 candidate run's
  `per_animal_metrics.parquet` for the nested choice, the source run's for provisional;
- AUPRC agrees to 1e-6. The logged value came from float64 probabilities (feature 005's
  tolerance).

It loads only training recordings, so no test-split data is read.

**Risk.** CatBoost with 10 threads may not be bit-reproducible across fits. If its trace
differs, the rehearsal fails. That is then reported to the owner with the size of the
difference before any decision; no tolerance is set in advance.

## R5. Metrics on the test split

**Decision.**
- `scoring.animal_metrics` runs unchanged.
- `final.test_metrics` then drops `burden_error_eph` and `abs_burden_error_eph`, and any
  count columns derived from them, before anything is logged (Principle VI).
- Kept: event sensitivity, false alarms per hour, event F1, event precision, sample-level
  F1, precision and recall, Cohen's κ, AUPRC, prevalence.
- Summaries use `scoring.summarise` (mean, sample SD, n defined).

## R6. Comparisons (reporting only)

**Decision.** `final.compare(a, b, metrics)` wraps `stage2.paired_test`:
- Animals with an undefined value on either side are dropped; `n` and the dropped animals
  are recorded.
- With fewer than 2 animals left, the comparison is reported as not computable.

The comparisons:

| name | a | b | metrics |
|---|---|---|---|
| `family` (primary) | U-Net c27, frozen, seed 0 | CatBoost c26, frozen, seed 0 | all but AUPRC |
| `model:catboost` | CatBoost c26 frozen | CatBoost untuned frozen | all |
| `model:unet` | U-Net c27 frozen | U-Net untuned frozen | all |
| `postprocessing:catboost` | CatBoost c26 frozen | CatBoost c26 provisional | all but AUPRC |
| `postprocessing:unet` | U-Net c27 frozen | U-Net c27 provisional | all but AUPRC |

AUPRC is left out of the post-processing comparisons because it does not depend on the
setting.

With n = 10, the smallest two-sided signed-rank p is 0.002.

## R7. Development beside test

**Decision.** For each pipeline the development per-animal table is read from:
- for a frozen setting, the stage-2 candidate run's `per_animal_metrics.parquet` (nested,
  selected maximum);
- for the provisional setting, the source run's `per_animal_metrics.parquet`.

The two are shown side by side as mean ± SD with n. They are not tested against each
other, because they are different animals. Seed spread uses each chosen model's seeds 0–2:
- per animal, the range and SD;
- overall, the SD of the three seed means.

## R8. Compute

**Measured** (rehearsal, 2026-12-21, fold `train_M1`, 7 training animals). All 4 recipes
passed: traces identical, nested and provisional metrics equal. Times:

| recipe | refit | total with prediction and checks |
|---|---|---|
| CatBoost c26 | 4.2 min | 4.9 min |
| CatBoost untuned | 3.0 min | 3.7 min |
| U-Net c27 | 15.0 min | 18.2 min |
| U-Net untuned | 5.5 min | 6.7 min |

That is 34 min in all, about 25 min of it on the U-Net (U-Net total now about 23.3 h).
The run's 8 refits on 8 animals therefore take about 1.5 h: about 56 min of U-Net time,
which would bring the U-Net total to about 24.3 h if counted against the search budget.

**Run** (2026-12-21, summary `26b2f652…`): 74.7 min in all, 0.94 h of it U-Net refits
and prediction. The U-Net total is about 24.3 h (22.9 h development logged in MLflow, about
0.4 h rehearsal, 0.94 h test split). The owner confirmed before the run that the 24 h
budget is not a hard limit and may be exceeded.


**Estimate** (from development timings):

| work | time |
|---|---|
| U-Net c27 refit | about 15 min each × 3 (steps fixed; 15.3 min per development fold) |
| U-Net untuned refit | about 6 min |
| U-Net test prediction | about 1 min per model (61.5 h of signal) |
| CatBoost screening + fit on 8 animals | measured in the rehearsal; minutes per fit |
| Test feature tables | built once |

The test run should take under 2 h. The rehearsal (2 U-Net folds, 2 CatBoost folds)
takes about 1 h.

**Budget.**
- U-Net time used so far is 22.9 of 24 h, counting 005, the search and the finals.
- This feature adds about 25 min of U-Net rehearsal and about 55 min of refits.
- These are evaluation, not search. They are logged (`train_seconds`, `predict_seconds`)
  and reported beside the budget. The owner confirms before the run.

## R9. Benchmark and v1 context

**Decision.**
- **Published benchmark.** Shown beside the sample-level numbers, as cited by v1 from
  arXiv:2601.00459:
  - AugUNet1D: sample-level F1 about 0.90, precision 0.91, recall 0.90;
  - Twin Peaks: precision 0.67, recall 0.81.
  - Labelled "published, not computed here; different scoring".
- **v1's test numbers.** Feature pipeline event F1 0.622, 36.3 FA/h; U-Net 0.912, 5.4 FA/h.
  Shown in the README as context, labelled v1. They are stored in `config.FINAL` so that
  the pre-registration records them.
