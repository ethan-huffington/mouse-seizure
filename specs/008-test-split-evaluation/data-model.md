# Data model: Test-split evaluation

## Recipe

One model recipe to refit.

| field | type | rule |
|---|---|---|
| `name` | str | `catboost-c26`, `catboost-untuned`, `unet-c27` or `unet-untuned` |
| `family` | str | `catboost` or `unet` |
| `source_run_id` | str | the development LOAO run whose params are refit |
| `stage2_run_id` | str | the stage-2 candidate run holding the frozen setting and nested results |
| `params` | dict[str, str] | the source run's recipe params, as logged (`catboost.*` or `unet_*`) |
| `seeds` | tuple[int, ...] | `(0, 1, 2)` for the chosen models, `(0,)` for untuned |
| `window_s` | float | trace width: 2.0 for CatBoost, the run's `trace_window_s` for the U-Net |

## Pipeline

One pipeline evaluation: a recipe at one seed with one setting.

| field | type | rule |
|---|---|---|
| `name` | str | `{recipe}/{frozen or provisional}/seed{s}` |
| `recipe` | str | a Recipe name |
| `seed` | int | one of the recipe's seeds |
| `role` | str | `primary`, `untuned`, `provisional` or `seed_spread` |
| `setting` | dict | onset, continuation, smooth_s, merge_gap_s, min_duration_s |
| `setting_source` | str | `frozen:<stage-2 run id>` or `provisional` |

The 10 pipeline evaluations:

| role | recipe | seeds | setting |
|---|---|---|---|
| primary | catboost-c26 | 0 | frozen |
| primary | unet-c27 | 0 | frozen |
| untuned | catboost-untuned | 0 | frozen |
| untuned | unet-untuned | 0 | frozen |
| provisional | catboost-c26 | 0 | provisional |
| provisional | unet-c27 | 0 | provisional |
| seed_spread | catboost-c26 | 1, 2 | frozen |
| seed_spread | unet-c27 | 1, 2 | frozen |

## Definition (the pre-registration)

| field | rule |
|---|---|
| `feature` | `008-test-split-evaluation` |
| `recipes`, `pipelines` | as above |
| `final_seed_rule` | text of research R1 |
| `scoring` | `config.SCORING.as_dict()` |
| `signal` | `config.signal_settings()` |
| `cache_key` | the prepared-data manifest's key |
| `training_recordings`, `test_recordings` | sorted recording IDs (40 and 10) |
| `code_hash` | SHA-256 over `src/mouse_seizure/*.py` and the driver |
| `metrics`, `comparisons` | research R5, R6 |
| `benchmark`, `v1_test` | research R9 |
| `hash` | SHA-256 of the canonical JSON of every field above |

## FinalFold

| field | value |
|---|---|
| `held_out` | `()` |
| `training_animals` | all 8 training animals |
| `name` | `final` |

## Test result (per pipeline)

A per-animal table with one row per test animal (`evaluation_animal` = `test_M1` …
`test_M10`), holding the metrics of research R5. It never holds burden columns.

## Comparison row

| field | rule |
|---|---|
| `comparison`, `metric`, `a`, `b` | names (research R6) |
| `n` | test animals with both values defined |
| `dropped` | animals left out (undefined value) |
| `mean_a`, `mean_b`, `mean_diff`, `n_nonzero`, `statistic`, `p` | from `paired_test` |
| `noise` | `p >= 0.05` |
| `reporting_only` | always true |

## Rehearsal result (per recipe)

| field | rule |
|---|---|
| `recipe`, `fold` | names |
| `trace_identical` | bit equality per recording |
| `nested_mismatches`, `provisional_mismatches` | metrics that differ (exact; AUPRC within 1e-6) |
| `passed` | all of the above clean |
