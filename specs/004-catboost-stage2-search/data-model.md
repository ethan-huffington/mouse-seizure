# Data model: CatBoost stage-2 search

Entities this feature adds. Reused unchanged: feature 002's out-of-fold trace set (one
`trace.parquet` per child run: `recording_id, animal_id, start_s, probability, label`),
feature 001's recording (annotated events, duration) and per-animal metrics
(`scoring.animal_metrics`), and 003's final-run layout.

## PostProcessing (a post-processing setting)

Frozen dataclass in `events.py`.

| field | type | rule |
|---|---|---|
| `onset` | float | 0 < `continuation` ≤ `onset` < 1 |
| `continuation` | float | equal to `onset` means a single threshold |
| `smooth_s` | float | ≥ 0; 0 means no smoothing; median-filter width `round(smooth_s × 10)` bins, forced odd |
| `merge_gap_s` | float | ≥ 0; gaps of at most this length are merged |
| `min_duration_s` | float | ≥ 0; events shorter than this are dropped, after merging |

Construction rejects values that break the rules (`ValueError`, naming the field).

`PROVISIONAL = PostProcessing(onset=0.5, continuation=0.5, smooth_s=0, merge_gap_s=0.5,
min_duration_s=1.0)`, built from `config.THRESHOLD`, `config.MERGE_GAP_S` and
`config.MIN_DURATION_S`.

## Setting grid

Defined in `config.STAGE2` (research R4). Built by `stage2.setting_grid()`.

| field | type | notes |
|---|---|---|
| `setting_id` | int | 0…12719, the position in the grid |
| the five `PostProcessing` fields | float | |

- **Order**: `itertools.product` over onset, drop, smoothing, merge gap and minimum
  duration, each ascending. Pairs with continuation < 0.10 are skipped. Continuation is
  `round(onset − drop, 2)`.
- **Definition** (`stage2.grid_definition()`): the five value lists, the continuation
  floor, the order and the size. It is logged as `setting_grid.json`, and its SHA-256
  (`grid_hash`) is logged with every run. Rebuilding the grid from the definition must
  give identical rows.
- **Invariants**: exactly 12,720 rows (research R4a), and `PROVISIONAL` is one of them.

## Candidate

`config.CANDIDATES`, an ordered tuple.

| field | type | values |
|---|---|---|
| `name` | str | `c26`, `c25`, `c27`, `c21`, `untuned` |
| `run_id` | str | `5620feb8…`, `13c71b62…`, `31821f0a…`, (configuration 21's final run, filled in when it exists), `b2ed33ac…` |
| `configuration` | int or None | 26, 25, 27, 21, None |
| `search_auprc` | float | 0.7611, 0.7610, 0.7610, 0.7584, 0.7487 (the search score; 0.7487 is the defaults configuration, which is the same settings as the untuned run) |
| `auprc_rank` | int or None | 1, 2, 3, 16, None |
| `class_weights` | str | SqrtBalanced ×3, None, None |

- **Reference** for the selection rule: `c26`.
- **Tuned candidates**, for the top-3 outcome: `c26, c25, c27, c21`, in AUPRC order.
- **Loading**: `stage2.load_candidate` reads the traces and refuses, naming the run,
  unless they hold exactly the 40 usable training recordings of the 8 training animals.

## Score table

One per candidate. One row per (setting, animal): 101,760 rows.

| column | type | notes |
|---|---|---|
| `setting_id` | int | |
| `animal_id` | str | |
| `tp`, `fp`, `ref_true`, `n_pred`, `n_ref_annotated` | int | summed over the animal's recordings |
| `hours` | float | |
| `event_f1` | float | 2·TP / (2·TP + FP + (ref_true − TP)); 0 when nothing is predicted |
| `event_sensitivity` | float | TP / ref_true |
| `false_alarms_per_hour` | float | FP / hours |
| `event_precision` | float | TP / (TP + FP); NaN when nothing is predicted (a diagnostic, never used to choose) |

The formulas are `scoring.animal_metrics`', so the provisional rows equal the source run's
logged child metrics exactly (SC-002).

## Fold choice

One per (candidate, evaluation animal): 8 per candidate.

| field | type | notes |
|---|---|---|
| `evaluation_animal` | str | |
| `training_animals` | str | comma-joined, the other 7 |
| `setting_id` and the five setting fields | | the chosen setting |
| `inner_mean_event_f1` | float | its mean over the 7 training animals |
| `n_tied` | int | settings sharing that maximum (≥ 1) |
| `edge_flags` | str | comma-joined parameters at an outer edge (research R7) and not bound, or empty |
| `bound_flags` | str | comma-joined parameters held at their largest value by the bridge cap (research R4b), or empty |

**Rule** (SC-001): the choice is computed from score-table rows whose `animal_id` is in
`training_animals` only. **Rule** (FR-004b): only settings with
`max(merge_gap_s, smooth_s / 2) ≤ bridge_cap_s` compete.

## Nested result

One per candidate: a `loao.CVResult`, so `tracking.log_cv` can log it.

- `per_animal`: `scoring.animal_metrics` for each evaluation animal under its fold choice.
  The event columns must equal the score table's row for (chosen setting, that animal).
- `summary`: `scoring.summarise(per_animal)`.
- `events`: the post-processed events per evaluation animal.
- `traces`: empty. The trace stays in the source run.
- `folds`: `loao.folds(...)`. `fold_params`: the fold choice, as strings.

## Frozen setting

One per candidate: the same choice over all 8 animals.

Fields: `setting_id`, the five setting fields, `mean_event_f1`, `mean_event_sensitivity`
and `mean_false_alarms_per_hour` over the 8 animals (labelled a selected maximum),
`n_tied`, `edge_flags`, `bound_flags`. Chosen among the same selectable settings as the
fold choices.

## Comparison

One row per paired test.

| field | type | notes |
|---|---|---|
| `comparison` | str | `postprocessing:<candidate>`, `model:provisional`, `model:nested`, `class_weights`, `selection:<candidate>` |
| `metric` | str | `event_sensitivity`, `false_alarms_per_hour`, `event_f1`, `burden_error_eph`, `abs_burden_error_eph` (12 comparisons × 5 metrics = 60 rows) |
| `a`, `b` | str | what is compared, for example `c26/nested` and `c26/provisional` |
| `mean_a`, `mean_b`, `mean_diff` | float | `mean_diff = mean_a − mean_b` |
| `n_nonzero` | int | animals with a non-zero difference (0–8) |
| `statistic`, `p` | float | signed-rank test; `p = 1.0` when `n_nonzero = 0` |
| `inside_noise` | bool | `p ≥ 0.05` |

## Selection

| field | type | notes |
|---|---|---|
| `rule` | str | the FR-013 text |
| per candidate: `mean_nested_event_f1`, `p_vs_reference`, `qualifies` | | reference row: `qualifies = false`, `p = null` |
| `chosen` | str | candidate name |
| `chosen_run_id` | str | the chosen candidate's stage-2 run |
| `frozen_setting` | PostProcessing | the chosen candidate's frozen setting |
| `outcome` | str | `orders_agree`, `orders_differ_within_noise` or `orders_differ_clearly` (research R9) |
| `untuned_qualifies` | bool | reported separately |

## Two-by-two table

Four rows: {untuned, chosen} × {provisional, nested}. Each row holds the means and SDs over
the 8 animals of event sensitivity, false alarms per hour and event F1. If the untuned
model is chosen, configuration 26 takes the "chosen" row (research R10).
