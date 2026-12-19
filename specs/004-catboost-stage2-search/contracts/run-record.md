# Contract: MLflow run records

## Configuration 21's final run (experiment `catboost-stage1`)

003's final-run layout ([../../003-catboost-stage1-search/contracts/run-record.md](../../003-catboost-stage1-search/contracts/run-record.md)),
with:

- **Params**: `configuration = 21`, `auprc_rank = 16` (its true rank among completed
  configurations), `search_score`, `search_fingerprint`, `role = added`, `added_reason =
  "best unweighted configuration; added for its class weighting (004 FR-001a)"`.
- **Tags**: as 003 (`search_run_id`, `selected_maximum = true`), plus `added_by =
  004-catboost-stage2-search`.
- **Guarantee**: `tracking.load_traces(run_id)` returns 40 recordings and 8 animals
  (SC-003a).

## Experiment `catboost-stage2`

Two kinds of run, told apart by `run_kind`.

### Candidate run (`run_kind = cv_parent`, with 8 `cv_fold` children)

One per candidate. It uses the `log_cv` layout.

- **Tags**: `feature = 004-catboost-stage2-search`, `stage = 2`, `candidate`,
  `source_run_id`, `source_experiment`, `selected_maximum = true`,
  `score_table_run_id` (the earlier stage-2 run whose score table was reused, or
  `computed`), `git_commit`, `git_dirty`.
- **Params**:
  - `candidate`, `configuration`, `class_weights`, `auprc_rank`, `search_auprc`
  - `grid_hash`, `grid_size`, `tie_break = lowest setting index`
  - `bridge_cap_s`, `n_selectable`, `selection_hash` (research R4b)
  - `frozen.<field>` for the five setting fields, and `frozen.setting_id`
- **Metrics**:
  - the summary of the nested result (`<metric>_mean`, `_sd`, `_n`), as every `log_cv`
    run has;
  - `provisional_<metric>_mean` for event sensitivity, false alarms per hour, event
    F1, burden error and absolute burden error;
  - `frozen_mean_event_f1`, `frozen_mean_event_sensitivity`,
    `frozen_mean_false_alarms_per_hour`;
  - `n_edge_folds`, `n_bound_folds`, `seconds`.
- **Artifacts**: `per_animal_metrics.parquet`, `summary.parquet`, `metric_jobs.json`,
  `recordings_used.json` (as `log_cv`), plus `score_table.parquet`,
  `fold_choices.parquet`, `frozen_setting.json`, `setting_grid.json`.
- **Child run** (one per evaluation animal):
  - params: `training_animals`, `pp.setting_id`, `pp.onset`, `pp.continuation`,
    `pp.smooth_s`, `pp.merge_gap_s`, `pp.min_duration_s`, `edge_flags`, `bound_flags`;
  - metrics: the animal's metrics, plus `inner_mean_event_f1` and `n_tied`;
  - artifact: `events.parquet`. **No `trace.parquet`**: the probabilities are unchanged,
    and they stay in the source run.

### Summary run (`run_kind = stage2_summary`)

One per completed stage-2 search.

- **Tags**: `feature`, `chosen_candidate`, `chosen_run_id`, `outcome`,
  `git_commit`, `git_dirty`.
- **Params**: `rule` (the FR-013 text), `alpha`, `reference`, `grid_hash`,
  `bridge_cap_s`, `selection_hash`, and
  `candidate.<name>` = source run ID and `stage2.<name>` = candidate run ID for each
  candidate.
- **Metrics**: `chosen_mean_nested_event_f1`, the chosen pipeline's nested headline means
  and `chosen_burden_error_eph_mean`, `chosen_abs_burden_error_eph_mean`,
  `untuned_qualifies` (0/1), and `n_comparisons`.
- **Artifacts**: `selection.json` (data-model "Selection", including the frozen setting),
  `comparisons.parquet`, `two_by_two.parquet`, `rankings.parquet` (the tuned candidates by
  AUPRC and by mean nested event F1).

## Guarantees

- Every number the page or the README states for stage 2 is a metric or artifact of one
  of these runs (Principle VIII).
- Every candidate's score table holds all 12,720 settings × 8 animals (FR-018).
- No figures are logged.
