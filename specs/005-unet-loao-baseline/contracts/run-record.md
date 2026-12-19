# Contract: run records (MLflow experiment `unet-loao`)

## LOAO parent run (`run_kind = cv_parent`, tag `feature = 005-unet-loao-baseline`)

Params:
- every `config.UNET` field (`unet_<field>`), `seed`, `device`;
- `trace_window_s = 0.1` (FR-014; stage 2 reads it);
- `model = unet`, `n_parameters`;
- signal settings and `n_recordings`, as feature 002;
- `settings_hash`: SHA-256 of all of the above except `device`, used to skip reruns.

Metrics: feature 002's summary metrics (`<metric>_mean/_sd/_n`,
`sc005_folds_beating_prevalence`), plus `wall_minutes`.

Artifacts: `per_animal_metrics.parquet`, `summary.parquet`, `metric_jobs.json`,
`recordings_used.json` (as feature 002).

## LOAO child runs (`run_kind = cv_fold`, one per evaluation animal)

Params: `training_animals`, `training_recordings`, `fold_seed`, `device`.
Metrics: the animal's metrics, `final_loss`, `train_seconds`, `predict_seconds`.
Artifacts: `trace.parquet` (one row per 0.1 s bin), `events.parquet`,
`training_record.parquet`.

No model weights are logged (FR-015).

## Comparison run (`run_kind = comparison`, same experiment)

Params: `unet_seed0_run`, `unet_seed1_run` (or `none`), `catboost_untuned_run`,
`catboost_c26_run`, `metrics` (comma-separated).
Artifacts: `comparisons.parquet` ([data-model.md](../data-model.md) "Comparison row").
Metrics: for each comparison and metric, `<comparison>__<metric>__diff` and `__p`.
