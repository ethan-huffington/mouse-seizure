# Contract: MLflow record (experiment `test-split`)

**Attempt / summary run** (parent; `run_kind = test_attempt`)
- tags: `feature = 008-test-split-evaluation`, `preregistration_hash`, `git_commit`,
  `git_dirty`, `previous_attempts` (comma-separated run IDs), `complete = true` only at the
  very end.
- params: pipeline names, recipes and seeds; `n_test_animals = 10`.
- artifacts: `preregistration.json` (copy), `results.parquet` (per pipeline × animal ×
  metric), `summary.parquet`, `development.parquet`, `comparisons.parquet`,
  `seed_spread.parquet`, `compute.json`.

**Refit run** (child; `run_kind = test_refit`), one per recipe × seed
- params: recipe params, `seed`, `final_seed`, `training_recordings`.
- metrics: `train_seconds`, `predict_seconds`.
- artifacts: `model.cbm` or `model.pt`, `trace.parquet` (all 10 test recordings),
  CatBoost `screening.parquet` and `importances.parquet`, U-Net `training_record.parquet`.

**Pipeline run** (child; `run_kind = test_pipeline`), one per pipeline evaluation
- tags: `role`, `recipe`, `refit_run_id`, `setting_source`.
- params: the setting, `window_s`, `seed`.
- metrics: `<metric>_mean`, `<metric>_sd` for research R5's metrics.
- artifacts: `per_animal_metrics.parquet`, `events.parquet`.

No run in this experiment logs `burden_error_eph`, `abs_burden_error_eph` or a count
error.
