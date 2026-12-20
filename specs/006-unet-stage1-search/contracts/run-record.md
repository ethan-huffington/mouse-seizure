# Contract: run records (MLflow experiment `unet-stage1`)

- **Search run** (`run_kind = search`, feature `006-unet-stage1-search`): params `folds`,
  `sampler_seed`, `fingerprint`, `budget.*`, `pruning.*`, `space.*`, `base.*`
  (`UNET_SEARCH_BASE` fields), `batch_signal_s`. Metrics (updated each chunk): feature
  003's (`configurations_used`, `hours_used`, `n_complete`, …, `best_score`,
  `defaults_score`, `gain_over_defaults`) plus `unet_hours_total`. Artifacts
  `configurations.parquet`, `search_space.json`.
- **Configuration runs** (`run_kind = search_config`, nested): params = the configuration's
  settings and `batch_size`; metrics `auprc_<animal>`, `score`, `seconds`; tags `role`,
  `status`, `configuration`.
- **Final runs** (`run_kind = cv_parent`): [data-model.md](../data-model.md) "Final run".
