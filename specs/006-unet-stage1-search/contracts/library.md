# Contract: library interfaces (new and changed)

Indicative signatures; names and roles are binding.

## search (changed)

- `SearchDefinition` ([data-model.md](../data-model.md)); `catboost_definition()`.
- Every public function gains `definition: SearchDefinition | None = None` (CatBoost when
  omitted): `space_dict`, `suggest`, `params_of`, `fingerprint`, `open_search`, `budget`,
  `finals_ready`, `run_chunk`, `top` (no change needed), `settings_used`,
  `configurations_table`. `evaluate` stays CatBoost's.
- `params_of(trial, definition)` returns `definition.to_model(trial.params)`, or `None` for
  the defaults configuration.

## unet_search (new)

- `definition() -> SearchDefinition`.
- `to_params(settings: dict | None) -> UNetParams`: `None` → `config.UNET_SEARCH_BASE`
  with v1's recipe; otherwise the searched settings on `UNET_SEARCH_BASE`, `widths` parsed,
  `batch_size = BATCH_SIGNAL_S / segment_s`.
- `evaluate(params: UNetParams, folds, recordings_by_animal, report, *, device) -> dict[str, float]`:
  per-animal AUPRC on bins; `report(i, auprc_so_far, seconds, 0.0)` after each fold;
  raises `optuna.TrialPruned` when it returns true. Records the recordings each fold trained
  on in `last_training_recordings` (for the leakage test).

## unet (changed)

- `fold_seed(seed, fold)`: works for `Fold` and `GroupFold` (first held-out animal).
- `run_settings(manifest, seed, params=config.UNET) -> dict` (moved from
  `experiments/unet_loao.py`; identical output for `config.UNET`).

## tracking (changed)

- `create_search_run(params, *, study_name, definition=None)`, `log_configuration(trial,
  parent_run_id, definition=None)`, `log_search_summary(study, run_id, definition=None,
  extra_metrics=None)`: experiment and feature tag from the definition.
- `unet_hours() -> float`: summed `wall_minutes` of finished U-Net `cv_parent` runs in
  `unet-loao` and `unet-stage1`, plus the U-Net search's `hours_used`, plus
  `UNET_UNLOGGED_HOURS`.
