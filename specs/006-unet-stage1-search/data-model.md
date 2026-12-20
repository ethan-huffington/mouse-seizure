# Data model: U-Net stage-1 search

## SearchDefinition (`search.SearchDefinition`)

| field | meaning |
|---|---|
| `budget` | a `config.Stage1Params`: study name, experiment, group size, caps, chunk hours, pruning, sampler seed, `n_final` |
| `space` | tuple of `config.SearchDim` |
| `script` | the driver script, relative to the project root; hashed with `src/` |
| `settings` | `() -> dict`: fingerprint items besides code and data |
| `to_model` | `(suggested: dict) -> model settings` |
| `defaults_used` | `(trial) -> dict`: searched settings reported for the defaults configuration |
| `feature` | MLflow `feature` tag of the search's runs |

`search.catboost_definition()` rebuilds CatBoost's from `config` at call time.

## U-Net search settings (`config`)

- `UNET_STAGE1 = Stage1Params(study_name="unet-stage1", experiment="unet-stage1",
  group_size=2, max_configurations=40, max_hours=14.0, chunk_hours=6.0,
  prune_n_startup=5, prune_at_fold=2, sampler_seed=0, n_final=3)`.
- `UNET_SPACE`: [research.md](research.md) R3. Categorical `widths` choices are strings
  (`"16,32,64,128"`); `kernel` choices are ints; `segment_s` choices are floats.
- `BATCH_SIGNAL_S = 320.0`: `batch_size = round(BATCH_SIGNAL_S / segment_s)`.
- `UNET_SEARCH_BASE = UNetParams(piece_n=16384, margin_n=2048)`: every searched
  configuration and final starts from it.
- `UNET_UNLOGGED_HOURS = 0.4`: feature 005's unlogged GPU time.

## UNetParams (addition)

- `receptive_half_n` (property): research R4's bound. Validation adds
  `margin_n >= receptive_half_n`.

## Configuration (an Optuna trial; feature 003 data-model, unchanged)

User attributes: `role` (`defaults` | `search`), `auprc_<animal>` per scored animal,
`fold_seconds` (list), `fail_reason`, `interrupted`. Value: mean AUPRC (complete only).

## Configurations table (`configurations.parquet` on the search run)

Feature 003's columns, with the setting columns taken from the definition's space (int →
Int64, float → Float64, categorical → Int64 if every choice is an int, Float64 if every
choice is a float, else String), plus `batch_size` for the U-Net (derived).

## Final run (`unet-stage1` experiment, `run_kind = cv_parent`)

Feature 005's run record ([005 run-record](../005-unet-loao-baseline/contracts/run-record.md))
with params `configuration`, `auprc_rank`, `search_score`, `search_fingerprint`, `role`;
tags `search_run_id`, `selected_maximum = true`.
