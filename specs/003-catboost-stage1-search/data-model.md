# Data model: CatBoost stage-1 search

Entities this feature adds. Feature 002's entities (feature table, screening table,
importances, out-of-fold trace set) are reused unchanged
([../002-catboost-features/data-model.md](../002-catboost-features/data-model.md)).

## Search (Optuna study `catboost-stage1`)

Persisted in `artifacts/optuna/catboost-stage1.db`. Direction: maximise.

Study attributes:

| attribute | type | notes |
|---|---|---|
| `fingerprint` | str | SHA-256 over the items in research R7. Resuming refuses on mismatch. |
| `fingerprint_items` | dict | The items, kept so a mismatch can name what changed. |
| `folds` | list[list[str]] | The 4 held-out pairs, in fold order (research R2). |
| `space` | dict | Each setting's range, scale and type (research R4). |
| `budget` | dict | `max_configurations = 40`, `max_hours = 12`, `chunk_hours = 8`. |
| `pruning` | dict | `n_startup = 5`, `at_fold = 2`. |
| `mlflow_run_id` | str | The search run (research R9). |
| `created_utc` | str | |

## Configuration (one Optuna trial)

| field | source | notes |
|---|---|---|
| `number` | trial number | 0 is always the defaults configuration. |
| `state` | trial state | `COMPLETE`, `PRUNED` or `FAIL`. |
| `params` | trial params | The searched settings. Empty for the defaults. |
| `role` | user attr | `defaults` or `search`. |
| `auprc_<animal>` | user attr, float | Out-of-fold AUPRC per animal, set as each fold ends. A pruned configuration has 4 of the 8. |
| `fold_seconds` | user attr, list[float] | Wall time of each finished fold. Used to account for interrupted time. |
| `learning_rate_resolved` | user attr, list[float] | The learning rate CatBoost used in each fold. Differs from `params` only for the defaults. |
| `fail_reason` | user attr, str | Set only for a genuine failure (research R8). |
| `interrupted` | user attr, bool | Set on resume for a configuration that was cut off (research R7). |
| `value` | trial value | Score: the mean of the 8 per-animal AUPRCs. Only for `COMPLETE`. |

**State rules**
- **Counts toward the 40:** `COMPLETE`, `PRUNED`, and `FAIL` with `fail_reason`.
- **Interrupted:** `RUNNING` when the study is opened, or `FAIL` without `fail_reason`. It
  is marked `interrupted = true` and does not count toward the 40.
- **Hours used:** the sum of wall time over the counted configurations, plus
  `sum(fold_seconds)` for interrupted ones.
- **Best:** the `COMPLETE` configuration with the highest value. A tie goes to the lower
  number.
- **Top 3:** the best three `COMPLETE` configurations by the same ordering.

**Validation**
- Every per-animal AUPRC is finite. A non-finite one raises, and the configuration
  fails.
- A complete configuration has all 8 per-animal AUPRCs.

## Configurations table (search-run artifact `configurations.parquet`)

One row per configuration, rewritten at the end of each chunk.

| column | dtype | notes |
|---|---|---|
| `configuration` | int | Trial number. |
| `role` | str | `defaults` or `search`. |
| `status` | str | `complete`, `pruned`, `failed` or `interrupted`. |
| `score` | float64 | Null unless complete. |
| `rank` | int | Rank by score among complete configurations, 1 = best. Null otherwise. |
| `auprc_train_M1` … `auprc_train_M9` | float64 | 8 columns. Null for folds not run. |
| `depth`, `learning_rate`, `iterations`, `l2_leaf_reg`, `random_strength`, `subsample`, `auto_class_weights` | | The settings used. For the defaults these are CatBoost's defaults, with `learning_rate` the mean resolved value. |
| `seconds` | float64 | Wall time. |
| `fail_reason` | str | Null unless failed. |

## Search summary (search-run metrics)

| metric | notes |
|---|---|
| `configurations_used` | Counted toward the 40. |
| `hours_used` | Research R7. |
| `n_complete`, `n_pruned`, `n_failed`, `n_interrupted` | |
| `best_score`, `best_configuration` | Absent if nothing completed. |
| `defaults_score` | Configuration 0's score (SC-003). |
| `gain_over_defaults` | `best_score − defaults_score`. It may be 0. |
| `budget_spent` | 1 when no further configuration will start. |

## Final run (one per top-3 configuration)

Feature 002's run record (parent with 8 child runs) with these additions:

| where | name | notes |
|---|---|---|
| tag | `feature` | `003-catboost-stage1-search` |
| tag | `search_run_id` | The search run. |
| tag | `selected_maximum` | `true` (FR-014). |
| param | `configuration` | Trial number. |
| param | `auprc_rank` | 1, 2 or 3. |
| param | `search_score` | The configuration's 4-fold search score. |
| param | `catboost.<setting>` | Every setting actually used. |
| param | `search_fingerprint` | Lets a rerun of the final-runs command skip finished runs. |

The traces are feature 002's out-of-fold trace set, and load with
`tracking.load_traces(parent_id)`.
