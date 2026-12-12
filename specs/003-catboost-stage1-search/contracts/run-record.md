# Contract: MLflow run records

Experiment `catboost-stage1`, in the project's SQLite store
(`artifacts/mlflow/mlflow.db`). Three kinds of run, told apart by the `run_kind` tag.

## Search run (`run_kind = search`)

One per study. It is created with the study and reopened by every chunk.

- **Tags**: `feature = 003-catboost-stage1-search`, `git_commit`, `git_dirty` (from the
  first chunk), `study_name`.
- **Params**:
  - `space.<setting>` (range or choices)
  - `folds`
  - `budget.max_configurations`, `budget.max_hours`, `budget.chunk_hours`
  - `pruning.n_startup`, `pruning.at_fold`
  - `sampler_seed`, `fingerprint`
  - the screening and fixed CatBoost settings
- **Metrics**: data-model "Search summary", updated at the end of each chunk.
- **Artifacts**: `configurations.parquet` and `search_space.json`, overwritten each
  chunk.

## Configuration run (`run_kind = search_config`)

Nested under the search run, one per configuration.

- **Tags**: `configuration`, `role`, `status`, `git_commit`, `git_dirty` (of the chunk
  that ran it).
- **Params**: the settings used. For the defaults: `role = defaults` and
  `learning_rate_resolved` per fold.
- **Metrics**: `auprc_<animal>` for each fold that ran, `score` (complete only),
  `seconds`.
- **No artifacts.**

## Final run (`run_kind = cv_parent`, with 8 `cv_fold` children)

Feature 002's layout ([../../002-catboost-features/contracts/run-record.md](../../002-catboost-features/contracts/run-record.md)),
with these differences:

- **Tags**: `feature = 003-catboost-stage1-search`, `search_run_id`,
  `selected_maximum = true`.
- **Params**:
  - `configuration`, `auprc_rank`, `search_score`, `search_fingerprint`
  - every CatBoost setting used, as `catboost.<setting>`
- Everything else is as in feature 002: screening and importances per child, traces, and
  `selection_stability.parquet`.

## Guarantees

- For each final run, `tracking.load_traces(parent_id)` returns 40 recordings and 8
  animals (SC-004).
- `configurations.parquet` on the search run lists every configuration, including
  interrupted ones (SC-007).
- No figures are logged.
