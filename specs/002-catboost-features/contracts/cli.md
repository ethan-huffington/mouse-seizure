# Contract: experiment commands

Run from the repository root. These commands take no arguments; all settings live in
`config.py`.

## `uv run python experiments/compute_features.py`

Builds or reuses a feature table for every training recording (US1).

- **Precondition**: the prepared cache exists. If it is missing, it is built first, as in
  feature 001.
- **Writes**: `data/interim/feature_tables/` only.
- **Stdout**: one `built` or `cached` line per recording, then the totals: recordings,
  windows and candidate features, plus the wall time.
- **Exit codes**:
  - `0`: every table aligns with its window table and every value is finite.
  - `1`: an alignment or finiteness check failed. The output names the recording and
    the feature.

## `uv run python experiments/catboost_loao.py`

Runs screening and CatBoost under 8-fold LOAO, then logs to MLflow experiment
`catboost-features` (US2–US4).

- **Precondition**: feature tables are built or reused first.
- **Reads**: training-split caches only.
- **Stdout**:
  - One line per fold: evaluation animal, number of features selected, probe failures,
    event sensitivity, false alarms per hour, and AUPRC against prevalence.
  - The selection-stability table (feature, family, folds selected).
  - The mean ± SD summary.
  - The parent run ID.
- **Exit codes**: `0` on completion, including when a fold misses SC-005 or a probe
  fails. Both are printed and logged as findings. The command exits non-zero only on an
  error, such as a fold that selects no features.
- **Long runs**: use `caffeinate -i uv run python experiments/catboost_loao.py`.

## `uv run python experiments/skeleton_loao.py` (feature 001, changed internally)

The output and the logged metrics are unchanged. The baseline now runs through the
model-agnostic loop. This is the regression check against run `12fedec2`.
