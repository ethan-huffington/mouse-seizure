# Contract: MLflow run record

This record extends feature 001's layout ([../../001-e2e-skeleton/contracts/run-record.md](../../001-e2e-skeleton/contracts/run-record.md)).
Everything stated there still holds. Only the differences are listed below.

**Experiment**: `catboost-features`, in the same SQLite store (`artifacts/mlflow/mlflow.db`).

## Parent run

**Tags**
- `feature = 002-catboost-features`
- `run_kind = cv_parent`

**Params**, added to feature 001's signal, window, event and scoring params:

| group | params |
|---|---|
| model | `model = catboost`, `catboost.random_seed`, `catboost.thread_count` (as resolved), `catboost.iterations` (as fitted), `class_weights = none` |
| features | `features_version`, `n_candidate_features = 29`, `candidate_features` (comma-joined) |
| screening | `screening.fdr_level`, `screening.min_votes`, `screening.match_window_s`, `screening.n_probes`, `screening.seed`, `screening.sample = local_matched` |

**Metrics**, added to feature 001's per-metric `*_mean`, `*_sd` and `*_n`:
- `n_selected_mean`, `n_selected_min`, `n_selected_max`
- `probe_failures_total` (0 expected)
- `sc005_folds_beating_prevalence`

**Artifacts**, added to feature 001's set:
- `candidate_features.json`: the registry (name, family, definition)
- `selection_stability.parquet`

## Child run (one per evaluation animal)

**Params**:
- `training_animals`
- `n_selected`
- `selected_features` (comma-joined)

**Metrics**:
- feature 001's per-animal metrics
- `probe_failures`

**Artifacts**:
- `trace.parquet`, which now includes `animal_id`
- `events.parquet`
- `screening.parquet`
- `importances.parquet`

## Guarantees

- `tracking.load_traces(parent_id)` returns 40 recordings and 8 animals, using only the
  parent run ID.
- No figures are logged.
