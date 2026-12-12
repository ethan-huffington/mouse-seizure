# Contract: library interfaces (new and changed)

The signatures here are indicative. The names and the role of each argument are binding.

## config (additions)

- `FEATURE_TABLES_DIR`: `data/interim/feature_tables`.
- `FEATURES_VERSION`: an int. Bump it whenever any feature definition changes.
- `CATBOOST`: `{"random_seed": 0, "thread_count": -1, "verbose": 0, "allow_writing_files": False}`.
  Everything else is the library default, with no class weights.
- `SCREENING`: a frozen dataclass with these fields:

  | field | value |
  |---|---|
  | `fdr_level` | 0.05 |
  | `min_votes` | 4 |
  | `match_window_s` | (10.0, 60.0) |
  | `n_probes` | 3 |
  | `seed` | 0 |

## features

- `REGISTRY: tuple[Feature, ...]`: each entry has `name`, `family` and `definition`.
  There are 29 entries (see [research.md](../research.md) R1).
- `FEATURE_NAMES: tuple[str, ...]`
- `compute(signal: ndarray) -> dict[str, ndarray]`: one float32 array per feature, one
  value per window, all finite.
- `build_feature_table(window_table: pl.DataFrame, signal: ndarray) -> pl.DataFrame`:
  copies the window table's base columns, then adds the features.
- `feature_table(rec: Recording) -> tuple[pl.DataFrame, str]`: returns the cached table
  (building it if needed) and the status, `"built"` or `"cached"`.

## screening

- `matched_sample(table: pl.DataFrame, seed: int) -> pl.DataFrame`: the matched pairs for
  one recording, with probe columns appended.
- `screen_fold(fold: Fold, training_tables: dict[str, list[pl.DataFrame]]) -> Screening`:
  - `training_tables` maps each training animal to its recordings' feature tables.
  - The function never receives the evaluation animal's tables.
  - It returns the long screening table, the fold selection, `selected: tuple[str, ...]`
    and `probe_failures: int`.
  - It raises `ValueError` naming the fold if nothing is selected.

## catboost_model

- `fit(X: ndarray, y: ndarray) -> CatBoostClassifier`: uses `config.CATBOOST`.
- `predict_proba(model, X) -> ndarray`
- `importances(model, names: list[str]) -> pl.DataFrame`
- `fit_fold(fold: Fold, training_tables) -> FoldFit`: screens the fold, then fits on the
  selected features. The returned `predict` selects those same columns. Its artifacts are
  `screening` and `importances`.

## loao (changed)

- `FoldFit`: a dataclass with `predict: Callable[[pl.DataFrame], ndarray]`,
  `artifacts: dict[str, pl.DataFrame]`, `params: dict[str, str]` and
  `metrics: dict[str, float]` (fit-time metrics such as `probe_failures`, logged on the
  child run).
- `run(recordings, tables: dict[str, pl.DataFrame], fit_fold) -> CVResult`:
  - It first rejects non-training recordings, before any work (SC-006 of feature 001,
    SC-003 here).
  - For each fold, it passes `fit_fold` only the training animals' tables.
  - `CVResult` gains `fold_artifacts`, `fold_params` and `fold_metrics`, all keyed by
    evaluation animal.
  - Trace tables now include `animal_id`.

## baseline (feature 001)

- `fit_fold(fold, training_tables) -> FoldFit`: wraps the existing `fit` and
  `predict_proba` on `config.DESCRIPTORS`. It has no artifacts.

## tracking (changed)

- `open_experiment(name: str) -> str`
- `log_cv(result, settings, *, feature: str, extra_artifacts: dict[str, pl.DataFrame | dict | list] | None = None, extra_metrics: dict[str, float] | None = None) -> str`:
  - Also logs each fold's `artifacts` as `<name>.parquet`, and its `params` and
    `metrics`, on the child run.
  - Writes `extra_artifacts` (tables as Parquet, others as JSON) and `extra_metrics` on
    the parent run.
- `load_traces(parent_run_id: str) -> pl.DataFrame`: concatenates every child's
  `trace.parquet` (SC-006).
