# Quickstart: validate the CatBoost feature pipeline

These steps check the feature end to end. The interfaces are in [contracts/](contracts/)
and the table schemas are in [data-model.md](data-model.md).

## Prerequisites

- Feature 001's prepared cache exists (`data/interim/prepared/`). If not, run
  `experiments/prepare_data.py`.
- tsfresh has been added (`uv add tsfresh`), as part of this feature's tasks.

## 1. Tests and lint

```bash
uv run pytest
ruff check --fix && ruff format
```

Expected: everything passes. The tests cover several checks:

| check | what it asserts |
|---|---|
| feature 001 suite | unchanged |
| feature finiteness | every value is finite, including on flat and saturated windows |
| screening isolation | the evaluation animal's data never reaches screening |
| probe rejection | a drift probe is rejected on synthetic clustered data |
| determinism | repeated runs give identical results |
| no selection | a fold that selects nothing raises an error naming the fold |
| trace reload | `load_traces` returns the traces from a parent run ID |

## 2. Regression: feature 001 still reproduces

```bash
uv run python experiments/skeleton_loao.py
```

Expected: event sensitivity 0.9751 and 135.88 false alarms per hour, identical to run
`12fedec2`. The baseline now runs through the model-agnostic loop, and its numbers must
not move.

## 3. Compute features (US1)

```bash
caffeinate -i uv run python experiments/compute_features.py
```

Expected:
- Exit code 0.
- 40 recordings, about 6.9 M windows, 29 features.
- Wall time under 2 h (SC-002).

Run it again: every recording should report `cached`. Then
`uv run pytest tests/test_feature_tables.py` runs instead of skipping (SC-001).

## 4. Screening and CatBoost LOAO (US2, US3)

```bash
caffeinate -i uv run python experiments/catboost_loao.py
```

Expected:
- 8 fold lines and `probe failures = 0` in every fold.
- A selection-stability table, then the summary over n = 8.
- Wall time under 2 h (SC-002).
- AUPRC above prevalence in every fold (SC-005). If a fold misses, report it as a finding.

Event metrics at the fixed 0.5 threshold are provisional (spec Assumptions).

## 5. Traceability and trace reuse (US4)

```bash
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
```

In experiment `catboost-features`, the parent run has 8 children. Each child holds
`screening.parquet`, `importances.parquet`, `trace.parquet` and `events.parquet`.

Then check that the traces reload from the parent run ID alone:

```bash
uv run python -c "from mouse_seizure import tracking; tracking.open_experiment('catboost-features'); t = tracking.load_traces('<parent_id>'); print(t['recording_id'].n_unique(), t['animal_id'].n_unique())"
```

Expected: `40 8` (SC-006).

## 6. Reproducibility (SC-004)

Run step 4 again with no code change. Every selection, probability and metric should be
identical.
