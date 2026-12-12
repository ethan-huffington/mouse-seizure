# Quickstart: validate the CatBoost stage-1 search

These steps check the feature end to end. The interfaces are in [contracts/](contracts/),
and the tables and states are in [data-model.md](data-model.md).

## Prerequisites

- Feature 002's feature tables exist (`data/interim/feature_tables/`). If not, run
  `experiments/compute_features.py`.
- Optuna has been added (`uv add optuna`), as part of this feature's tasks.

## 1. Tests and lint

```bash
uv run pytest
ruff check --fix && ruff format
```

Expected: everything passes. The new tests cover:

| check | what it asserts |
|---|---|
| grouped folds | 4 pairs in sorted order; every animal held out once; test animals rejected |
| screening isolation | a grouped fold's held-out pair never reaches screening or training |
| defaults first | configuration 0 is the defaults and searches nothing |
| pruning | a below-median configuration stops after fold 2 and is never best |
| budget | the cap counts complete, pruned and failed configurations, not interrupted ones |
| resume | an interrupted configuration is marked, excluded from the cap, and the search continues |
| fingerprint | resuming with a changed setting is refused, naming the change |
| failure | a configuration that raises is recorded with its reason, and the search continues |
| determinism | an uninterrupted search proposes the same configurations; a final run repeats exactly |

## 2. Regressions

```bash
uv run python experiments/skeleton_loao.py     # identical to 12fedec2
caffeinate -s uv run python experiments/catboost_loao.py   # identical to b2ed33ac
```

The refactored `Fold`, screening and CatBoost wrapper must not move feature 001 or 002's
numbers.

## 3. Search (US1, US3)

```bash
caffeinate -s uv run python experiments/catboost_search.py
```

Expected:
- Configuration 0 is the defaults. Configurations 0–4 are never pruned.
- The chunk stops at the first of 40 configurations, 12 h in total, or 8 h in this
  invocation. Run it again until it reports the budget spent (about 2 chunks).
- **Resume check**: interrupt a chunk with Ctrl-C partway through a configuration, then
  rerun. The interrupted configuration is reported, not counted, and the search
  continues (SC-002).
- At the end: the top 3, and the defaults' score beside the best (SC-003). Total time is
  within 12 h plus one configuration (SC-001).

## 4. Final runs (US2)

```bash
caffeinate -s uv run python experiments/catboost_finals.py
```

Expected:
- 3 final runs, each 8 folds, each labelled a selected maximum.
- A comparison against feature 002's `b2ed33ac`.
- AUPRC above prevalence in every fold of every run (SC-008).

## 5. Traceability (US3)

```bash
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
```

In experiment `catboost-stage1`:
- 1 search run with one nested run per configuration, plus `configurations.parquet`.
- 3 final runs in feature 002's layout, each tagged with `search_run_id`,
  `configuration` and `auprc_rank`.

Traces reload from each final run's ID alone (SC-004):

```bash
uv run python -c "from mouse_seizure import tracking; tracking.open_experiment('catboost-stage1'); t = tracking.load_traces('<parent_id>'); print(t['recording_id'].n_unique(), t['animal_id'].n_unique())"
```

Expected: `40 8`.

## 6. Reproducibility (SC-005)

Refit the rank-1 configuration under 8-fold LOAO without logging, in a short
`uv run python -c` script: `loao.run` with
`catboost_model.make_fit_fold(search.params_of(search.top(study, 1)[0]))`. Then compare
with its logged run. Every probability (against `tracking.load_traces(parent_id)`) and
every per-animal metric must be identical.

## 7. Explanatory page (FR-020, SC-009)

```bash
uv run python experiments/make_search_figures.py
open docs/search-strategy.html
```

Expected:
- The schematic figure is unchanged.
- A search-history figure is present.
- The results section cites the search run and the three final runs by ID.
