# Implementation Plan: CatBoost feature pipeline

**Branch**: `main` (spec directory `002-catboost-features`; no feature branch) | **Date**: 2026-12-11 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/002-catboost-features/spec.md`

## Summary

This feature adds the feature model to feature 001's pipeline.

- **Candidate features.** 29 features are computed per window, chosen from v1's measured
  ablations, and cached per recording.
- **Screening.** Inside each of the 8 LOAO folds, features are screened with tsfresh's
  relevance test, run separately on each of the 7 training animals. A feature is kept if
  it passes in at least 4 of them.
- **Model.** CatBoost is trained unweighted, with default settings, on each fold's
  selected features.
- **Traces.** Out-of-fold traces for all 40 training recordings go through feature 001's
  event formation, scoring and MLflow logging, all unchanged. They can be loaded back from
  the parent run ID for the stage-2 search.

Research changed one part of the screening design ([research.md](research.md) R3). A pilot
on the real cached windows showed that a per-animal test on unmatched windows lets
slowly drifting noise through:

| How each animal is sampled | Drift probes passing the vote |
|---|---|
| All windows | 5 of 8 animals for a single probe, enough to win a 4-of-7 vote |
| Event windows vs non-seizure windows from anywhere in the recording | 3 of 5 probes |
| Each event vs a non-seizure window **10–60 s from the same event** | **0 of 5** |

The cause is that seizures cluster in time. Any slow drift lines up with them by chance
within an animal, and local matching cancels that. The vote the owner chose is kept;
local matching decides which windows enter each animal's test. Three drift probes also
run in every screen as a built-in control.

## Technical Context

**Language/Version**: Python 3.13 (uv, `src/` layout).

**Primary Dependencies**:
- Already present: catboost 1.2.10, pywavelets, scipy, numpy, polars, mlflow, timescoring.
- **To add**: tsfresh 0.21.2 (`uv add tsfresh`). It brings statsmodels, numba and stumpy.
  It was tested against the project's pins (pandas 3.0.5, numpy 2.5.2) and imports
  cleanly.

**Storage**:
- Feature tables go in `data/interim/feature_tables/`, one Parquet file per recording
  plus a key file. This is a new directory, because `data/interim/features/` still holds
  v1's cache.
- MLflow uses the existing SQLite store, with a new experiment named `catboost-features`.

**Testing**: pytest on synthetic data, plus real-data checks that skip when the caches are
absent. The feature 001 suite must keep passing unchanged.

**Target Platform**: Apple M4 laptop (10 cores), CPU only.

**Project Type**: The `src/mouse_seizure/` library, driven by scripts in `experiments/`.

**Performance Goals** (SC-002):
- Feature computation: one-off, estimated 20–60 min for 6.9 M windows, against a 2 h
  budget.
- LOAO run: about 25 min for 8 folds from cache, against a 2 h budget. Measured at about
  3.1 min per fold for CatBoost defaults on 6 M rows × 29 features, extrapolated
  linearly from a 600 k-row benchmark.

**Constraints**:
- Deterministic (SC-004). CatBoost with a fixed seed reproduced its probabilities exactly
  in the benchmark. Screening samples come from seeded generators keyed per recording.
- No window of the evaluation animal enters screening or training (SC-003).
- No test-split recording is touched.

**Scale/Scope**: 40 training recordings, about 6.9 M windows, 29 candidate features plus 3
probe columns at screening time, and 8 folds.

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1, against constitution 1.0.1.
Result: **PASS**, with one note recorded under VIII.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Animal is the unit | Screening decides by a vote across training animals, each tested separately. Folds are by animal, and metrics are pooled per animal and summarised over n = 8. | PASS |
| II. One dev loop, one final eval | Screening and training run inside each fold, on its 7 training animals only (SC-003 check). Nothing touches the test split. Nothing is tuned, so the LOAO number is untuned. | PASS |
| III. Separate searches | Out-of-fold traces for all 40 recordings are saved and loadable from the parent run ID (`tracking.load_traces`), ready for the stage-2 search without refitting. | PASS (enabling) |
| IV. Rodent-scale scoring | Feature 001's `scoring` module and `config.SCORING` are reused unchanged. | PASS |
| V. One job per metric | Same metric table and `metric_jobs.json` as feature 001. | PASS |
| VI. Data facts | Same prepared recordings and windows. Every feature has a finite fallback, and no window is removed. | PASS |
| VII. Libraries; small codebase | tsfresh for screening, CatBoost for the model, pywavelets and scipy for features. The LOAO loop becomes model-agnostic (one callable per fold), which the rule permits now that two working models exist: the baseline and CatBoost. | PASS |
| VIII. Claims no stronger than the data | Drift-probe controls in every screen. Probe votes are logged, and a probe reaching the vote threshold is logged as a finding. **Note:** the candidate set was informed by v1's ablations on these same 8 training animals. That is selection on development data, made outside this feature's loop, so this feature's LOAO numbers are mildly optimistic. Results must say so. The test split is unaffected. | PASS with note |
| IX. One vocabulary | New terms (candidate feature, family, screening, matched sample, probe, out-of-fold trace set, feature importance) are added to `docs/glossary.md`. | PASS |
| Workflow gates | pytest, ruff, numbers in MLflow. Feature 001's logged metrics must still reproduce after the LOAO refactor (regression check against run `12fedec2`). | Planned |

**Post-design re-check**: unchanged. The contracts add no parameter path to scoring.
Screening's contract takes training tables only. The refactored `loao.run` keeps
feature 001's test-split rejection before any work.

## Project Structure

### Documentation (this feature)

```text
specs/002-catboost-features/
├── plan.md
├── research.md          # R1–R9
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── cli.md
│   ├── library.md
│   └── run-record.md
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── config.py          # + FEATURE_TABLES_DIR, CATBOOST, SCREENING settings
├── features.py        # NEW: 29-feature registry (name, family, definition) + computation + cache
├── screening.py       # NEW: matched sampling, per-animal tsfresh test, vote, probes
├── catboost_model.py  # NEW: fit / predict_proba / importances (unweighted defaults, seeded)
├── loao.py            # CHANGED: model-agnostic run(recordings, tables, fit_fold)
├── tracking.py        # CHANGED: experiment/feature arguments, fold artifacts, load_traces()
└── (io, preprocess, prepare, windows, baseline, events, scoring: unchanged)

experiments/
├── compute_features.py   # NEW: build or reuse feature tables for all training recordings (US1)
├── catboost_loao.py      # NEW: screening + CatBoost LOAO, logged (US2–US4)
└── skeleton_loao.py      # CHANGED: passes the baseline as a fold callable; same output

tests/
├── test_features.py      # NEW
├── test_screening.py     # NEW
├── test_catboost_model.py# NEW
├── test_loao.py          # CHANGED: model-agnostic loop; baseline path still reproducible
├── test_tracking.py      # CHANGED: fold artifacts, load_traces
└── test_feature_tables.py# NEW: real-data alignment check (skips without cache)
```

**Structure Decision**: one module per new stage, as in feature 001.

- `features.py` parallels `windows.py`.
- `screening.py` is its own stage, because it is the part most likely to be revisited.
- `catboost_model.py` parallels `baseline.py`.

The only shared-code change is making `loao.run` take a per-fold callable. That lets the
baseline and CatBoost share one loop and one scoring path, so neither can drift from the
other.

## Complexity Tracking

No violations.
