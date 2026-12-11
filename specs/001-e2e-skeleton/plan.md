# Implementation Plan: End-to-end skeleton

**Branch**: `main` (spec directory `001-e2e-skeleton`; no feature branch) | **Date**: 2026-12-11 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-e2e-skeleton/spec.md`

## Summary

Prove that every stage of the v2 SWD detector connects, and that every number traces to a
logged run, before any feature engineering, U-Net or search is added. All 50 recordings are
read from `data/raw/`, put through the fixed signal chain (Principle VI) and cached. The
cached signal is cut into 2 s windows every 0.5 s, and four simple descriptors are computed
per window. An untuned logistic regression is trained under 8-fold leave-one-animal-out
(LOAO) cross-validation. Each evaluation animal's window probabilities form a trace, which
a separate event-formation stage (threshold 0.5, merge gap 0.5 s, minimum duration 1.0 s)
turns into events. Events are scored with `timescoring` using one frozen, rodent-scale
parameter object, pooled per animal, summarised as mean ± SD across the 8 animals, and
logged to MLflow as one parent run with 8 child runs.

**Scope of the baseline.** The logistic regression and its four descriptors are
scaffolding. They exist only to carry real numbers through every stage. They are not a
third model in the project's comparison, which remains the feature pipeline (CatBoost) vs
the U-Net (constitution, Scope). Full feature engineering for CatBoost is a later feature.
That feature extends the window table, whose descriptor set is part of its cache key.

Two findings from research shaped the design. Both are now in the constitution (amended
to 1.0.1). See [research.md](research.md) R1 and R2:

- **No tsflex.** No release supports Python 3.13, so windowing uses numpy's
  `sliding_window_view`.
- **MLflow on SQLite.** MLflow 3.18 refuses a directory store (`./mlruns`) by default.
  Tracking uses a local SQLite file, `artifacts/mlflow/mlflow.db`, with artifacts beside
  it.

## Technical Context

**Language/Version**: Python 3.13 (uv-managed, `src/` layout)

**Primary Dependencies**: h5py (read MATLAB v7.3), scipy (`resample_poly`, Butterworth
`sosfiltfilt`, descriptors), numpy (`sliding_window_view` windowing), scikit-learn
(`LogisticRegression`, `average_precision_score`, `cohen_kappa_score`), timescoring
(SzCORE scorer), polars + pyarrow (window and event tables, Parquet), mlflow (tracking;
**to be added** with `uv add mlflow`). All except mlflow are already dependencies.

**Storage**: Local files only. Prepared-recording cache under `data/interim/prepared/`
(`.npy` + JSON manifest). Window-table cache under `data/interim/windows/` (Parquet).
MLflow store at `artifacts/mlflow/` (SQLite DB + artifact root). All paths are already
gitignored (`data/**`, `artifacts/**`, `*.db`).

**Testing**: pytest (`uv run pytest`). Unit tests use synthetic arrays. Tests that need the
real data or caches skip when those are absent.

**Target Platform**: macOS on Apple silicon (M4), single machine. No GPU needed for this
feature.

**Project Type**: Python library (`src/mouse_seizure/`) driven by two thin scripts in
`experiments/`.

**Performance Goals**: Full 8-fold run from cached data in < 30 min (SC-002). Expected
roughly 5–10 min: about 6.9 M training windows × 4 descriptors, a seconds-scale logistic
fit per fold, and scoring on a 10 Hz grid. One-off preparation of all 50 recordings is
expected to take 15–30 min. It has no target.

**Constraints**: Results reproduce exactly when re-run (SC-004), so every step is
deterministic with no unseeded randomness. No test-split recording enters training,
prediction or scoring (SC-006). Peak memory stays within a laptop's budget: recordings are
processed one at a time, and per-window descriptors are computed in chunks.

**Scale/Scope**: 40 training recordings (8 animals, 1000 Hz, about 962.2 h, 22,057
events), 10 test recordings (10 animals, 400 Hz). About 5.5 GB of float32 signal cached at
400 Hz for the training split.

## Constitution Check

*GATE: checked before Phase 0 and re-checked after Phase 1, against constitution 1.0.1.
Result: **PASS**.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Animal is the unit | Animal ID comes from the filename regex, never `mID`, and carries a split prefix (`train_M3`, `test_M3`). Folds are by animal. Every metric is pooled per animal and summarised over n = 8 animals. | PASS |
| II. One dev loop, one final eval | 8-fold LOAO over training animals only. The CV entry point rejects any recording whose split is not `train`, and a test asserts this (SC-006). Nothing is selected in this feature (all values fixed), so the LOAO number is an untuned baseline, not a selected maximum. The README re-evaluation note belongs to the final-evaluation feature. | PASS |
| III. Model and post-processing searched separately | No search here. The design enables it: event formation is its own module, taking a trace and settings only (FR-012), and out-of-fold traces are saved as run artifacts (FR-018) for a later stage-2 search. | PASS (enabling) |
| IV. Rodent-scale scoring in code | One frozen `SCORING` object in `config.py`. The scoring module builds `EventScoring.Parameters` only from it, and no function takes scoring parameters. A test asserts the values and inspects public signatures. Values documented in README (task). | PASS |
| V. One job per metric | All metrics in the constitution table are computed. A `metric_jobs.json` artifact on the parent run maps each metric to its job. AUPRC and event precision are tagged as diagnostics. No deliverable is produced. | PASS |
| VI. Data facts fixed | h5py read with ravel; zero-padded run-length detection; trailing truncated event dropped on test with the count reported; burden not computed on test; `resample_poly` to 400 Hz; labels index-mapped; 4th-order 1–100 Hz zero-phase Butterworth; per-session z-score; no notch. No windows are removed for artifacts. | PASS |
| VII. Libraries; small codebase | Windowing uses `sliding_window_view`, as amended in 1.0.1. Everything else uses the named libraries. Event formation is hand-written, as VII directs. No backend abstraction. | PASS |
| VIII. Claims measured and logged | Every metric is logged to MLflow with settings, git commit and dirty flag. No comparisons are made, so no paired tests are needed. SC-005 is logged as a finding, not hidden. | PASS |
| IX. One vocabulary | Code and docs use *window, trace, mask, event, burden, sample-level / event-level, evaluation animal / test split*. "Trial" and "epoch" are not used. The glossary (`docs/glossary.md`) is created in this feature, as the first to use these terms. No HTML deliverable. | PASS |
| Scope: Tracking | MLflow with a local SQLite backend at `artifacts/mlflow/mlflow.db`, as amended in 1.0.1 (research R2). | PASS |
| Workflow gates | `uv run pytest`, `ruff check`, `ruff format` clean; numbers in MLflow. | Planned |

**Post-design re-check (after Phase 1)**: unchanged. The data model, contracts and
quickstart add no new dependency or abstraction. The scoring contract exposes no parameter
argument. The CV contract enforces training-split input.

## Project Structure

### Documentation (this feature)

```text
specs/001-e2e-skeleton/
├── plan.md              # This file
├── research.md          # Phase 0: decisions R1–R12
├── data-model.md        # Phase 1: entities, table schemas, cache manifest
├── quickstart.md        # Phase 1: validation run guide
├── contracts/
│   ├── cli.md           # the two experiment commands
│   ├── library.md       # public functions of src/mouse_seizure modules
│   └── run-record.md    # MLflow parent/child run layout
├── checklists/
│   └── requirements.md  # from /speckit-specify
└── tasks.md             # Phase 2 (/speckit-tasks, not created here)
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── __init__.py
├── config.py        # paths, signal chain, window, event and SCORING constants (frozen)
├── io.py            # read .mat (h5py, ravel), parse filename → split-prefixed animal ID
├── preprocess.py    # resample, label index-map, band-pass, z-score, mask→events, truncation drop
├── prepare.py       # prepare + cache recordings; load cache; dataset totals
├── windows.py       # sliding windows, majority labels, 4 descriptors, window-table cache
├── baseline.py      # untuned logistic-regression baseline (fit / predict_proba)
├── events.py        # trace → events (threshold, merge gap, minimum duration); separate stage
├── scoring.py       # timescoring with SCORING only; per-animal pooled metrics; summary
├── loao.py          # LOAO folds over training animals; run loop
└── tracking.py      # MLflow store setup, git commit + dirty flag, artifact logging

experiments/
├── prepare_data.py  # prepare and validate all 50 recordings (US1)
└── skeleton_loao.py # one 8-fold LOAO run, logged to MLflow (US2, US3)

tests/
├── test_io.py
├── test_preprocess.py
├── test_windows.py
├── test_events.py
├── test_scoring.py
├── test_loao.py
├── test_tracking.py
└── test_dataset_totals.py   # reads the cache manifest; skips if no cache

docs/
└── glossary.md      # Principle IX vocabulary (first version)
```

**Structure Decision**: single library in `src/mouse_seizure/` (src layout, per the global
instructions), with entry scripts in `experiments/` and flat tests in `tests/`. Each module
maps to one pipeline stage, so later features replace a module without changing its
neighbours: U-Net replaces `baseline.py` + `windows.py`, and stage-2 search drives
`events.py`. The stale `__pycache__` files from v1 in `src/` and `tests/` are not part of
the build. Removing them is a housekeeping task.

## Complexity Tracking

No violations. The tsflex deviation found during research was resolved by constitution
amendment 1.0.1.
