---
description: "Task list for 002-catboost-features"
---

# Tasks: CatBoost feature pipeline

**Input**: Design documents from `specs/002-catboost-features/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Included. The spec requires automated checks: SC-003 (evaluation-animal and
test-split isolation), SC-004 (determinism) and SC-006 (trace reload). The constitution
gate requires `uv run pytest` to pass. Within each story, write the tests first and
confirm they fail before implementing.

**Organization**: one phase per user story. US1, US2 and US3 are P1; US4 is P2.
Interfaces are in [contracts/library.md](contracts/library.md). Field constraints are
cited as `data-model.md` `Entity.field`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1–US4 from spec.md

---

## Phase 1: Setup

- [ ] T001 Add tsfresh with `uv add tsfresh` (this updates `pyproject.toml` and `uv.lock`; never hand-edit them). Confirm that `uv run python -c "from tsfresh.feature_selection.relevance import calculate_relevance_table"` works.
- [ ] T002 [P] Add `data/interim/feature_tables/` as the cache location. No `.gitignore` change is needed, because `data/**` is already ignored. Confirm this with `git check-ignore -v data/interim/feature_tables/x.parquet`.

---

## Phase 2: Foundational (blocking)

**Purpose**: the settings and the model-agnostic LOAO loop that US2–US4 build on. Feature
001's behaviour must not change.

- [ ] T003 Extend `src/mouse_seizure/config.py` per [contracts/library.md](contracts/library.md) `config`. Each constant gets a provenance docstring.
  - `FEATURE_TABLES_DIR`
  - `FEATURES_VERSION = 1`
  - `CATBOOST` (research R5)
  - a frozen `ScreeningParams` dataclass with instance `SCREENING`, holding `fdr_level=0.05`, `min_votes=4`, `match_window_s=(10.0, 60.0)`, `n_probes=3` and `seed=0` (research R3)
  - `features_settings()` and `screening_settings()` helpers, for cache keys and logging
- [ ] T004 Refactor `src/mouse_seizure/loao.py` to the model-agnostic loop per research R6 and [contracts/library.md](contracts/library.md) `loao`.
  - Add a `FoldFit` dataclass with `predict`, `artifacts` and `params` (`data-model.md` `Fold fit.predict`, `Fold fit.artifacts`, `Fold fit.params`).
  - The new signature is `run(recordings, tables, fit_fold)`. The training-split check stays first, before any work.
  - Each fold passes `fit_fold` a dict mapping each training animal to its list of tables. The evaluation animal's tables are never passed.
  - Add `fold_artifacts` and `fold_params` to `CVResult`.
  - Add an `animal_id` column to trace tables (`data-model.md` `Out-of-fold trace set.animal_id`).
- [ ] T005 Add `fit_fold(fold, training_tables) -> FoldFit` to `src/mouse_seizure/baseline.py`. It wraps the existing `fit` and `predict_proba` on `config.DESCRIPTORS` and has no artifacts. Then update `experiments/skeleton_loao.py` to build window tables and call `loao.run(recordings, tables, baseline.fit_fold)`. Its printed output and logged settings must not change.
- [ ] T006 Update `tests/test_loao.py` for the new signature.
  - Keep every existing assertion: 8 folds, test-split rejection before work, end-to-end on synthetic animals, reproducibility.
  - Add a test that `fit_fold` never receives the evaluation animal's tables. Use a recording stub that asserts this.
  - Add a test that trace tables carry `animal_id`.
- [ ] T007 Regression check. Run `uv run pytest`, then `uv run python experiments/skeleton_loao.py`. Confirm event sensitivity mean 0.9751 and false alarms per hour 135.88, identical to run `12fedec2`. Stop and investigate if any metric moves.

**Checkpoint**: feature 001 is unchanged in behaviour, and the loop accepts any model.

---

## Phase 3: User Story 1 — Every window has a broad, cached feature set (P1) 🎯 MVP

**Goal**: 29 documented, finite features for every training window, cached per recording.

**Independent Test**: `experiments/compute_features.py` exits 0, and a second run reports
every recording `cached`.

### Tests for User Story 1 (write first; they must fail)

- [ ] T008 [P] [US1] Write `tests/test_features.py`. Registry checks:
  - 29 unique names (`data-model.md` `Candidate feature.name`).
  - Every family is one of the five allowed, and none is `artifact` (`data-model.md` `Candidate feature.family`).
  - Every entry has a non-empty one-line definition (`data-model.md` `Candidate feature.definition`).

  Value checks:
  - `compute` on noise returns one float32 array per feature, with length `n_windows`, all finite.
  - A flat signal and a saturated (clipped) signal give finite values for every feature (spec US1 scenario 4).
  - A 6 Hz spike-wave-like burst raises `autocorr_peak`, `rel_fundamental` and `log_teager_energy` above the noise windows.
  - `spectral_peak_freq` is about 6 Hz on a pure 6 Hz sine.
  - `hjorth_mobility` of a sine equals 2π·f/fs within 1%.

  Table checks:
  - `build_feature_table` copies `recording_id`, `animal_id`, `start_s` and `label` exactly from the window table (`data-model.md` Feature table).
- [ ] T009 [P] [US1] Write `tests/test_feature_tables.py`. It reads the real `data/interim/feature_tables/` and skips if the directory is empty. It asserts:
  - Exactly 40 training tables and none for the test split (`data-model.md` Feature table, validation).
  - Each table's row count, `start_s` and `label` equal its window table (SC-001).
  - There are no NaN or infinite values.

### Implementation for User Story 1

- [ ] T010 [US1] Implement `src/mouse_seizure/features.py` per research R1 and [contracts/library.md](contracts/library.md) `features`.
  - `REGISTRY` holds the 29 entries with name, family and definition (`data-model.md` Candidate feature).
  - `compute(signal)` uses `sliding_window_view` in chunks of about 20,000 windows, as `windows.py` does. It uses one rfft of the Hann-tapered window for spectral features, FFT autocorrelation for rhythmicity (v1's method, 3–12 Hz lags), and `pywt.wavedec(..., "db4", level=5, axis=1)` for wavelet features.
  - Permutation entropy uses order 3 and delay 2, computed from ordinal patterns vectorised with argsort.
  - Every fallback in research R1 applies, so outputs are finite.
  - `build_feature_table(window_table, signal)` produces the table (`data-model.md` Feature table).
  - `feature_table(rec)` caches to `config.FEATURE_TABLES_DIR` with a key file (research R7). The key covers `CACHE_FORMAT_VERSION`, the recording key, the window settings and `features_settings()`.
- [ ] T011 [US1] Implement `experiments/compute_features.py` per [contracts/cli.md](contracts/cli.md).
  - Prepare the cache if it is missing.
  - For each training recording, get its window table and feature table.
  - Print a `built` or `cached` line per recording, then the totals and the wall time.
  - Verify alignment and finiteness, and exit 1 naming the recording and feature on a failure.
- [ ] T012 [US1] Run `caffeinate -i uv run python experiments/compute_features.py`, then run it again.
  - Confirm exit 0, 40 recordings, about 6.9 M windows, 29 features and a wall time under 2 h (SC-002). The second run should report all `cached`.
  - Run `uv run pytest tests/test_feature_tables.py`, which should now pass rather than skip.
  - Note the wall time and the cache size.

**Checkpoint**: US1 is complete, and feature tables exist for all 40 training recordings.

---

## Phase 4: User Story 2 — Features are screened inside each fold, using training animals only (P1)

**Goal**: a per-fold selection by locally matched, per-animal tsfresh tests and a
4-of-7 vote, with drift-probe controls.

**Independent Test**: `screen_fold` on every fold of the real feature tables returns a
non-empty selection, zero probe failures, and a screening table built from training
animals only.

### Tests for User Story 2 (write first; they must fail)

- [ ] T013 [P] [US2] Write `tests/test_screening.py` on synthetic feature tables. Sampling checks:
  - `matched_sample` returns equal numbers of positives and negatives. Each positive is the middle window of a positive run (`data-model.md` `Matched screening sample.label`).
  - Each negative has label 0 and starts 10–60 s before or after its run.
  - A run with no eligible negative contributes no pair.
  - The same seed gives an identical sample.
  - Probe columns `probe_drift_0..2` are present (`data-model.md` `Matched screening sample.probe_drift_{0,1,2}`).

  Screening checks:
  - `screen_fold` selects a feature that separates the classes in 7 of 7 animals.
  - It rejects a feature that separates them in only 3.
  - It rejects a slowly drifting feature on synthetic data in which seizures cluster in time: the probe-rejection test of research R3, reproduced synthetically.
  - It drops a constant feature with reason `constant` (research R4).
  - It raises `ValueError` naming the fold when nothing is selected.
  - Probes are never selected, and `probe_failures` counts probes with ≥ 4 votes (`data-model.md` `Fold selection.votes`, `Fold selection.selected`).
  - The screening table has the columns and types of `data-model.md` Screening table, with one row per (training animal, feature or probe).
  - `screen_fold` never sees the evaluation animal: its argument contains only training animals, and the function asserts that.

### Implementation for User Story 2

- [ ] T014 [US2] Implement `src/mouse_seizure/screening.py` per research R3 and R4 and [contracts/library.md](contracts/library.md) `screening`.
  - `matched_sample(table, seed)`:
    - Positive runs come from the `label` column.
    - The middle window of each run is the positive. One negative comes from the 10–60 s band on either side.
    - The generator is seeded from a hash of `recording_id` and `SCREENING.seed`.
    - Three random-walk probe columns are added, z-scored per recording.
  - `screen_fold(fold, training_tables)`:
    - Concatenate each animal's matched samples.
    - Drop constant columns per animal.
    - Run `calculate_relevance_table(X, y, fdr_level=SCREENING.fdr_level, n_jobs=0)` per animal.
    - Build the long screening table (`data-model.md` `Screening table.p_value`, `Screening table.relevant`, `Screening table.n_pairs`, `Screening table.is_probe`).
    - Count votes, select candidates with at least `min_votes`, and count `probe_failures`.
    - Raise if the selection is empty.
    - Return a `Screening` dataclass.
- [ ] T015 [US2] Run `screen_fold` on all 8 folds of the real feature tables in an interactive check: `uv run python -c` with a short script, or a pytest marked to skip when the cache is absent, added to `tests/test_feature_tables.py`. Confirm every fold selects at least one feature with 0 probe failures. Note the per-fold selection counts.

**Checkpoint**: US2 is complete, and screening works on the real data.

---

## Phase 5: User Story 3 — One LOAO run of the untuned feature model (P1)

**Goal**: the CatBoost LOAO run with out-of-fold traces, events and per-animal metrics,
printed. No MLflow yet.

**Independent Test**: `experiments/catboost_loao.py` prints 8 fold lines and a summary over
n = 8 in under 2 h.

### Tests for User Story 3 (write first; they must fail)

- [ ] T016 [P] [US3] Write `tests/test_catboost_model.py`.
  - `fit` with `config.CATBOOST` produces no `catboost_info/` directory in the working directory.
  - Two fits give bit-identical `predict_proba` output (SC-004).
  - Probabilities lie in [0, 1].
  - `importances` returns one row per feature, summing to 100 (`data-model.md` `Feature importances.importance`).
  - `fit_fold` on synthetic tables returns a `FoldFit` whose `predict` uses only the selected columns, whose artifacts contain `screening` and `importances`, and whose params contain `n_selected` and `selected_features`.
- [ ] T017 [P] [US3] Extend `tests/test_loao.py` with an end-to-end CatBoost run on the synthetic 8-animal fixture, building feature tables through `features.feature_table`.
  - 8 folds.
  - Every recording has exactly one out-of-fold trace, from the fold holding out its animal (spec US3 scenario 2).
  - Event sensitivity is at least 0.8 on the loud synthetic bursts.
  - A repeat run gives identical per-animal tables.

### Implementation for User Story 3

- [ ] T018 [US3] Implement `src/mouse_seizure/catboost_model.py` per research R5 and [contracts/library.md](contracts/library.md) `catboost_model`.
  - `fit(X, y)` uses `CatBoostClassifier(**config.CATBOOST)`.
  - `predict_proba` returns the positive-class probability.
  - `importances(model, names)` returns a table (`data-model.md` Feature importances).
  - `fit_fold(fold, training_tables)` calls `screening.screen_fold`, then fits on the selected columns of the concatenated training tables. It returns a `FoldFit` with `artifacts={"screening": ..., "importances": ...}` and params `n_selected` and `selected_features`.
- [ ] T019 [US3] Implement `experiments/catboost_loao.py` per [contracts/cli.md](contracts/cli.md).
  - Prepare the cache and the feature tables if they are missing.
  - Load the training recordings and their feature tables, then call `loao.run(recordings, tables, catboost_model.fit_fold)`.
  - Print one line per fold: evaluation animal, `n_selected`, probe failures, event sensitivity, false alarms per hour, and AUPRC against prevalence. Flag SC-005 misses and probe failures as findings.
  - Print the selection-stability table built from `fold_artifacts["screening"]` (`data-model.md` `Selection stability.folds_selected`), then the summary and the wall time.
- [ ] T020 [US3] Run `caffeinate -i uv run python experiments/catboost_loao.py`. Confirm:
  - 8 folds.
  - Wall time under 2 h (SC-002).
  - 0 probe failures.
  - The SC-005 outcome per fold.

  Record the per-fold selection counts and the summary for the completion report.

**Checkpoint**: US1–US3 are complete, and the feature model has an untuned LOAO number.

---

## Phase 6: User Story 4 — Everything is traceable and the traces are reusable (P2)

**Goal**: the run logged to MLflow experiment `catboost-features`, with per-fold
screening, importances and traces, all reloadable from the parent run ID.

**Independent Test**: `tracking.load_traces(parent_id)` returns 40 recordings and 8
animals. The parent has 8 children with the artifacts in
[contracts/run-record.md](contracts/run-record.md).

### Tests for User Story 4 (write first; they must fail)

- [ ] T021 [P] [US4] Extend `tests/test_tracking.py`.
  - `log_cv(..., feature="002-catboost-features", extra_artifacts=..., extra_metrics=...)` logs each fold's artifacts as `<name>.parquet` and each fold's params on the child run.
  - It logs `extra_artifacts` on the parent (tables as Parquet, others as JSON) and `extra_metrics` as parent metrics.
  - `load_traces(parent_id)` returns every child's trace with `animal_id`, one row set per recording (`data-model.md` Out-of-fold trace set).
  - Feature 001's layout assertions still pass with `feature="001-e2e-skeleton"`.

### Implementation for User Story 4

- [ ] T022 [US4] Update `src/mouse_seizure/tracking.py` per research R8 and R9 and [contracts/library.md](contracts/library.md) `tracking`.
  - `open_experiment(name)` takes the experiment name.
  - `log_cv(result, settings, *, feature, extra_artifacts=None, extra_metrics=None)` writes the per-fold artifacts and params on child runs.
  - Add `load_traces(parent_run_id)`, which concatenates child `trace.parquet` files through MLflow.
  - Update `experiments/skeleton_loao.py` to pass `feature="001-e2e-skeleton"` and the experiment `e2e-skeleton`.
- [ ] T023 [US4] Extend `experiments/catboost_loao.py` (depends on T019 and T022). Log to the `catboost-features` experiment with:
  - All params in [contracts/run-record.md](contracts/run-record.md): signal, window, event, scoring, catboost (with the resolved thread count and fitted iterations), features and screening.
  - `extra_artifacts`: `candidate_features.json` from `features.REGISTRY`, and `selection_stability.parquet`.
  - `extra_metrics`: `n_selected_mean`, `n_selected_min`, `n_selected_max` and `probe_failures_total`.
  - Print the parent run ID at the end.
- [ ] T024 [US4] Run the LOAO command and validate it with quickstart steps 5–6.
  - The parent and child layout and artifacts are correct (SC-007).
  - `load_traces(parent_id)` gives 40 recordings and 8 animals (SC-006).
  - A second run with no code change gives identical selections, probabilities and metrics (SC-004).
  - Run `experiments/skeleton_loao.py` once more to confirm feature 001 still logs correctly to `e2e-skeleton`.

**Checkpoint**: all four stories are complete.

---

## Phase 7: Polish and cross-cutting

- [ ] T025 [P] Add the new terms to `docs/glossary.md`: candidate feature, family, screening, matched sample, drift probe, out-of-fold trace set, feature importance and selection stability. State that screening is feature selection, not artifact handling (Principle IX).
- [ ] T026 [P] Update `README.md`. Add `compute_features.py` and `catboost_loao.py` to "Running", and add a short "Feature model" section covering the 29 features in 5 families, the screening rule, and the caveat that LOAO numbers are mildly optimistic because the candidate set was informed by v1 on the same animals (plan, Constitution Check VIII).
- [ ] T027 [P] Record the measured outcomes in `specs/002-catboost-features/research.md`: feature computation time, LOAO wall time, per-fold selection counts, probe failures and selection stability. Do this under a new heading, "R10. Outcomes", that cites the parent run ID.
- [ ] T028 Run `ruff check --fix && ruff format` and `uv run pytest` from the repository root. Every check must be clean, with data-dependent tests skipping only when their caches are absent.
- [ ] T029 Run [quickstart.md](quickstart.md) top to bottom. Report SC-001 to SC-007 as pass or fail with the parent run ID, then give the owner the git commands to commit (the owner commits).

---

## Dependencies and execution order

### Phases

| phase | tasks | depends on |
|---|---|---|
| Setup | T001–T002 | nothing |
| Foundational | T003–T007 | T001; blocks all stories |
| US1 | T008–T012 | Phase 2 |
| US2 | T013–T015 | Phase 2 for the code; T015 needs US1's real tables (T012) |
| US3 | T016–T020 | US2's `screen_fold` (T014); T020 needs T012 |
| US4 | T021–T024 | T021–T022 after Phase 2; T023 needs T019; T024 needs T020 |
| Polish | T025–T029 | the stories each touches; T027 needs T024 |

### Story dependencies

US3 depends on US2, because `fit_fold` screens first. US1 and US2 are independent at the
code level. US4 is independent at the code level and needs US3 only for its real-data
validation.

### Within each story

Write the tests first and confirm they fail. Then implement the modules, then the
script, then the real-data run.

### Parallel opportunities

- **Setup**: T001 and T002.
- **US1**: tests T008 and T009 together.
- **US2**: T013 alongside US1's implementation, since its synthetic tests need no real
  tables.
- **US3**: tests T016 and T017 together.
- **US4**: T021 and T022 can be written while US3's run (T020) is in progress.
- **Polish**: T025, T026 and T027.
- **Long runs**: while T012's feature computation is running, T013–T014 (screening) and
  T016 and T018 (the CatBoost model, on synthetic data) can all be written.

## Parallel example: during the feature computation run (T012)

```bash
Task: "Write tests/test_screening.py"                                   # T013
Task: "Write tests/test_catboost_model.py"                              # T016
Task: "Implement src/mouse_seizure/screening.py"                        # T014 (after T013)
```

## Implementation strategy

1. **Foundation, then the regression check (T007).** The LOAO refactor touches feature
   001's verified path. Prove it unchanged before building on it.
2. **MVP = US1.** Feature tables are correct and cached. This is the slowest step and the
   one everything else depends on.
3. **US2, then US3.** Screening, then the untuned CatBoost number and traces.
4. **US4.** Traceability and trace reuse for stage 2.
5. **Polish.** Glossary, README caveat, recorded outcomes, lint and tests, and a full
   quickstart pass.

## Notes

- The baseline is not compared with CatBoost (owner's decision). Results report CatBoost
  alone.
- No Optuna search, U-Net or test-split work in this feature (FR-013).
- Do not commit. Give the owner the git commands at checkpoints.
