---
description: "Task list for 001-e2e-skeleton"
---

# Tasks: End-to-end skeleton

**Input**: Design documents from `specs/001-e2e-skeleton/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Included. The constitution requires a test asserting the rodent-scale scoring
parameters (Principle IV), and the spec requires an automated test-split isolation check
(SC-006). The acceptance scenarios map directly to unit tests on synthetic data. Within
each story, write the tests first and confirm they fail before implementing.

**Organization**: one phase per user story, in spec priority order: US1 and US2 are P1,
US3 is P2.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1 / US2 / US3, from spec.md
- Paths are relative to the repository root. Interfaces are in
  [contracts/library.md](contracts/library.md), and field constraints are cited as
  `data-model.md` `Entity.field`.

---

## Phase 1: Setup

**Purpose**: dependencies, housekeeping, vocabulary.

- [X] T001 Add MLflow as a dependency with `uv add mlflow` (updates `pyproject.toml` and `uv.lock`; never hand-edit), then confirm `uv run python -c "import mlflow"` works
- [X] T002 [P] Delete the stale v1 bytecode directories `src/mouse_seizure/__pycache__/`, `tests/__pycache__/` and `experiments/__pycache__/` (no v1 source remains; they only mislead imports)
- [X] T003 [P] Create `docs/glossary.md` defining, before any other document uses them, the Principle IX terms (window, trace, mask, event, burden, sample-level vs event-level, evaluation animal vs test split) and this feature's terms (recording, animal, fold, LOAO, prevalence, run record). State that "trial" and "epoch" are not used for data segments

---

## Phase 2: Foundational (blocking)

**Purpose**: the single settings module every stage reads. No user story can start before
it exists.

- [X] T004 Implement `src/mouse_seizure/config.py` per the `config` section of [contracts/library.md](contracts/library.md):
  - `project_root()` walks up to `pyproject.toml`.
  - Path constants `RAW_DIR`, `PREPARED_DIR` (`data/interim/prepared`), `WINDOWS_DIR` (`data/interim/windows`) and `MLFLOW_DIR` (`artifacts/mlflow`).
  - Signal constants (R9), window constants (R10), event constants and `TRACE_FS = 10` (R5), and `DESCRIPTORS` (R4).
  - Baseline settings (R3).
  - A frozen dataclass instance `SCORING` holding the five rodent-scale values (R6, Principle IV).
  - `CACHE_FORMAT_VERSION = 1`.
  - Each constant gets a one-line docstring giving its provenance.
- [X] T005 Write `tests/test_config.py`:
  - `SCORING` equals the rodent-scale values exactly: toleranceStart 0.5, toleranceEnd 0.5, minOverlap 0.0, maxEventDuration 60.0, minDurationBetweenEvents 0.5.
  - It is frozen (assignment raises).
  - `project_root()` contains `pyproject.toml` when called from another working directory.

**Checkpoint**: `uv run pytest tests/test_config.py` passes.

---

## Phase 3: User Story 1: Recordings are loaded and prepared correctly (P1) 🎯 MVP

**Goal**: all 40 training and 10 test recordings are read, put through the fixed signal
chain, windowed with descriptors, and cached. Re-running reuses the cache.

**Independent Test**: `uv run python experiments/prepare_data.py` exits 0 and reports 40
recordings, 8 animals, 22,570 events and 962.2 h for the training split. A second run
reports every recording as cached.

### Tests for User Story 1 (write first; they must fail)

- [X] T006 [P] [US1] Write `tests/test_io.py`:
  - `parse_name` maps `Day3_M5` → (`train`, `train_M5`) and `20240209_M3_MAT` → (`test`, `test_M3`), and raises `ValueError` on `foo` (`data-model.md` `Recording.split`, `Recording.animal_id`).
  - `train_M3` ≠ `test_M3` (spec US1 scenario 3).
  - `read_mat` returns 1-D arrays for tiny HDF5 files built in `tmp_path` with a `rec` group in both `(1, n)` and `(n, 1)` orientations.
  - A file whose `ecog` and `SWDlabel` lengths differ raises an error whose message contains the file name (FR-001).
- [X] T007 [P] [US1] Write `tests/test_preprocess.py`:
  - `resample_signal` is the identity at 400 Hz and gives length `round(n·2/5)` from 1000 Hz.
  - `resample_mask` output is binary with the same length, and onsets move by at most one sample (`data-model.md` `Recording.mask`).
  - `bandpass` keeps the phase of a 10 Hz sine (zero phase), attenuates 0.2 Hz and 150 Hz, and applies no notch (60 Hz passes).
  - `zscore` gives mean 0 and SD 1.
  - `mask_to_events` returns events touching index 0 and the last sample when the mask starts and ends in seizure (spec US1 scenario 2; `data-model.md` `Recording.events`).
  - `drop_trailing_truncated` removes only a final event that reaches the last sample and returns count 1, else 0 (`data-model.md` `Recording.n_truncated_dropped`).
- [X] T008 [P] [US1] Write `tests/test_windows.py`:
  - The row count equals `floor((n − 800)/200) + 1` (`data-model.md` Window table).
  - `start_s` steps by 0.5.
  - `label` is 1 only when more than 400 of 800 samples are seizure: exactly 400 gives 0, 401 gives 1 (`data-model.md` `Window table.label`).
  - All four `DESCRIPTORS` columns are finite float32.
  - A recording of 799 samples yields 0 rows and is flagged excluded without raising (`data-model.md` `Recording.excluded`).
- [X] T009 [P] [US1] Write `tests/test_prepare.py` against a temporary raw directory holding two tiny synthetic files, one train and one test, with the path constants monkeypatched to `tmp_path`:
  - `prepare_all` writes the signal, the mask and `manifest.json` with every field of `data-model.md` Cache manifest.
  - A second call rebuilds nothing, and the output files are byte-identical (US1 scenario 4; `data-model.md` `Cache manifest.cache_key`).
  - Changing a signal setting changes the cache key and triggers a rebuild.
  - The stored signal is float32 with mean ≈ 0 and SD ≈ 1 (`data-model.md` `Recording.signal`).
- [X] T010 [P] [US1] Write `tests/test_dataset_totals.py`. It reads the real `data/interim/prepared/manifest.json` and is skipped with a clear reason if that file is missing. It asserts:
  - The training split has 40 recordings, 8 animals (`train_M1`–`M6`, `M8`, `M9`), 22,570 events and 962.2 h ± 0.1 (SC-001).
  - The test split has 10 recordings and 10 `test_*` animals.
  - No recording is excluded.

### Implementation for User Story 1

- [X] T011 [P] [US1] Implement `src/mouse_seizure/io.py` per [contracts/library.md](contracts/library.md) `io`:
  - Filename regexes `^Day(\d+)_M(\d+)$` and `^(\d{8})_M(\d+)_MAT$`.
  - `parse_name` builds split-prefixed IDs (`data-model.md` `Recording.recording_id`, `Recording.split`, `Recording.animal_id`).
  - `read_mat` uses `h5py` and ravels every array (`data-model.md` `Recording.fs_native`, `Recording.mid_field`). It raises with the file name on a read failure or a length mismatch.
  - `mID` is never used for identity.
- [X] T012 [P] [US1] Implement `src/mouse_seizure/preprocess.py` per [contracts/library.md](contracts/library.md) `preprocess` and research R9:
  - `resample_poly` from 1000 to 400 Hz (2/5); identity at 400 Hz.
  - Index-mapped mask with `round`, clip, and binary output (`data-model.md` `Recording.mask`).
  - 4th-order Butterworth band-pass, 1–100 Hz, in SOS form with `sosfiltfilt`.
  - Per-recording z-score, computed in float64.
  - Zero-padded `mask_to_events` (`data-model.md` `Recording.events`).
  - `drop_trailing_truncated` (`data-model.md` `Recording.n_truncated_dropped`).
- [X] T013 [US1] Implement `src/mouse_seizure/prepare.py` (depends on T011, T012) per research R7:
  - `prepare_all` processes one recording at a time. It writes `<recording_id>.signal.npy` (float32) and `<recording_id>.mask.npy` (uint8) to `PREPARED_DIR`, plus `manifest.json` with every field of `data-model.md` Cache manifest.
  - The cache key is a SHA-256 of `CACHE_FORMAT_VERSION`, the signal settings, and each source file's name, size and mtime. A recording is skipped when its entry matches.
  - The trailing truncated event is dropped for the test split only.
  - `load_recordings(split)` memory-maps signals.
  - `dataset_totals(manifest, split)` sums recordings, animals, hours, events, dropped events and exclusions.
- [X] T014 [US1] Implement `src/mouse_seizure/windows.py` (depends on T013) per research R1, R4 and R10:
  - Windows come from `numpy.lib.stride_tricks.sliding_window_view(signal, 800)[::200]`, processed in chunks of about 20,000 windows.
  - The majority label uses a strict > 400 rule.
  - Descriptors: `log_var`, `log_line_length`, `kurtosis` (scipy) and `rel_power_4_10` (an rfft of the Hann-tapered window; 4–10 Hz power over 1–40 Hz power).
  - The table is written to `WINDOWS_DIR/<recording_id>.parquet` with the `data-model.md` Window table schema.
  - The cache is keyed on the prepared cache key plus the window and descriptor settings.
  - A short recording returns an empty table (`data-model.md` `Recording.excluded`).
- [X] T015 [US1] Implement `experiments/prepare_data.py` per [contracts/cli.md](contracts/cli.md):
  - Calls `prepare_all`, then `window_table` for every recording.
  - Prints one `built`/`cached` line per recording and a totals block per split, including truncated events dropped and recordings excluded.
  - Exits 1 with expected vs actual values if the training totals mismatch SC-001.
  - Exits 2 naming the file on a read or parse error.
- [X] T016 [US1] Run `caffeinate -i uv run python experiments/prepare_data.py` on the real data, then run it again. Confirm exit code 0, the SC-001 totals and an all-`cached` second run. Then confirm `uv run pytest tests/test_dataset_totals.py` passes rather than skipping. Note the wall time and cache size for the completion report.

**Checkpoint**: US1 is complete. Prepared caches exist for all 50 recordings.

---

## Phase 4: User Story 2: One LOAO run produces scored events (P1)

**Goal**: one command trains the baseline on 7 animals, predicts the 8th, forms events from
its trace, scores them per animal with rodent-scale `timescoring`, and prints the per-animal
and mean ± SD results. Uses the US1 caches; no MLflow yet.

**Independent Test**: `uv run python experiments/skeleton_loao.py` prints 8 fold lines and
a summary over n = 8, using training-split recordings only, in under 30 min (SC-002).

### Tests for User Story 2 (write first; they must fail)

- [X] T017 [P] [US2] Write `tests/test_events.py`:
  - For synthetic traces, `form_events` output has gaps > 0.5 s between consecutive events, durations ≥ 1.0 s and bounds within [0, duration] (US2 scenario 2; `data-model.md` `Event.onset_s`, `Event.offset_s`).
  - Two runs 0.4 s apart merge, and merged fragments are judged on combined length (merge before the duration filter).
  - An all-below-threshold trace returns an empty `(0, 2)` array.
  - Grid bins after the last window get probability 0.
  - The signature of `form_events` is exactly `(start_s, probability, duration_s)` (FR-012).
- [X] T018 [P] [US2] Write `tests/test_scoring.py`. Principle IV and US2 scenario 4:
  - `active_parameters()` equals the `SCORING` values.
  - No public function in `mouse_seizure.scoring` has a parameter whose name contains `param`, `tolerance`, `overlap`, `duration_between` or `max_event` (use `inspect.signature`).

  Behaviour:
  - A recording with reference events and no predictions gives event sensitivity 0 and false alarms per hour 0 without error (US2 scenario 3).
  - With no predictions, event precision is NaN, not 0 (`data-model.md` Per-animal metrics: undefined → NaN).
  - Per-animal pooling sums `tp`, `fp` and `refTrue` across recordings and does not concatenate them. Test with two recordings whose events would merge across the boundary if concatenated.
  - `summarise` uses ddof = 1 and reports `n` excluding NaN (`data-model.md` `Summary.sd`, `Summary.n`).
  - Burden error is predicted minus annotated events per hour.
- [X] T019 [P] [US2] Write `tests/test_baseline.py`:
  - `fit` then `predict_proba` on a small synthetic separable set returns values in [0, 1] (`data-model.md` `Probability trace.probability`).
  - Two fits on the same data give bit-identical probabilities (SC-004).
- [X] T020 [P] [US2] Write `tests/test_loao.py`:
  - `folds` over the 8 training IDs yields 8 folds. Each training animal is the evaluation animal exactly once, and training and evaluation sets are disjoint (US2 scenario 1; `data-model.md` `Fold.evaluation_animal`, `Fold.training_animals`).
  - `folds` raises on any `test_*` ID.
  - `run` raises `ValueError` before any training when given a list containing one test-split recording (SC-006). Use lightweight stand-in recordings so no data is needed.

### Implementation for User Story 2

- [X] T021 [P] [US2] Implement `src/mouse_seizure/baseline.py` per research R3: `fit(X, y)` returns `Pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0))` with settings read from `config`; `predict_proba(model, X)` returns the positive-class column.
- [X] T022 [P] [US2] Implement `src/mouse_seizure/events.py` per research R5:
  - Overlap-add the window probabilities onto the `TRACE_FS = 10` Hz grid with the difference-array method (each window covers 20 bins and starts every 5).
  - Take the covered mean; uncovered bins get 0.
  - Threshold at 0.5.
  - Merge runs whose gap is ≤ `MERGE_GAP_S`, then drop runs shorter than `MIN_DURATION_S`.
  - Return seconds (`data-model.md` Event).
  - Import nothing from `baseline`, `windows` or `loao` (FR-012).
- [X] T023 [P] [US2] Implement `src/mouse_seizure/scoring.py` per research R6 and [contracts/library.md](contracts/library.md) `scoring`:
  - Build `EventScoring.Parameters` only from `config.SCORING`.
  - `score_recording` passes reference and predicted event lists to `Annotation(events, fs=10, numSamples=round(duration_s*10))`. It runs `EventScoring` and keeps `tp`, `fp`, `refTrue`, both 10 Hz masks, hours and the annotated event count.
  - `animal_metrics` computes every column of `data-model.md` Per-animal metrics:
    - Event-level metrics from summed counts.
    - Sample-level metrics from `SampleScoring` on concatenated 10 Hz masks.
    - κ from `cohen_kappa_score` on the same masks.
    - AUPRC and prevalence from pooled window labels and probabilities.
    - Signed and absolute burden error.
    - `auprc_beats_prevalence`.
    - Undefined values are NaN.
  - `summarise` returns `metric`, `mean`, `sd` (ddof = 1) and `n`.
  - `active_parameters()` returns `SCORING` as a dict.
- [X] T024 [US2] Implement `src/mouse_seizure/loao.py` (depends on T021–T023) per [contracts/library.md](contracts/library.md) `loao`:
  - `folds` builds the folds.
  - `run` first validates that every recording's split is `train` (SC-006).
  - For each fold it trains on the training animals' window tables, then predicts each recording of the evaluation animal.
  - It builds the trace table (`data-model.md` Probability trace), forms events, scores, and assembles the per-animal row.
  - It returns `CVResult`: per-animal table, summary, traces and events per evaluation animal, folds, and recording IDs used.
  - No MLflow calls.
- [X] T025 [US2] Implement `experiments/skeleton_loao.py` per [contracts/cli.md](contracts/cli.md):
  - Prepare the cache if it is missing or stale.
  - Load training recordings only.
  - Call `loao.run`.
  - Print one line per fold (evaluation animal, event sensitivity, false alarms per hour, AUPRC vs prevalence), then the summary table and total wall time.
  - Exit 0 even when a fold's AUPRC ≤ prevalence, printing that as a finding (SC-005).
- [X] T026 [US2] Run `caffeinate -i uv run python experiments/skeleton_loao.py` on the cached data:
  - Confirm 8 folds, training-only recording IDs, wall time under 30 min (SC-002) and the SC-005 outcome per fold.
  - If scoring dominates the wall time, check research R6's risk note (timescoring's merge loop) before optimising anything.

**Checkpoint**: US1 and US2 are complete. The pipeline runs end to end and prints results.

---

## Phase 5: User Story 3: Every number is traceable (P2)

**Goal**: each LOAO run is logged to MLflow (SQLite) as one parent run and 8 child runs,
with settings, metrics, code version, dirty flag, traces and events.

**Independent Test**: after a run, `uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db`
shows the layout in [contracts/run-record.md](contracts/run-record.md).

### Tests for User Story 3 (write first; they must fail)

- [X] T027 [P] [US3] Write `tests/test_tracking.py`, with `MLFLOW_DIR` monkeypatched to `tmp_path`:
  - `open_experiment` creates `mlflow.db` and pins the artifact location under `tmp_path` even when the working directory is elsewhere (spec edge case: missing store is recreated).
  - `code_version` reports `git_dirty = "true"` and `"false"` correctly in a throwaway git repo created in `tmp_path`, and `"unknown"` when git is unavailable.
  - `log_cv` on a synthetic 8-animal `CVResult` produces exactly 1 parent and 8 nested children with the tags, params, metrics and artifacts listed in [contracts/run-record.md](contracts/run-record.md).
  - A NaN metric is absent from the child run and present as NaN in the parent's `per_animal_metrics.parquet`.
  - The parent's `*_mean`/`*_sd`/`*_n` recompute exactly from the child rows.

### Implementation for User Story 3

- [X] T028 [US3] Implement `src/mouse_seizure/tracking.py` per research R2 and R8 and [contracts/library.md](contracts/library.md) `tracking`:
  - `open_experiment` sets the tracking URI to `sqlite:///<MLFLOW_DIR>/mlflow.db` and creates experiment `e2e-skeleton` with `artifact_location=<MLFLOW_DIR>/artifacts` if absent.
  - `code_version` uses `git rev-parse HEAD` and `git status --porcelain` from `project_root()`.
  - `log_cv(result, settings)` writes the parent run (tags, all params, summary metrics, `per_animal_metrics.parquet`, `summary.parquet`, `metric_jobs.json` mapping each metric to its Principle V job, `recordings_used.json`) and one nested child per evaluation animal (tags, `training_animals`, defined metrics only, `trace.parquet`, `events.parquet`).
  - No figures.
- [X] T029 [US3] Extend `experiments/skeleton_loao.py` (depends on T025, T028) to:
  - Build the settings dict from `config`, covering every param in [contracts/run-record.md](contracts/run-record.md) plus the cache key and dataset totals.
  - Call `tracking.open_experiment` and then `tracking.log_cv` after `loao.run`.
  - Print the parent run ID.
- [X] T030 [US3] Run the LOAO command and validate the run record with quickstart steps 4–5:
  - The parent/child layout is correct.
  - A second run with no code change reproduces every metric exactly (SC-004).
  - A run with a trivial uncommitted edit shows `git_dirty = true` on the parent and all children (US3 scenario 3). Revert the edit afterwards.
  - 100% of the printed metrics are found in the record (SC-003).

**Checkpoint**: all three stories are complete.

---

## Phase 6: Polish and cross-cutting

- [X] T031 [P] Update `README.md`:
  - Add a "Scoring" section listing the five rodent-scale `timescoring` values next to the human-scale defaults they replace, citing `config.SCORING` (Principle IV).
  - Add a "Running" section with the two commands from [quickstart.md](quickstart.md).
  - Point to `docs/glossary.md`.
- [X] T032 [P] Review `docs/glossary.md` against every term the new modules, docstrings and printed output use, and add any that are missing (Principle IX)
- [X] T033 [P] Write `experiments/check_scoring_grid.py`. For one evaluation animal's saved trace and events from the latest run, it compares sample-level F1, precision, recall and κ on the 10 Hz scoring grid against a 40 Hz grid, and prints the differences. Record the result in research R6, since v1 verified only 20 Hz.
- [X] T034 Run `ruff check --fix && ruff format` and `uv run pytest` from the repository root. Fix every finding; all tests must pass, with only the data-dependent skips allowed when caches are absent.
- [X] T035 Run the full [quickstart.md](quickstart.md) once, top to bottom. Report SC-001 to SC-006 pass or fail with the parent run ID, then give the owner the git commands to commit (the owner commits).

---

## Dependencies and execution order

### Phases

- **Setup (T001–T003)**: no dependencies.
- **Foundational (T004–T005)**: after T001. Blocks all stories.
- **US1 (T006–T016)**: after Phase 2.
- **US2 (T017–T026)**: after Phase 2 for code and tests. T026 (the real run) needs the US1 caches from T016.
- **US3 (T027–T030)**: T027–T028 after Phase 2. T029 needs T025. T030 needs T026.
- **Polish (T031–T035)**: after the stories it touches. T033 needs a logged run (T030).

### Within each story

Tests are written first and fail, then:

- **US1**: io and preprocess, then prepare, then windows, then the script, then the real run.
- **US2**: baseline, events and scoring, then loao, then the script, then the real run.
- **US3**: tracking, then script wiring, then validation.

### Parallel opportunities

- **Setup**: T002 and T003.
- **US1**: tests T006–T010 together, then implementation T011 and T012 together.
- **US2**: tests T017–T020 together, then T021, T022 and T023 together. All three modules are independent of one another and of US1's code, so they can be written while T016's preparation run is in progress.
- **US3**: T027 can be written alongside US2.
- **Polish**: T031, T032 and T033.

## Parallel example: User Story 2

```bash
# Tests, together:
Task: "Write tests/test_events.py"
Task: "Write tests/test_scoring.py"
Task: "Write tests/test_baseline.py"
Task: "Write tests/test_loao.py"

# Then the three independent stage modules, together:
Task: "Implement src/mouse_seizure/baseline.py"
Task: "Implement src/mouse_seizure/events.py"
Task: "Implement src/mouse_seizure/scoring.py"
```

## Implementation strategy

1. **MVP = Setup + Foundational + US1.** The dataset is proven correct against SC-001 and
   cached. Stop and validate before going on: a wrong loader corrupts every later number.
2. **Add US2.** The skeleton runs end to end. Validate SC-002 and SC-005.
3. **Add US3.** Every number is traceable. Validate SC-003, SC-004 and the dirty flag.
4. **Polish.** README scoring section, glossary, grid check, lint and tests, then a full
   quickstart pass.

## Notes

- The logistic regression is scaffolding, not a compared model (plan Summary). Do not add
  it to any model comparison.
- No figures in this feature (FR-018). No test-split training, prediction or scoring
  (FR-013).
- Do not commit. Give the owner the git commands at checkpoints.
