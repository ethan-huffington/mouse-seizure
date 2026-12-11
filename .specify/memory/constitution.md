<!--
Sync Impact Report
- Version change: 1.0.0 → 1.0.1 (PATCH)
- Principle VII: removed `tsflex` from the library list. No release supports Python 3.13,
  so fixed-stride windowing uses numpy's `sliding_window_view`.
- Scope → Tracking: "local file store" clarified as a local SQLite backend. MLflow 3.x
  refuses the directory store by default.
- Sections added/removed: none
- Templates: plan/spec/tasks templates read this file at runtime; no template edits required
- Deferred TODOs: none
-->

# mouse-seizure Constitution

v2 of a spike-wave discharge (SWD) detector for single-channel mouse EEG. Same data, same
objective, same two-model comparison as v1 (tag `v1-complete`); rebuilt for conceptual
clarity, with a real hyperparameter search and experiment tracking.

## Core Principles

### I. The animal is the unit of independence

- Data MUST be split by animal, never by window or recording. Windows from one recording
  are highly correlated; any other split inflates results.
- Animals MUST be identified by filename, never by the `mID` field (it collides).
- Training-split animal `M3` and test-split animal `M3` are different animals; identifiers
  MUST carry their split prefix (`train_M3`, `test_M3`).
- Summary statistics and error bars MUST be computed per animal (n = 8 for development),
  not per recording. Five recordings from one mouse are not five independent samples.

### II. One development loop, one final evaluation

- All selection — hyperparameters, features, thresholds, post-processing parameters — MUST
  happen inside leave-one-animal-out (LOAO) cross-validation over the 8 training animals.
- Searches MAY use coarser animal-grouped folds (e.g. 4 folds of 2 animals) to fit the
  compute budget; the reported development number MUST come from full 8-fold LOAO.
- The official test split (10 animals) is the final evaluation. It MUST be run once, after
  every choice is frozen, and MUST NOT inform any choice.
- The LOAO score of a selected configuration is a selected maximum. It MUST be labelled as
  such and MUST NOT be presented as the generalisation estimate; the test split is.
- Because v1 already evaluated this split, the README MUST state that v2 re-evaluates a
  previously seen split.

### III. The model and the post-processing are searched separately

- Stage 1 tunes the classifier against a threshold-free score (AUPRC) and saves out-of-fold
  probabilities.
- Stage 2 tunes post-processing (hysteresis thresholds, smoothing, merge gap, minimum
  duration) on those saved probabilities, at event level, without refitting.
- Rationale: v1's central finding was that event-level performance is decided by
  post-processing far more than by the classifier. Two separate searches make that claim
  directly testable rather than asserted.

### IV. Rodent-scale scoring, enforced in code

- Event scoring MUST use `timescoring` (the SzCORE reference implementation).
- Every `timescoring` parameter MUST be overridden with rodent-scale values in a single
  config object, documented in the README.
- No function MAY accept scoring parameters as an argument, so the human-scale defaults
  (30 s / 60 s tolerance collars, 90 s merge gap) cannot be reached by accident. Those
  defaults fail silently and inflate every number.
- A test MUST assert that the active scoring parameters are the rodent-scale ones.

### V. Every metric has exactly one job

| job | metric |
|---|---|
| Headline: did it find the seizures? | event sensitivity |
| Headline: what does that cost? | false alarms per hour |
| Stage 2 search objective (ranking only) | event F1 |
| Comparison with the published benchmark | sample-level F1, precision, recall |
| The lab deliverable | seizure-burden error (events/hour) |
| Agreement with the single annotator | Cohen's κ |
| Diagnostics, never headlines | AUPRC, event precision |

- The results story MUST be told with event sensitivity and false alarms per hour.
- A metric MUST NOT appear in a deliverable without the job it serves being stated.
- Cohen's κ MUST be labelled as agreement with one annotator; there is no human–human
  ceiling to compare it against.

### VI. The data facts are fixed

The following were found empirically in v1 and are carried forward unchanged. Specs MUST
NOT re-litigate them; they MAY only improve how they are presented.

- Files are MATLAB v7.3 (HDF5): read with `h5py`. Arrays MUST be raveled (orientation
  varies per file).
- Label arrays MUST be zero-padded before run-length detection (recordings start and end
  mid-event).
- On the test split, the trailing truncated event MUST be dropped before event scoring.
  Eight of ten test files are cropped at 100 seizures, so burden MUST NOT be reported on
  the test split.
- Signal chain: polyphase resample to 400 Hz; labels resampled by index mapping and never
  filtered; 1–100 Hz 4th-order zero-phase Butterworth band-pass; z-score per session; no
  notch filter.
- Artifact handling MUST flag windows, never remove them from scoring.

### VII. Libraries over hand-rolled code; a small codebase

- Use well-known libraries where they exist: `tsfresh` (feature screening), `catboost`,
  `torch`, `optuna`, `mlflow`, `timescoring`, `scipy`, `polars`, `scikit-learn`.
  Fixed-stride windowing uses numpy's `sliding_window_view` (`tsflex` does not support
  Python 3.13).
- Event formation from a probability trace is ours to write; no library does it well.
- No abstraction layer for swappable backends until two working backends exist.

### VIII. Claims are measured, logged and no stronger than the data

- Every number in a deliverable MUST trace to a logged MLflow run.
- A cause MUST NOT be asserted when the data cannot separate it from confounds. (v1
  asserted an aliasing cause for the train/test shift; it was tested and not supported.)
- Comparisons MUST report the paired test used and its p-value; differences inside the
  noise MUST be reported as such.

### IX. Clarity first: one vocabulary, visual deliverables

- A single glossary MUST define every term before it is used, and every document MUST use
  those terms consistently. In particular: *window*, *trace*, *mask*, *event*, *burden*;
  *sample-level* vs *event-level*; *evaluation animal* (in a fold) vs *test split*.
- The words "trial" and "epoch" MUST NOT be used for data segments.
- Final deliverables MUST be standalone HTML pages in the style of v1's `pipeline.html`,
  split into separate pages sharing one stylesheet, light theme by default.
- Diagrams that show computed values MUST be generated by the project's own code.

## Scope and Technical Constraints

- **In scope:** offline detection; feature pipeline (CatBoost) vs dense 1-D U-Net through
  identical event formation and scoring; hyperparameter search for both; artifact QC.
- **Out of scope:** causal / real-time detection; multichannel analysis; genotype, drug or
  circadian analysis (the data carries none).
- **Environment:** Python 3.13, managed by `uv` (never `pip`, never a bare `python`);
  `src/` layout; `ruff` for lint and format; Apple M4 with PyTorch MPS.
- **Compute budget:** U-Net search ≤ 24 h total, run in resumable chunks of ≤ 8 h via an
  Optuna study persisted to SQLite.
- **Tracking:** MLflow with a local SQLite backend (`artifacts/mlflow/mlflow.db`, artifacts
  beside it); one run per Optuna trial.
- **Repository:** public. Never commit recordings, caches, checkpoints, MLflow stores or
  credentials. `data/` and `artifacts/` contents are gitignored.

## Development Workflow and Quality Gates

- Work proceeds through Spec Kit: constitution → specify → clarify → plan → tasks →
  implement, one feature spec at a time.
- The first feature MUST be a thin end-to-end skeleton — a deliberately minimal model
  carried through event formation and scoring — before any search or tuning.
- Before a feature is complete: `uv run pytest` passes, `ruff check` and `ruff format`
  are clean, and its numbers are logged in MLflow.
- Notebooks import from `src/` and never define reusable logic.
- Commits are made by the project owner.

## Governance

- This constitution supersedes `CLAUDE.md`, specs and plans where they conflict. Every
  plan MUST include a constitution check against Principles I–IX.
- Amendments are made by editing this file, with a version bump: MAJOR for removing or
  redefining a principle, MINOR for adding one or materially expanding guidance, PATCH for
  clarifications.
- `CLAUDE.md` holds runtime agent guidance only (commands, layout, pointers here).

**Version**: 1.0.1 | **Ratified**: 2026-12-11 | **Last Amended**: 2026-12-11
