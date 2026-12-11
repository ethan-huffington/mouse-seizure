# Research: End-to-end skeleton

Phase 0 output for [plan.md](plan.md). Each entry gives the decision, the rationale and the
alternatives considered. There are no remaining NEEDS CLARIFICATION items.

## R1. Windowing without tsflex

- **Finding**: PyPI metadata for every tsflex release since 0.1.2.0 caps Python below 3.13.
  The latest, 0.4.1 (2024-09-06), declares `requires-python <3.13,>=3.8` and pins
  `dill<0.4.0`. The project requires Python ≥ 3.13, so uv cannot resolve it.
- **Decision**: cut windows with `numpy.lib.stride_tricks.sliding_window_view(x, 800)[::200]`
  (2 s at 400 Hz, 0.5 s step). This is a zero-copy view. Descriptors are computed on chunks
  of that view.
- **Rationale**: the skeleton needs fixed-stride windows on one channel. That is one numpy
  call, and it adds no dependency. tsflex's strengths (multi-series alignment,
  heterogeneous strides) are not needed here.
- **Alternatives**: Python 3.12 (breaks the constitution's environment rule); a vendored or
  forked tsflex (more code to own than the replacement); `tsfresh` rolling (it is a
  screening tool, slow for 6.9 M windows).
- **Constitution impact**: resolved. Amendment 1.0.1 removed `tsflex` from VII and names
  `sliding_window_view` for windowing (approved by the owner, 2026-12-11).

## R2. MLflow tracking backend

- **Finding**: with mlflow 3.18.1 on Python 3.13, `set_tracking_uri("file:…/mlruns")`
  raises `MlflowException`: the filesystem backend is in maintenance mode. It can be opted
  back in only with `MLFLOW_ALLOW_FILE_STORE=true`. The default URI is now
  `sqlite:///mlflow.db`. Tested in a scratch environment: a SQLite store logged 1 parent
  and 8 nested child runs with params, metrics (including NaN), tags and an artifact in
  about 3 s. The default artifact location resolves against the working directory, so it
  must be pinned.
- **Decision**: tracking URI `sqlite:///<repo>/artifacts/mlflow/mlflow.db`. Experiment
  `e2e-skeleton`, created with `artifact_location=<repo>/artifacts/mlflow/artifacts`. Paths
  are resolved from the project root, not the working directory. The store is created if
  missing (spec edge case).
- **Rationale**: it stays local and serverless, so it is within the constitution's "local
  file store" intent. It also avoids a deprecated backend that needs an opt-out variable.
  Already gitignored (`artifacts/**`, `*.db`).
- **Constitution impact**: amendment 1.0.1 states the SQLite backend in Scope → Tracking
  (approved by the owner, 2026-12-11).
- **Alternatives**: the file store with `MLFLOW_ALLOW_FILE_STORE=true` (deprecated, no
  further updates, and a hidden environment dependency); a tracking server (unnecessary for
  one machine).

## R3. Baseline classifier

- **Decision**: scikit-learn `Pipeline(StandardScaler(), LogisticRegression(
  class_weight="balanced", max_iter=1000, random_state=0))`. Otherwise library defaults
  (lbfgs, C = 1.0).
- **Rationale**: simple, fast (seconds on about 6 M × 4) and deterministic. That supports
  SC-002 and SC-004. Window prevalence is a few percent. Without class balancing, predicted
  probabilities would rarely cross the fixed 0.5 threshold, and event formation would be
  untestable. `balanced` is a standard setting, not tuning. `max_iter` is raised only to
  reach convergence.
- **Alternatives**: CatBoost with defaults (heavier and slower, and reserved for the
  feature pipeline); a threshold on a single descriptor (no fit, so it would not exercise
  the train/predict interface the U-Net and CatBoost will use later).

## R4. Window descriptors (FR-009: at most five)

- **Decision**: four descriptors per 2 s window of the z-scored signal:
  1. `log_var`: log of the variance
  2. `log_line_length`: log of the mean absolute first difference
  3. `kurtosis`: excess kurtosis (spikiness), from `scipy.stats.kurtosis`
  4. `rel_power_4_10`: power in 4–10 Hz divided by power in 1–40 Hz, from an rfft of the
     Hann-tapered window
- **Rationale**: each is a one-line vectorised computation and plausibly responds to SWD
  morphology (amplitude, sharpness, rhythm). Performance is not the goal.
- **Scope**: these four feed only the skeleton baseline. CatBoost's feature set (broad
  extraction, then tsfresh screening) is a later feature, and the U-Net reads the signal
  directly.
- **Alternatives**: a fifth descriptor such as skewness (no need to reach the cap); Welch
  PSD (a single rfft per 2 s window is sufficient and faster).

## R5. Trace and event-formation grid

- **Decision**: the **trace** stored and passed between stages is the per-window
  probability sequence, with window start times. Event formation overlap-adds window
  probabilities onto a **10 Hz grid**: each window covers 20 bins and starts every 5 bins.
  The covered mean is taken, as in v1. The trace is thresholded at 0.5. Runs closer than
  or equal to the 0.5 s merge gap are merged. Runs shorter than 1.0 s are dropped (merge
  first, then the duration filter). Bins not covered by any window, at a recording's tail,
  get probability 0.
- **Rationale**: a 10 Hz grid resolves the 0.5 s merge gap (5 bins) and 1.0 s minimum
  (10 bins), and matches timescoring's internal event grid (`EventScoring.fs = 10`).
  A per-sample 400 Hz trace (v1) would cost 276 MB per recording and buy no precision the
  scorer can see.
- **Alternatives**: thresholding window probabilities directly (2 Hz; the step equals the
  merge gap, so merging degenerates); a 400 Hz trace (memory, with no benefit to scoring).

## R6. Scoring grid and per-animal pooling (FR-014–FR-016)

- **Decision**:
  - Reference events come from the 400 Hz mask via zero-padded run-length detection. They
    and predicted events go to timescoring as event lists at `fs = 10`, so no 400 Hz masks
    are built for scoring.
  - **Event-level**: run `EventScoring(ref, hyp, params_from_SCORING)` per recording. Then
    sum `tp`, `fp` and `refTrue` per animal and compute: sensitivity = Σtp/ΣrefTrue;
    precision = Σtp/(Σtp+Σfp), missing if no predictions; F1 = 2Σtp/(2Σtp+Σfp+(ΣrefTrue−Σtp));
    false alarms per hour = Σfp/Σhours. Counts are summed instead of concatenating
    recordings, because concatenation could merge events across a recording boundary.
  - **Sample-level**: concatenate the animal's 10 Hz reference and prediction masks (sample
    metrics are additive). Run `SampleScoring` for precision, recall and F1, and sklearn
    `cohen_kappa_score` for κ.
  - **AUPRC**: `average_precision_score` on the animal's pooled window labels and window
    probabilities. **Prevalence** = the positive-window fraction (SC-005 reference).
  - **Burden error** (events/h) = predicted events/h − annotated events/h over the animal's
    pooled hours. Signed and absolute values are both logged. Training split only.
  - **Summary**: mean and sample SD (ddof = 1) across animals, plus `n` = the number of
    animals with a defined value. An undefined metric is NaN in the per-animal table and is
    not logged as a child-run metric (spec edge case: missing, not 0).
- **Rationale**: matches the scorer's own 10 Hz resolution. v1 verified that coarser
  scoring grids leave metrics unchanged to five decimals. It satisfies "pooled per animal"
  without inventing cross-boundary events.
- **Verified (2026-12-11, T033)**: `experiments/check_scoring_grid.py` on run `581efa05`.
  For train_M1 and train_M9, sample F1, precision, recall and κ on the 10 Hz grid differ
  from a 40 Hz grid by at most 5 × 10⁻⁵. The 10 Hz grid is adequate.
- **Note**: timescoring merges reference events less than 0.5 s apart and splits those over
  60 s, so the scored reference count can differ slightly from the 22,570 annotated events.
  Both `n_ref_events_annotated` and `n_ref_events_scored` are logged.
- **Risk**: timescoring's `_mergeNeighbouringEvents` deletes from a Python list, which is
  quadratic when many merges occur. Predicted events arrive already merged at ≥ 0.5 s, so
  timescoring's own merge rarely fires on them. Watch the scoring time against SC-002.

## R7. Cache format and invalidation (FR-007, US1 scenario 4)

- **Decision**:
  - Prepared recordings go to `data/interim/prepared/<recording>.signal.npy` (float32,
    400 Hz, z-scored) and `<recording>.mask.npy` (uint8), plus one
    `data/interim/prepared/manifest.json`. The manifest holds a cache key, and per
    recording: split, animal ID, source file name, duration, annotated event count,
    truncated events dropped, and `mID` as read.
  - The cache key is a SHA-256 of the format version, the signal-chain settings, and each
    source file's name, size and mtime.
  - Window tables go to `data/interim/windows/<recording>.parquet`, keyed by the prepared
    cache key plus the window and descriptor settings.
  - A matching key means reuse. A different key means rebuild that recording.
- **Rationale**: `.npy` loads fast and exactly. The manifest lets the totals check
  (SC-001) run without loading signals. Deterministic steps make a rebuild bit-identical,
  and float32 halves disk use with no effect on z-scored data.
- **Alternatives**: Parquet for the signal (slower for one long array); HDF5 (unneeded
  complexity); reusing v1's `data/interim/` caches (excluded by the spec's Assumptions).

## R8. Code version and dirty flag (FR-017, US3 scenario 3)

- **Decision**: `git rev-parse HEAD` and `git status --porcelain` via `subprocess`, run
  from the project root. Logged as tags `git_commit` and `git_dirty` (true/false) on the
  parent and on each child run. If git is unavailable, the tags are set to `unknown`
  rather than failing.
- **Rationale**: MLflow's automatic `mlflow.source.git.commit` tag does not record
  uncommitted changes.

## R9. Signal chain (Principle VI, carried from v1)

- **Decision**: `resample_poly(x, 2, 5)` for 1000 → 400 Hz; identity at 400 Hz. Labels are
  index-mapped with `idx = round(i · fs_in/fs_out)`, clipped to range, and stay binary. The
  band-pass is a 4th-order Butterworth, 1–100 Hz, in SOS form, with `sosfiltfilt`. The
  z-score uses the recording's own mean and SD. Computation is in float64 and storage in
  float32.
- **Rationale**: fixed by the constitution. The v1 implementation is the reference, but no
  code is copied without a task that calls for it.

## R10. Window labels and short recordings (FR-008, edge case)

- **Decision**: a window is seizure if more than half its samples are seizure (strictly
  > 400 of 800). A recording shorter than 800 samples yields no windows. It is listed in
  the manifest and the run log as excluded, without an error.

## R11. Test-split isolation (FR-013, SC-006)

- **Decision**: three checks:
  1. `loao.run` raises if any input recording's split is not `train`.
  2. The parent run logs the list of recording IDs it used.
  3. A pytest test feeds a mixed list and expects the error, and also checks that the fold
     generator only yields `train_*` animals.
- **Rationale**: an automated check, as SC-006 requires, placed at the one entry point
  through which recordings reach training, prediction and scoring.

## R12. Entry points

- **Decision**: two scripts.
  1. `experiments/prepare_data.py` prepares both splits, prints the totals against the
     expected values, and exits non-zero on a mismatch.
  2. `experiments/skeleton_loao.py` runs the 8 folds and logs to MLflow. If the cache is
     missing, it prepares it first.
- **Rationale**: matches the global layout rule (experiments in `experiments/`, logic in
  `src/`). Two scripts keep the slow one-off step separate from the repeatable run.
