# Contract: experiment commands

Both commands run from the repository root through uv. Neither takes arguments in this
feature. All settings live in `src/mouse_seizure/config.py`, so a run is defined by the
code version alone.

## `uv run python experiments/prepare_data.py`

Prepares all 50 recordings in `data/raw/` and validates them (US1).

- **Reads**: `data/raw/*.mat`.
- **Writes**: `data/interim/prepared/` (signals, masks, manifest) and
  `data/interim/windows/` (window tables).
- **Reuse**: recordings whose cache key matches are skipped. A second run does no work and
  leaves the files byte-identical.
- **Stdout**: one line per recording (built or cached), then a totals block per split:
  recordings, animals, hours, annotated events, truncated events dropped (test) and
  excluded recordings.
- **Exit codes**:
  - `0`: all files read, and the training totals equal the expected values (40, 8,
    22,057, 962.2 h ± 0.1).
  - `1`: a training total mismatches. Expected and actual values are printed.
  - `2`: a file cannot be read or parsed. The message names the file (FR-001).

## `uv run python experiments/skeleton_loao.py`

Runs one 8-fold LOAO cross-validation over the training animals and logs it to MLflow
(US2, US3).

- **Precondition**: if the prepared cache is missing or stale, it is built first (same
  behaviour as above).
- **Reads**: training-split caches only. Test-split recordings are never loaded.
- **Writes**: one parent run with 8 child runs in `artifacts/mlflow/` (see
  [run-record.md](run-record.md)).
- **Stdout**: one line per fold (evaluation animal, event sensitivity, false alarms per
  hour, AUPRC vs prevalence), then the mean ± SD summary table and the parent run ID.
- **Exit codes**: `0` on completion, including when the baseline fails SC-005 (that is
  logged as a finding). Non-zero only on an error.
- **Long runs**: `caffeinate -i uv run python experiments/skeleton_loao.py`.
