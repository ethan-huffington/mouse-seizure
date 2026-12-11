# Contract: library interfaces

The public functions each module in `src/mouse_seizure/` exposes to the others and to the
experiment scripts. Signatures are indicative; names and argument roles are binding.
Arrays are numpy and tables are polars.

## config

- Constants: `TARGET_FS = 400`, `BANDPASS = (1.0, 100.0)`, `FILTER_ORDER = 4`,
  `WINDOW_S = 2.0`, `STEP_S = 0.5`, `THRESHOLD = 0.5`, `MERGE_GAP_S = 0.5`,
  `MIN_DURATION_S = 1.0`, `TRACE_FS = 10`, `DESCRIPTORS` (tuple of the 4 names).
- `SCORING`: a frozen dataclass instance with `toleranceStart = 0.5`, `toleranceEnd = 0.5`,
  `minOverlap = 0.0`, `maxEventDuration = 60.0`, `minDurationBetweenEvents = 0.5`. It is
  the only source of scoring parameters.
- `project_root() -> Path`, plus the path constants `RAW_DIR`, `PREPARED_DIR`,
  `WINDOWS_DIR` and `MLFLOW_DIR`, resolved from `pyproject.toml`, not the working
  directory.

## io

- `parse_name(stem: str) -> tuple[str, str]`: `(split, animal_id)`. Raises `ValueError`
  for an unrecognised name.
- `read_mat(path: Path) -> RawRecording`: `fs`, raveled `ecog` and `labels`, `mid_field`.
  Raises an error naming the file on failure.

## preprocess

- `resample_signal(x, fs_in: float) -> ndarray`
- `resample_mask(mask, fs_in: float) -> ndarray`: index mapping only; output is binary.
- `bandpass(x) -> ndarray`
- `zscore(x) -> ndarray`
- `mask_to_events(mask, fs: float) -> ndarray[k, 2]`: zero-pads both ends, so edge events
  are kept.
- `drop_trailing_truncated(events, mask) -> tuple[ndarray, int]`: drops the last event if
  the mask ends in seizure, and returns the count dropped. Applied to the test split only.

## prepare

- `prepare_all(raw_dir: Path = RAW_DIR) -> Manifest`: builds or reuses the cache for both
  splits.
- `load_recordings(split: str) -> list[Recording]`: from the cache. Signal arrays are
  memory-mapped.
- `dataset_totals(manifest, split: str) -> dict`

## windows

- `window_table(recording: Recording) -> pl.DataFrame`: builds or reuses the cached table;
  schema in [data-model.md](../data-model.md).

## baseline

- `fit(X: ndarray, y: ndarray) -> Model`
- `predict_proba(model, X: ndarray) -> ndarray`: seizure probability per window.

## events (separate stage: FR-012)

- `form_events(start_s: ndarray, probability: ndarray, duration_s: float) -> ndarray[k, 2]`:
  reads the threshold, merge gap and minimum duration from `config`. It takes no model,
  table or recording object.

## scoring

- `score_recording(ref_events, pred_events, duration_s: float) -> RecordingCounts`:
  event `tp` / `fp` / `refTrue`, the 10 Hz masks and hours. **No scoring-parameter
  argument exists.** Parameters come from `config.SCORING`.
- `animal_metrics(counts: list[RecordingCounts], labels, probabilities) -> dict[str, float]`:
  every metric in the data-model per-animal table. Undefined values are NaN.
- `summarise(per_animal: pl.DataFrame) -> pl.DataFrame`: mean, SD (ddof = 1) and n per
  metric.
- `active_parameters() -> dict`: for the test that asserts the rodent-scale values.

## loao

- `folds(animal_ids: list[str]) -> list[Fold]`: raises if any ID is not `train_*`.
- `run(recordings: list[Recording]) -> CVResult`: raises `ValueError` if any recording's
  split is not `train` (SC-006), before doing any work. It trains, predicts, forms events
  and scores per fold. It returns the per-animal table, summary, traces, events, fold
  definitions and recording IDs used. It does not touch MLflow, so it can be tested
  without a store.

## tracking

- `open_experiment(name: str = "e2e-skeleton") -> str`: sets the SQLite tracking URI and
  the pinned artifact location, creating the store if missing.
- `code_version() -> dict`: `{"git_commit": sha | "unknown", "git_dirty": "true" | "false" | "unknown"}`.
- `log_cv(result: CVResult, settings: dict) -> str`: writes the parent and 8 child runs as
  in [run-record.md](run-record.md), and returns the parent run ID.
