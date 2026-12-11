# Contract: MLflow run record

What a completed `skeleton_loao.py` run leaves in the tracking store (US3, FR-017,
FR-018). Later features follow the same layout.

**Store**: tracking URI `sqlite:///<repo>/artifacts/mlflow/mlflow.db`; artifact root
`<repo>/artifacts/mlflow/artifacts`; experiment `e2e-skeleton`.

## Parent run (one per cross-validation)

Run name `loao-<UTC timestamp>`.

**Tags**

- `git_commit`, `git_dirty`
- `feature = 001-e2e-skeleton`
- `run_kind = cv_parent`

**Params** (all settings, so the run can be reproduced from the record alone)

- Signal chain: `target_fs`, `bandpass_low`, `bandpass_high`, `filter_order`,
  `notch = none`.
- Windows: `window_s`, `step_s`, `label_rule = majority`, `descriptors` (comma-joined).
- Classifier: `classifier = logistic_regression`, `class_weight`, `C`, `max_iter`,
  `scaler = standard`.
- Event formation: `threshold`, `merge_gap_s`, `min_duration_s`, `trace_fs`.
- Scoring: `scoring.toleranceStart`, `scoring.toleranceEnd`, `scoring.minOverlap`,
  `scoring.maxEventDuration`, `scoring.minDurationBetweenEvents`.
- Data: `cache_key`, `n_animals = 8`, `n_recordings`, `train_hours`.

**Metrics**

- For each per-animal metric `m`: `m_mean`, `m_sd`, `m_n`.
- `sc005_folds_beating_prevalence`: the count out of 8.

**Artifacts**

- `per_animal_metrics.parquet` and `summary.parquet`, the tables from
  [data-model.md](../data-model.md)
- `metric_jobs.json`: metric → Principle V job
- `recordings_used.json`: every recording ID that entered the run (SC-006 audit)

## Child run (one per evaluation animal, nested under the parent)

Run name `<evaluation_animal>`, e.g. `train_M3`.

**Tags**

- `git_commit`, `git_dirty`
- `run_kind = cv_fold`
- `evaluation_animal`

**Params**

- `training_animals` (comma-joined)

**Metrics**

- Every defined per-animal metric. A metric whose value is undefined is **not logged**,
  and is NaN in the parent's table.

**Artifacts**

- `trace.parquet`: probability trace for each of the animal's recordings (data-model
  schema)
- `events.parquet`: predicted events

## Guarantees

- One parent run and exactly 8 children per cross-validation.
- The parent's summary metrics recompute exactly from the children's
  `per_animal_metrics` rows.
- A run with uncommitted changes has `git_dirty = true` on the parent and on every child.
- No figures are logged (FR-018).
