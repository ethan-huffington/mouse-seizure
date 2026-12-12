# Data model: CatBoost feature pipeline

This feature adds to feature 001's entities ([../001-e2e-skeleton/data-model.md](../001-e2e-skeleton/data-model.md)),
which are reused unchanged: Recording, Window table, Event, Fold, Per-animal metrics and
Summary.

## Candidate feature (registry entry)

| field | type | notes |
|---|---|---|
| `name` | str | Unique. Snake case. |
| `family` | `"morphology"` \| `"rhythmicity"` \| `"spectral"` \| `"wavelet"` \| `"complexity"` | |
| `definition` | str | One line (FR-003). |

**Validation**
- Exactly 29 entries, and at most 30 (FR-002).
- Names are unique.
- Every family listed has at least one entry.
- No artifact family.

## Feature table (one Parquet per training recording)

Stored at `data/interim/feature_tables/<recording_id>.parquet`.

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | Copied from the window table. |
| `animal_id` | str | Copied from the window table. |
| `start_s` | float64 | Copied from the window table. |
| `label` | int8 | Copied from the window table. |
| *each registry name* | float32 | Finite (FR-004). |

**Validation**
- The row count and the `start_s` and `label` columns equal the recording's window table
  exactly (SC-001).
- There are no null, NaN or infinite values.
- No test-split recording has a feature table (FR-006).

## Matched screening sample (per training animal, per fold; not persisted)

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | |
| `start_s` | float64 | |
| `label` | int8 | 1 = the middle window of a positive run; 0 = its matched non-seizure window, 10–60 s away. |
| *features* | float32 | The 29 candidates. |
| `probe_drift_{0,1,2}` | float64 | Random-walk controls, seeded per recording. |

**Validation**
- Positives and negatives are paired, so their counts are equal.
- Every negative has label 0 and starts 10–60 s before its run's first window or after
  its last window.

## Screening table (per fold; child artifact `screening.parquet`)

Long format, with one row per (training animal, feature or probe).

| column | dtype | notes |
|---|---|---|
| `evaluation_animal` | str | The fold. |
| `training_animal` | str | The animal tested. |
| `feature` | str | A candidate or probe name. |
| `is_probe` | bool | |
| `constant` | bool | The feature took one value in that animal's sample; it is not tested. |
| `p_value` | float64 | tsfresh Mann–Whitney p-value. NaN if the feature was constant. |
| `relevant` | bool | tsfresh's FDR decision for that animal. |
| `n_pairs` | int | Matched pairs in that animal's sample. |

## Fold selection (derived from the screening table)

| field | type | notes |
|---|---|---|
| `feature` | str | Candidates only. |
| `votes` | int | The number of the 7 training animals in which it was relevant. |
| `selected` | bool | `votes ≥ SCREENING.min_votes` (4). |

**Validation**
- At least one feature is selected. Otherwise the run raises, naming the fold.
- Probes are never selected.
- `probe_failures` = the number of probes with `votes ≥ 4`. It is logged.

## Selection stability (parent artifact `selection_stability.parquet`)

| column | dtype | notes |
|---|---|---|
| `feature` | str | |
| `family` | str | |
| `folds_selected` | int | 0–8. |

## Feature importances (child artifact `importances.parquet`)

| column | dtype | notes |
|---|---|---|
| `feature` | str | A selected feature. |
| `importance` | float64 | CatBoost PredictionValuesChange. Sums to 100 within a fold. |

## Out-of-fold trace set

All child `trace.parquet` files, read through `tracking.load_traces(parent_run_id)`.

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | |
| `animal_id` | str | New in 002. Added to feature 001's trace schema. |
| `start_s` | float64 | |
| `probability` | float32 | |
| `label` | int8 | |

**Validation**
- 40 distinct recordings and 8 distinct animals.
- Each recording comes from exactly one child run, the one whose evaluation animal owns
  it.

## Fold fit (in-memory contract between `loao` and a model)

| field | type | notes |
|---|---|---|
| `predict` | callable(table) → float array | Seizure probability per window. |
| `artifacts` | dict[str, pl.DataFrame] | Logged to the child run as `<name>.parquet`. |
| `params` | dict[str, str] | Logged as child params, for example the selected-feature count. |
