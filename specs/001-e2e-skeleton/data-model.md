# Data model: End-to-end skeleton

Entities from [spec.md](spec.md) Key Entities, with fields, storage and validation rules.
Times are in seconds and rates in Hz. Terms follow Principle IX.

## Recording

One continuous EEG session.

| field | type | notes |
|---|---|---|
| `recording_id` | str | File stem, e.g. `Day3_M5`, `20240209_M7_MAT`. Unique across both splits. |
| `split` | `"train"` \| `"test"` | From the filename pattern. |
| `animal_id` | str | `train_M<n>` or `test_M<n>`, from the filename. The `mID` field is never used. |
| `source_file` | str | Name of the file in `data/raw/`. |
| `fs_native` | float | 1000 (train) or 400 (test), read from `rec.fs`. |
| `mid_field` | float | `rec.mID` as stored, kept for audit only. |
| `n_samples` | int | At 400 Hz, after resampling. |
| `duration_s` | float | `n_samples / 400`. |
| `signal` | float32[n_samples] | Band-passed, z-scored, 400 Hz. Cached `.npy`. |
| `mask` | uint8[n_samples] | 0/1 annotation at 400 Hz, index-mapped. Cached `.npy`. |
| `events` | float[k, 2] | Annotated (onset, offset), from the zero-padded mask. |
| `n_truncated_dropped` | int | Test only: 0 or 1, the trailing event cut by the crop. Always 0 for train. |
| `excluded` | bool | True if shorter than one window (800 samples). |

**Validation**

- The file name matches `^Day\d+_M\d+$` (train) or `^\d{8}_M\d+_MAT$` (test). Otherwise
  preparation fails, naming the file (FR-001).
- `rec.ecog` and `rec.SWDlabel` have equal length after ravel. Otherwise it fails, naming
  the file.
- The mask contains only {0, 1}.
- `signal` has mean ≈ 0 and SD ≈ 1 (tolerance 1e-3, float32).
- Training-split totals: 40 recordings, 8 animals, 22,057 events, duration 962.2 h ± 0.1 h
  (SC-001).

## Animal

| field | type | notes |
|---|---|---|
| `animal_id` | str | The unit of independence. |
| `split` | str | Prefix of `animal_id`. |
| `recording_ids` | list[str] | One or more recordings. |

Training split: exactly 8 animals (`train_M1`–`M6`, `M8`, `M9`).

## Window table (one Parquet per recording)

`data/interim/windows/<recording_id>.parquet`

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | |
| `animal_id` | str | |
| `start_s` | float64 | `i × 0.5`. |
| `label` | int8 | 1 if more than 400 of 800 samples are seizure. |
| `log_var` | float32 | |
| `log_line_length` | float32 | |
| `kurtosis` | float32 | |
| `rel_power_4_10` | float32 | |

Rows are in time order. The row count is `floor((n_samples − 800) / 200) + 1`, or 0 if
excluded.

## Probability trace

The per-recording window probabilities, in time order. Saved as a run artifact (FR-018).

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | |
| `start_s` | float64 | Window start. |
| `probability` | float32 | Classifier output in [0, 1]. |
| `label` | int8 | Window label, kept for AUPRC. |

Event formation reads only `start_s`, `probability`, the recording duration and the event
settings (FR-012).

## Event

| column | dtype | notes |
|---|---|---|
| `recording_id` | str | |
| `onset_s` | float64 | |
| `offset_s` | float64 | > `onset_s` |

Validation for predicted events: within a recording, consecutive events are separated by
more than 0.5 s; every event lasts ≥ 1.0 s; all lie within [0, `duration_s`].

## Fold

| field | type | notes |
|---|---|---|
| `evaluation_animal` | str | The one held-out training animal. |
| `training_animals` | list[str] | The other 7. |

Validation: 8 folds; the evaluation animals are the 8 training animals exactly once; a
fold's training and evaluation sets are disjoint; no `test_*` ID appears.

## Per-animal metrics (one row per evaluation animal)

| column | job (Principle V) |
|---|---|
| `event_sensitivity` | headline: did it find the seizures |
| `false_alarms_per_hour` | headline: what that costs |
| `event_f1` | stage-2 objective (ranking only) |
| `sample_f1`, `sample_precision`, `sample_recall` | comparison with the published benchmark |
| `burden_error_eph`, `abs_burden_error_eph` | lab deliverable |
| `cohen_kappa` | agreement with the single annotator |
| `auprc`, `event_precision` | diagnostics only |
| `prevalence` | SC-005 reference (positive-window fraction) |
| `auprc_beats_prevalence` | SC-005 finding (bool) |
| `n_ref_events_annotated`, `n_ref_events_scored`, `n_pred_events`, `hours`, `n_recordings` | context |

An undefined value is NaN, never 0.

## Summary (one row per metric)

`metric`, `mean`, `sd` (ddof = 1), `n` (animals with a defined value).

## Run record

See [contracts/run-record.md](contracts/run-record.md).

## Cache manifest

`data/interim/prepared/manifest.json`:

```text
{
  "format_version": int,
  "cache_key": sha256 hex,
  "settings": {target_fs, bandpass, filter_order, ...},
  "recordings": [ {recording_id, split, animal_id, source_file, source_size, source_mtime,
                   fs_native, mid_field, n_samples, duration_s, n_events,
                   n_truncated_dropped, excluded}, ... ]
}
```

State: absent → built → valid (the key matches the current settings and sources) → stale
(the key differs; the affected recordings are rebuilt).
