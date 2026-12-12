# Glossary

The project's single vocabulary (constitution, Principle IX). Every document and every
docstring uses these terms with these meanings. The words *trial* and *epoch* are not used
for data segments.

## Data

- **Recording**: one continuous EEG session from one animal, stored as one `.mat` file.
  Identified by its file stem, for example `Day3_M5` or `20240209_M7_MAT`.
- **Animal**: the unit of independence. Identified by its file name with a split prefix
  (`train_M3`, `test_M3`), never by the `mID` field. An animal owns one or more recordings.
- **Split**: *train* (8 animals, 40 recordings, 1000 Hz) or *test* (10 animals,
  10 recordings, 400 Hz). These are the dataset's official partitions.
- **Signal**: the EEG after the fixed chain: resampled to 400 Hz, band-passed 1–100 Hz,
  z-scored per recording.
- **Mask**: a per-sample 0/1 array, where 1 means seizure (SWD). The annotation mask is
  the single annotator's labels.
- **Event**: one seizure as an (onset, offset) pair in seconds. An event is either
  *annotated* (from the annotation mask) or *predicted* (from event formation).
- **Truncated event**: the last event of a test recording that was cut off by the
  dataset's crop. It is dropped before scoring.

## Modelling

- **Window**: a 2 s slice of the signal. A new window starts every 0.5 s. Its *label* is 1
  when more than half its samples are seizure.
- **Descriptor**: one number computed from a window, used as a classifier input.
- **Trace**: one recording's window probabilities in time order. This is the classifier's
  output and the input to event formation.
- **Grid**: the 10 Hz time grid used for event formation and scoring. Window
  probabilities are averaged onto it, and masks are compared on it. It matches
  timescoring's internal event resolution.
- **Event formation**: the fixed rules that turn a trace into predicted events: threshold,
  merge gap and minimum duration.
- **Candidate feature**: one of the 29 per-window numbers the feature model may use, listed
  in `features.REGISTRY`. Each has a *family*: morphology, rhythmicity, spectral, wavelet
  or complexity.
- **Screening**: per-fold feature selection. In each training animal, a candidate is tested
  for a seizure versus non-seizure difference. It is selected if it passes in at least 4 of
  the 7 training animals. Screening is feature selection. It is not artifact handling.
- **Matched sample**: what screening tests in one recording. Each annotated event's middle
  window is paired with one non-seizure window 10–60 s from that event, so slow drifts in
  state cancel out.
- **Drift probe**: a synthetic random-walk column screened alongside the candidates as a
  control. A probe that reaches the vote threshold is a finding.
- **Feature importance**: CatBoost's PredictionValuesChange for one fold's model. It sums
  to 100 within a fold.
- **Selection stability**: the number of folds (0–8) in which each candidate was selected.
- **Out-of-fold trace set**: every training recording's trace, each from the fold that held
  out its animal. Reloaded from MLflow with `tracking.load_traces(parent_run_id)`.
- **Baseline**: the untuned logistic regression in feature 001. It is scaffolding that
  proves the pipeline connects. It is not one of the compared models (CatBoost and U-Net).

## Validation

- **LOAO**: leave-one-animal-out cross-validation over the 8 training animals.
- **Fold**: one LOAO split, made of one evaluation animal plus the 7 training animals.
- **Evaluation animal**: the animal held out in a fold. It is not the same thing as the
  *test split*.
- **Test split**: the official 10-animal test partition. It is used once, for the final
  evaluation, after every choice is frozen.
- **Prevalence**: the fraction of windows labelled seizure. It is the AUPRC that a
  classifier with no skill would score.

## Tuning

- **Search**: the stage-1 hunt for CatBoost settings (feature 003). It scores each set of
  settings against AUPRC on grouped folds, within a fixed budget, and is resumable across
  sessions. Stage 2 (post-processing against event F1) is a separate step.
- **Configuration**: one set of model settings tried by the search, numbered from 0.
  Optuna calls it a *trial*; in this project that word is used only in that API sense,
  never for a data segment.
- **Defaults configuration**: configuration 0, CatBoost's own defaults as feature 002 ran
  them. Every other configuration is compared with it.
- **Grouped fold**: a search fold that holds out a fixed pair of animals and trains on the
  other 6. The 8 training animals make 4 grouped folds. They are coarser than LOAO folds
  and are used only to rank configurations (Principle II).
- **Search score**: the mean of the 8 training animals' AUPRCs, each animal scored once
  in the grouped fold that held it out.
- **Pruning**: stopping a configuration after 2 of its 4 grouped folds when its running
  score is below the median of earlier configurations at the same point. A pruned
  configuration counts toward the budget but cannot be selected.
- **Selected maximum**: a LOAO result for settings that were chosen on the same 8 animals.
  It is optimistic by construction and is always labelled as such. Only the test split
  gives an unselected number.

## Metrics

- **Sample-level**: compares masks point by point on a common time grid.
- **Event-level**: compares events, matching them with the rodent-scale tolerances.
- **Event sensitivity**: the fraction of annotated events that were detected. Headline
  metric.
- **False alarms per hour**: predicted events that match no annotated event, per hour of
  recording. Headline metric.
- **Burden**: seizure events per hour for one animal. *Burden error* is predicted burden
  minus annotated burden.
- **AUPRC**: area under the precision–recall curve of window probabilities. The stage-1
  search score; otherwise a diagnostic, never a headline metric.
- **Cohen's κ**: sample-level agreement with the single annotator. There is no
  human–human ceiling to compare it with.

## Tracking

- **Run record**: what MLflow stores for one run: settings, metrics, code version, dirty
  flag and output files. A cross-validation is one *parent run* with one *child run* per
  evaluation animal.
- **Cache key**: a fingerprint of the settings and source files behind a cached file. When
  it changes, the file is rebuilt.
- **Dirty**: the working tree had uncommitted changes when the run started.
