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
- **Excerpt**: a 60 s span of one recording shown in a figure. It is chosen by a rule
  fixed in code and printed in the caption, and is illustrative, not evidence.

## Modelling

- **Window**: a 2 s slice of the signal. A new window starts every 0.5 s. Its *label* is 1
  when more than half its samples are seizure.
- **Descriptor**: one number computed from a window, used as a classifier input.
- **Trace**: one recording's model output in time order, one row per window (feature
  models) or per trace bin (U-Net), each with its probability and label. The input to
  event formation. The parent run's `trace_window_s` gives the width of a row (2 s when
  absent).
- **Grid**: the 10 Hz time grid used for event formation and scoring. Trace probabilities
  are averaged onto it, and masks are compared on it. It matches timescoring's internal
  event resolution.
- **Trace bin**: one 0.1 s grid bin (40 samples) of a U-Net trace. Its probability is the
  mean of its samples' probabilities; its label is 1 when more than half its samples are
  seizure. A recording's partial last bin averages the samples it has.
- **Event formation**: the rules that turn a trace into predicted events: smoothing,
  hysteresis thresholds, merge gap and minimum duration, as set by a post-processing
  setting. Before stage 2 every model used the provisional setting.
- **Post-processing setting**: one choice of onset threshold, continuation threshold,
  smoothing, merge gap and minimum duration. The *provisional setting* is feature 001's:
  one 0.5 threshold, no smoothing, 0.5 s merge gap, 1 s minimum duration.
- **Hysteresis**: event formation with two thresholds. A run of grid bins at or above the
  *continuation threshold* becomes an event only if it reaches the *onset threshold*
  somewhere. Equal thresholds mean a single threshold.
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
- **U-Net**: the dense model (feature 005): a 1-D residual encoder–decoder that reads the
  signal directly and outputs one seizure probability per sample. No windows, no features.
- **Receptive field**: the stretch of signal that can influence one output sample of the
  U-Net, about 2.5 s wide for the default model. Prediction pieces overlap by more than
  half of it, so piece boundaries do not change the output.
- **Training segment**: a 20 s stretch of one training recording, drawn at random for one
  U-Net training batch.
- **Seizure draw**: drawing a training segment so that it contains an annotated event,
  with probability 0.5 per segment. The U-Net's only rebalancing of the rare positive
  class; recordings themselves are unchanged.
- **Training step**: one optimiser update on one batch of training segments (16 in v1's
  recipe). The U-Net trains for a fixed number of steps per fold (2,500 in v1's recipe),
  with no early stopping.
- **Batch signal**: the seconds of signal in one U-Net training batch, fixed at 320 s in
  the U-Net search: 32 segments of 10 s, 16 of 20 s or 8 of 40 s. Segment length then
  changes context, not compute.
- **Seed spread**: the per-animal differences between two otherwise identical U-Net runs
  that differ only in seed. It measures training noise, against which model differences
  are read.
- **Baseline**: the untuned logistic regression in feature 001. It is scaffolding that
  proves the pipeline connects. It is not one of the compared models (CatBoost and U-Net).

## Validation

- **LOAO**: leave-one-animal-out cross-validation over the 8 training animals.
- **Fold**: one LOAO split, made of one evaluation animal plus the 7 training animals.
- **Evaluation animal**: the animal held out in a fold. It is not the same thing as the
  *test split*.
- **Test split**: the official 10-animal test partition. It is used once, for the final
  evaluation, after every choice is frozen.
- **Test animal**: one of the 10 animals of the test split (`test_M1` … `test_M10`). Each
  has one recording.
- **Refit**: training a frozen model recipe once more, on all 8 training animals, before
  it predicts the test split (feature 008).
- **Pre-registration**: the committed, hashed file that lists every frozen choice of the
  test-split evaluation before it ran
  (`specs/008-test-split-evaluation/preregistration.json`). The run refused to start if
  the live definitions differed from it.
- **Rehearsal**: the test-split code path (refit, predict, score) run on one training fold
  instead of the test split. It had to reproduce the logged LOAO trace and metrics
  exactly before the test split was opened.
- **Prevalence**: the fraction of windows labelled seizure. It is the AUPRC that a
  classifier with no skill would score.

## Tuning

- **Search**: the stage-1 hunt for model settings: CatBoost's (feature 003) and the
  U-Net's (feature 006). It scores each set of settings against AUPRC on grouped folds, within a fixed budget, and is resumable across
  sessions. Stage 2 (post-processing against event F1) is a separate step.
- **Configuration**: one set of model settings tried by the search, numbered from 0.
  Optuna calls it a *trial*; in this project that word is used only in that API sense,
  never for a data segment.
- **Defaults configuration**: configuration 0, the untuned settings: CatBoost's own
  defaults as feature 002 ran them, or the U-Net's v1 recipe as feature 005 ran it. Every
  other configuration is compared with it.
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
- **Candidate**: a model whose out-of-fold traces enter stage 2. Feature 004 has five:
  configurations 26, 25, 27 and 21, and the untuned model from feature 002.
- **Nested selection**: stage 2's way of choosing a post-processing setting inside LOAO.
  For each fold, the setting is chosen on the 7 training animals' scores and applied to
  the evaluation animal, so no animal's number was tuned on that animal.
- **Frozen setting**: the post-processing setting chosen over all 8 training animals. It
  is the one carried to the test split; its development score is a selected maximum.
- **Provisional setting**: feature 001's fixed event formation (one 0.5 threshold, no
  smoothing, 0.5 s merge gap, 1 s minimum duration), used before stage 2. Comparing it with
  the frozen setting measures what post-processing contributes.
- **Pipeline**: one model recipe plus one post-processing setting: everything from signal
  to predicted events. A *frozen pipeline* is one whose every choice was made on the 8
  training animals.
- **Chosen pipeline**: the candidate and its frozen setting that go forward from stage 2,
  picked by the rule fixed before the results (004 FR-013).
- **Bridging**: joining two detections across a gap. A setting bridges the larger of its
  merge gap and half its smoothing width (a median filter of width w fills dips shorter
  than w/2).
- **Bridge cap**: the longest gap a chosen setting may bridge, 2 s (004 FR-004b). Every
  setting is scored, but only those within the cap may be chosen, because the scorer
  credits one detection spanning several annotated events with all of them.
- **Bound** (of a chosen parameter): held at the largest value the bridge cap allows.
  Reported separately from a grid edge, which is the end of the searched range.

## Metrics

- **Sample-level**: compares masks point by point on a common time grid.
- **Event-level**: compares events, matching them with the rodent-scale tolerances.
- **Event sensitivity**: the fraction of annotated events that were detected. Headline
  metric.
- **False alarms per hour**: predicted events that match no annotated event, per hour of
  recording. Headline metric.
- **Burden**: seizure events per hour for one animal. *Burden error* (the seizure-count
  error) is predicted burden minus annotated burden. Averaged over animals, the signed
  error measures bias, and errors of opposite sign cancel; the absolute error measures
  each animal's accuracy.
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
