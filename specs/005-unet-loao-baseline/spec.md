# Feature Specification: U-Net LOAO baseline

**Feature Branch**: `005-unet-loao-baseline` (spec directory; no branch created)

**Created**: 2026-12-19

**Status**: Draft

**Input**: User description: "U-Net LOAO baseline: train a dense 1-D residual U-Net on the cached 400 Hz signal under the same 8-fold leave-one-animal-out CV over the training animals, with fixed default hyperparameters (v1's recipe as the starting point: encoder widths 16/32/64/128, kernel 9, Dice + cross-entropy loss, AdamW with a one-cycle schedule, a fixed step budget per fold with no early stopping, 20 s segments with half the segments drawn to contain a seizure). The model emits one probability per sample; average it onto the existing 10 Hz event grid so the trace enters feature 004's event formation unchanged, and save out-of-fold traces for every training animal in a layout the stage-2 search can read. Score with the unchanged rodent-scale scoring under the provisional setting and log to MLflow like feature 002. Compare against CatBoost at the provisional setting with paired tests. Why: establish the U-Net's untuned LOAO performance and produce the out-of-fold traces that the later U-Net stage-1 search and stage-2 post-processing search will build on, so phase 6 can compare two chosen pipelines. No hyperparameter search, no stage-2 tuning, no test-split evaluation." (Proposed by Claude after feature 004; the owner authorised proceeding without questions unless critical.)

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`.

The constitution's scope compares two models, the feature pipeline (CatBoost) and a dense
1-D U-Net, through identical event formation and scoring. Features 002–004 took CatBoost
through its untuned run, its stage-1 search and its stage-2 search. This feature is the
U-Net's counterpart of feature 002: its untuned development number, and the out-of-fold
traces its own searches will build on. Phase 6, the single test-split evaluation, compares
the two chosen pipelines and so waits for the U-Net.

### User Story 1 - One LOAO run of the untuned U-Net produces scored events and saved traces (Priority: P1)

The researcher runs a single command. In each of the 8 folds, the U-Net is trained on the
7 training animals' signal with fixed default settings. It then predicts a probability
for every sample of every recording of the evaluation animal. The per-sample
probabilities are averaged onto the 10 Hz event grid, and the unchanged event formation
and scoring turn the trace into events and per-animal metrics.

**Why this priority**: This is the feature's purpose: the U-Net's untuned development
number, and the traces the U-Net's stage-1 and stage-2 searches need.

**Independent Test**: Run the full cross-validation. Confirm 8 folds, a trace for every
training recording, per-animal metrics for all 8 animals and a summary over n = 8.

**Acceptance Scenarios**:

1. **Given** the prepared training recordings, **When** a fold trains, **Then** it reads
   signal and labels from that fold's 7 training animals only.
2. **Given** a completed run, **When** the traces are inspected, **Then** every training
   recording has exactly one out-of-fold trace, produced by the fold in which its animal
   was the evaluation animal, with one probability per 0.1 s grid bin covering the whole
   recording.
3. **Given** the traces, **When** events are formed and scored under the provisional
   setting, **Then** the grid, the event formation and the rodent-scale scoring are
   exactly those CatBoost used; only the source of the trace differs.
4. **Given** the run is repeated with the same code, data and seed on the same machine,
   **When** the metrics are compared, **Then** they are identical.

---

### User Story 2 - The U-Net is compared with CatBoost on the same footing (Priority: P1)

The researcher sees the U-Net's provisional results beside CatBoost's: the untuned feature
model (feature 002) and the stage-1 chosen model, configuration 26 (feature 003), both at
the provisional setting. Every difference carries a paired test across the 8 animals.

**Why this priority**: It answers whether the U-Net is worth searching, and tells phase 6
what to expect. It is provisional: threshold 0.5 is arbitrary for each model, and the
comparison that decides anything is phase 6's, between two tuned pipelines.

**Independent Test**: Read the comparison table. Confirm each comparison names the two
runs, the metric, both means, the paired difference and its p-value.

**Acceptance Scenarios**:

1. **Given** the U-Net run and the two CatBoost runs, **When** the comparison is made,
   **Then** it pairs the same 8 animals and reports event sensitivity, false alarms per
   hour, event F1, sample-level F1, the seizure-count error (signed and absolute) and
   Cohen's κ, each with the job it serves (Principle V).
2. **Given** a difference with p ≥ 0.05, **When** it is reported, **Then** it is labelled
   inside the noise.
3. **Given** AUPRC, **When** it is reported for the U-Net, **Then** it is labelled a
   diagnostic computed on 0.1 s bins, not comparable to CatBoost's AUPRC on 2 s windows.

---

### User Story 3 - The run-to-run spread of the U-Net is measured (Priority: P2)

The researcher reruns the same LOAO with a second seed and sees how much each animal's
numbers move. Gradient-boosted trees with a fixed seed reproduce exactly; a neural network
trained from a different random start does not.

**Why this priority**: Later comparisons (the U-Net's search, phase 6) need to know how
large a difference the seed alone produces. Without this, a seed-sized difference could
be read as a real one.

**Independent Test**: Run the LOAO with seed 1 after seed 0. Confirm a per-animal paired
comparison of the two runs on the headlines, event F1 and sample-level F1.

**Acceptance Scenarios**:

1. **Given** two runs that differ only in seed, **When** they are compared, **Then** the
   per-animal differences, their mean and spread, and a paired p-value are reported.
2. **Given** the seed spread, **When** the U-Net is compared with CatBoost, **Then** the
   seed spread is shown beside the model difference.

---

### User Story 4 - Everything is traceable and the traces are reusable (Priority: P2)

After a run, the researcher can find each animal's metrics, each fold's training record
(loss curve, settings, seed), the model settings and the code version in the tracking
store. A later feature can load the complete set of out-of-fold traces from the run's
identifier alone, and knows the traces are on 0.1 s bins.

**Why this priority**: Principle VIII requires it, and the U-Net's stage-2 search
(Principle III) depends on retrieving the traces without retraining.

**Independent Test**: Open the tracking store after a run. Find the parent run, its 8 child
runs and their training records, and load all 40 traces using only the parent run's
identifier.

**Acceptance Scenarios**:

1. **Given** a completed run, **When** the researcher opens the tracking store, **Then** it
   follows feature 002's layout: one parent run and one child run per evaluation animal,
   with settings, metrics, code version and dirty flag.
2. **Given** only the parent run's identifier, **When** a later feature loads the traces,
   **Then** it receives all 40 training recordings' traces, each tagged with recording and
   animal, together with the width of each trace bin.
3. **Given** the trained models, **When** the run ends, **Then** no model weights are
   committed to the repository (constitution, Repository).

---

### Edge Cases

- **A recording is shorter than one training segment.** It is still predicted in full;
  segments for training are drawn only from recordings long enough to hold one.
- **A recording's length is not a whole number of grid bins.** The last partial bin
  takes the mean of the samples it has, so the trace covers the whole recording, as the
  grid does for CatBoost.
- **Predicting a whole recording in pieces.** Pieces overlap, and each sample takes its
  probability from the piece in which it lies farthest from an edge, so no seam appears
  at piece boundaries.
- **An animal has recordings excluded by feature 001's rules.** They are excluded here in
  the same way, and listed.
- **An evaluation animal's metric is undefined.** It is recorded as missing, not 0.
- **Training diverges** (the loss becomes non-finite). The run stops with a message naming
  the fold and step; nothing is logged for that fold as a result.
- **The model predicts no events for a recording.** It scores as in feature 001
  (sensitivity 0, no false alarms), without error.

## Requirements *(mandatory)*

### Functional Requirements

**Model and training**

- **FR-001**: The system MUST train a dense 1-D residual U-Net that reads the prepared
  400 Hz signal and emits one seizure probability per sample. No windowing and no
  hand-computed features are used.
- **FR-002**: The default settings MUST follow v1's recipe, which this spec calls for as
  the starting point (CLAUDE.md: v1 code is reference only, so the model is written
  anew): four encoder levels of widths 16, 32, 64 and 128 with kernel 9, a residual
  block at each level, a loss of half Dice and half cross-entropy, the AdamW optimiser
  with a one-cycle learning-rate schedule peaking at 2 × 10⁻³ and weight decay 10⁻⁴,
  batches of 16 segments of 20 s, half of them drawn to contain an annotated seizure, and
  2,500 training steps per fold. Every value MUST be recorded.
- **FR-003**: Training MUST use a fixed step budget with no early stopping. Rationale:
  early stopping needs a validation set; inside a fold it would have to come from the
  training animals, and the budget for that is the U-Net's search, a later feature.
  Stopping on the evaluation animal would leak it (Principle II).
- **FR-004**: Training MUST read signal and labels from the fold's 7 training animals
  only, and MUST NOT read any test-split recording.
- **FR-005**: Training MUST be seeded. With the same seed, code, data and machine, a
  repeat run MUST reproduce every probability.

**Traces**

- **FR-006**: For each recording of the evaluation animal, the system MUST predict every
  sample, then average the probabilities over each 0.1 s bin of the event grid. Each
  bin's label MUST be 1 where more than half its samples are annotated seizure, as for
  CatBoost's windows.
- **FR-007**: The trace MUST enter event formation unchanged: the same grid, smoothing,
  hysteresis, merge-gap and minimum-duration rules and the same provisional setting as
  CatBoost. The only change allowed is that event formation learns the width of a trace
  bin from the trace's source (0.1 s for the U-Net, 2 s windows for CatBoost), so a 0.1 s
  bin is not spread over 2 s. CatBoost's results MUST be unchanged by this.
- **FR-008**: The system MUST produce exactly one out-of-fold trace per training
  recording, from the fold in which its animal is the evaluation animal.

**Scoring and comparison**

- **FR-009**: Events MUST be scored with the unchanged rodent-scale scoring, per-animal
  pooling and mean ± SD across the 8 animals, under the provisional setting.
- **FR-010**: The system MUST compare the U-Net with feature 002's untuned CatBoost run
  and with configuration 26's final run (feature 003), all at the provisional setting,
  by a paired signed-rank test across the 8 animals, on event sensitivity, false alarms
  per hour, event F1, sample-level F1, precision and recall, the seizure-count error
  (signed and absolute) and Cohen's κ. Differences with p ≥ 0.05 MUST be labelled inside
  the noise (Principle VIII).
- **FR-011**: The system MUST rerun the LOAO with a second seed and report the
  per-animal differences between the two seeds, with a paired test, on the same metrics.
  The first seed's run is the U-Net's result; the second measures run-to-run spread.
- **FR-012**: AUPRC MUST be reported as a diagnostic on 0.1 s bins and MUST NOT be
  compared with CatBoost's AUPRC on 2 s windows.

**Tracking**

- **FR-013**: The system MUST log each run in feature 002's parent/child layout. Settings
  MUST include every training value of FR-002, the seed and the trace bin width. Each
  child MUST hold its fold's training loss record.
- **FR-014**: All 40 out-of-fold traces MUST be retrievable from the parent run's
  identifier alone, and the trace bin width MUST be recorded on the run, so the stage-2
  search can use the traces without retraining.
- **FR-015**: Model weights MUST NOT be stored in the repository.

**Scope**

- **FR-016**: No hyperparameter search, no stage-2 tuning, no data augmentation beyond
  the seizure-weighted segment draw, no artifact QC and no test-split prediction are part
  of this feature.

### Key Entities

- **U-Net**: the dense per-sample segmentation model, with its settings.
- **Training segment**: a 20 s stretch of one training recording, drawn at random, half
  of them containing an annotated seizure.
- **Training record**: one fold's loss by step, its seed, its settings and its duration.
- **Grid trace**: one recording's per-sample probabilities averaged onto 0.1 s bins, with
  each bin's label. This is the U-Net's trace.
- **Out-of-fold trace set**: the 40 grid traces, one per training recording, each produced
  by the fold that held out its animal. The input to the U-Net's stage-2 search.
- **Seed comparison**: per-animal differences between two runs that differ only in seed.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A full 8-fold run completes in under 90 minutes on the development laptop;
  both seeds together in under 3 hours.
- **SC-002**: An automated check confirms that no fold trained on any sample of its
  evaluation animal, and that no test-split recording was read.
- **SC-003**: A rerun of one fold with the same seed reproduces its trace exactly.
- **SC-004**: In every fold, the U-Net's AUPRC on 0.1 s bins exceeds the evaluation
  animal's seizure prevalence. If not, that is reported as a finding, not hidden.
- **SC-005**: All 40 out-of-fold traces load from the parent run's identifier alone,
  cover every recording's whole duration, and carry their bin width.
- **SC-006**: CatBoost's feature-002 run, re-scored through the changed event formation,
  gives identical events and metrics (FR-007).
- **SC-007**: Every comparison with CatBoost and between seeds reports its paired-test
  p-value; none is stated as a difference without one.
- **SC-008**: 100% of reported numbers can be found in the run records, with settings and
  code version.

## Assumptions

- Feature 001's prepared recordings (400 Hz, band-passed, z-scored per session), labels,
  exclusions, scoring and tracking are reused unchanged. This feature adds no new
  preprocessing.
- v1's recipe is a reasonable untuned default: v1's U-Net reached sample-level F1 0.82 on
  LOAO with it. Tuning it is the U-Net's stage-1 search, a later feature.
- A benchmark at planning time measured about 130 ms per training step for this model on
  the development laptop's GPU, so 2,500 steps take about 5–6 minutes per fold, and that
  two runs with the same seed gave identical outputs. Predicting an hour of signal takes
  under a second.
- 2,500 steps of 16 × 20 s segments draw about 220 hours of signal per fold, about a
  quarter of the 7 training animals' 840 hours. The budget is v1's; whether more helps is
  for the search.
- Event metrics at threshold 0.5 are provisional for both models, because each model's
  stage 2 sets its threshold. The U-Net's sigmoid output with a Dice term has a different
  scale from CatBoost's probabilities, so a provisional difference says little about the
  tuned comparison.
- The comparison reuses CatBoost's logged per-animal metrics; nothing about CatBoost is
  retrained.
- Two seeds measure the spread coarsely. More seeds are a cost decision for the search.
