# Feature Specification: End-to-end skeleton

**Feature Branch**: `001-e2e-skeleton` (spec directory; no branch created)

**Created**: 2026-12-11

**Status**: Draft

**Input**: User description: "Thin end-to-end skeleton for the v2 SWD detector: load the Zenodo mouse EEG recordings (train 1000 Hz, 8 animals; test 400 Hz, 10 animals) with the carried-forward dataset quirks, apply the fixed preprocessing chain (400 Hz polyphase resample, label index-mapping, 1–100 Hz zero-phase band-pass, per-session z-score), window the signal with tsflex, train a deliberately minimal baseline classifier, turn its probability trace into events (threshold, merge gap, minimum duration), and score them with rodent-scale timescoring under leave-one-animal-out CV over the 8 training animals, logging the run to MLflow. Why: prove every stage connects and every number is traceable before any feature engineering, U-Net or Optuna search is added."

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Each story is one stage of the
pipeline being proven to work, from first to last.

### User Story 1 - Recordings are loaded and prepared correctly (Priority: P1)

The researcher prepares all 40 training recordings and all 10 test recordings once. Each
comes out as a cleaned signal at a common rate, with an annotation mask aligned to it
sample for sample, and tagged with an animal identifier that cannot be confused across
splits. Results are cached, so later runs skip this step.

**Why this priority**: Every later stage depends on it, and the dataset has known traps
(colliding animal IDs, inconsistent array orientation, events cut off at recording
boundaries). Getting this wrong silently corrupts every number downstream.

**Independent Test**: Prepare all recordings, then compare event counts and recording
durations against the known dataset totals.

**Acceptance Scenarios**:

1. **Given** the raw training files, **When** they are prepared, **Then** there are 40
   recordings from 8 animals, about 962.2 h in total, with 22,057 annotated events.
2. **Given** a recording whose annotation is "seizure" at its first or last sample,
   **When** events are extracted from the mask, **Then** that event is counted with the
   recording edge as its boundary.
3. **Given** training animal M3 and test animal M3, **When** both are prepared, **Then**
   they have distinct identifiers (`train_M3`, `test_M3`).
4. **Given** prepared recordings already cached, **When** preparation is run again,
   **Then** it finishes without redoing the work and produces identical output.

---

### User Story 2 - One leave-one-animal-out run produces scored events (Priority: P1)

The researcher runs a single command. For each of the 8 training animals in turn, a
deliberately simple classifier is trained on the other 7 animals. It produces a
seizure-probability trace for every recording of the held-out animal. Fixed rules turn the
trace into events, which are then scored against the annotations.

**Why this priority**: This is the skeleton itself. It is the only thing that proves the
stages connect.

**Independent Test**: Run the full cross-validation and confirm that every held-out
recording yields an event list and a set of scores.

**Acceptance Scenarios**:

1. **Given** the prepared training recordings, **When** the run executes, **Then** it
   produces exactly 8 folds. Each fold holds out one animal, and no animal is in both the
   training and held-out sides of any fold.
2. **Given** a held-out recording's probability trace, **When** events are formed,
   **Then** no two events are closer than the merge gap, and none is shorter than the
   minimum duration.
3. **Given** a recording with no predicted events, **When** it is scored, **Then**
   sensitivity is 0 and false alarms are 0, without errors.
4. **Given** the scorer is called, **When** its parameters are inspected, **Then** they
   are the rodent-scale values, and no caller can supply other values.

---

### User Story 3 - Every number is traceable (Priority: P2)

After a run, the researcher can see every metric for every animal, along with the exact
settings and code version that produced it, without re-running anything.

**Why this priority**: Constitution Principle VIII says every reported number traces to a
logged run. The skeleton sets the pattern every later feature follows.

**Independent Test**: Open the tracking store after a run and find each animal's metrics,
the summary across animals, the run settings and the code version.

**Acceptance Scenarios**:

1. **Given** a completed run, **When** the researcher opens the tracking store, **Then**
   there is one parent run for the cross-validation, with one child run per held-out
   animal.
2. **Given** the parent run, **When** it is inspected, **Then** it shows the mean and
   standard deviation across the 8 animals for each metric, the run settings, and the code
   version.
3. **Given** a run started with uncommitted code changes, **When** it is logged, **Then**
   the record says so.

---

### Edge Cases

- **A test recording ends mid-event.** The trailing truncated event is dropped before
  scoring. Test files are not scored in this feature, but the loader must apply the rule
  and report how many events it dropped.
- **Annotation arrays are stored in either orientation.** They are flattened to one
  dimension before use.
- **An animal's metric is undefined** (e.g. precision with no predicted events). It is
  recorded as missing, not as 0, and the summary reports how many animals contributed.
- **A recording is shorter than one window.** It is reported and excluded rather than
  causing a failure. No such recording is expected.
- **The tracking store is missing or deleted.** A new one is created; results are never
  silently not logged.

## Requirements *(mandatory)*

### Functional Requirements

**Data preparation**

- **FR-001**: The system MUST read every training and test recording from the raw
  dataset directory, and MUST fail with a clear message naming any file it cannot read.
- **FR-002**: The system MUST identify each animal from its filename, never from the
  `mID` field, and MUST prefix every animal identifier with its split.
- **FR-003**: The system MUST resample every signal to 400 Hz, and MUST map annotation
  masks to the new rate by index, never by filtering.
- **FR-004**: The system MUST band-pass every signal to 1–100 Hz with zero phase shift,
  apply no notch filter, and standardise each recording to zero mean and unit variance.
- **FR-005**: The system MUST convert masks to events after padding them with
  non-seizure at both ends, so that events touching a recording edge are kept.
- **FR-006**: For test recordings, the system MUST drop the trailing truncated event,
  and MUST NOT compute burden.
- **FR-007**: The system MUST cache prepared recordings, and reuse the cache on later
  runs.

**Windowing and classification**

- **FR-008**: The system MUST cut each recording into 2 s windows every 0.5 s. A window
  is labelled seizure if the majority of its samples are seizure.
- **FR-009**: The system MUST compute a small fixed set of simple per-window signal
  descriptors (at most five), chosen for simplicity rather than performance.
- **FR-010**: The system MUST train a simple, fast, untuned classifier that outputs a
  seizure probability per window.

**Event formation**

- **FR-011**: The system MUST form a per-recording probability trace from the window
  outputs, and turn it into events using a single fixed threshold of 0.5, a 0.5 s merge
  gap and a 1.0 s minimum duration.
- **FR-012**: Event formation MUST be a separate stage that takes only a probability
  trace and settings, so a later feature can replace the classifier without touching it.

**Validation and scoring**

- **FR-013**: The system MUST run leave-one-animal-out cross-validation over the 8
  training animals, and MUST NOT train on, predict for or score any test recording.
- **FR-014**: The system MUST score events with the SzCORE reference scorer, using
  rodent-scale parameters: 0.5 s start and end tolerance, 0 minimum overlap, 60 s maximum
  event duration, 0.5 s minimum gap between events. They MUST be defined in one place and
  MUST NOT be overridable by callers.
- **FR-015**: For each held-out animal, the system MUST report every metric in the
  constitution's metric table: event sensitivity, false alarms per hour, event F1,
  sample-level F1 / precision / recall, burden error in events per hour, Cohen's κ, AUPRC
  and event precision. Recordings are pooled per animal.
- **FR-016**: The system MUST summarise each metric as mean ± standard deviation across
  the 8 animals, never across recordings.

**Tracking**

- **FR-017**: The system MUST log one parent run per cross-validation, with one child
  run per held-out animal. Each records its settings, metrics, code version and whether
  the working tree had uncommitted changes.
- **FR-018**: The system MUST save each held-out animal's predicted events and
  probability traces as run outputs. The skeleton MUST NOT produce figures; reporting is a
  later feature.

### Key Entities

- **Recording**: one continuous EEG session. Has a split, animal ID, source file,
  duration, cleaned 400 Hz signal, annotation mask and annotated event list.
- **Animal**: the unit of independence. Has a split-prefixed ID and owns one or more
  recordings.
- **Window**: a 2 s slice of a recording, at a 0.5 s step. Has descriptors, a majority
  label and, once predicted, a probability.
- **Probability trace**: the per-recording sequence of window probabilities, in time
  order.
- **Event**: an onset/offset pair in seconds, either annotated or predicted.
- **Fold**: one held-out animal plus the 7 training animals.
- **Run record**: the logged settings, metrics, code version and outputs of a fold or of
  the whole cross-validation.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The prepared training data matches the known dataset totals exactly: 40
  recordings, 8 animals, 22,057 events, and 962.2 h ± 0.1 h.
- **SC-002**: A full 8-fold run completes from cached data in under 30 minutes on the
  development laptop.
- **SC-003**: 100% of the reported per-animal and summary metrics can be found in the run
  records, with their settings and code version.
- **SC-004**: Re-running with the same settings and code reproduces every metric exactly.
- **SC-005**: The baseline beats a trivial reference: its pooled AUPRC exceeds the
  seizure prevalence in every fold. If it does not, that is reported as a finding, not
  hidden.
- **SC-006**: No test-split recording appears in any training, prediction or scoring
  step. This is verified by an automated check.

## Assumptions

- The raw dataset is already downloaded to `data/raw/` from v1. Downloading is out of
  scope.
- The baseline's score is not a goal. It exists to prove the pipeline. Feature
  engineering, the U-Net, hyperparameter search, two-stage threshold search, hysteresis,
  smoothing and artifact flagging are all later features.
- Window length (2 s), step (0.5 s), merge gap (0.5 s) and minimum duration (1.0 s) are
  carried over from v1, where they were measured against the annotations.
- The rodent-scale scoring parameters are carried over unchanged from v1.
- Test recordings are prepared and validated here so the loader is proven on both
  sampling rates, but they are not otherwise used until the final evaluation.
- v1's 7.7 GB of caches in `data/interim/` are not reused. They are replaced by this
  feature's cache.
- Development happens on one Apple-silicon laptop. No distributed computing.
