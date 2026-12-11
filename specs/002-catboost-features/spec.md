# Feature Specification: CatBoost feature pipeline

**Feature Branch**: `002-catboost-features` (spec directory; no branch created)

**Created**: 2026-12-11

**Status**: Draft

**Input**: User description: "CatBoost feature pipeline: compute a broad set of per-window features from the cached 400 Hz signal (same 2 s windows at 0.5 s step as feature 001), screen them with tsfresh's relevance testing inside each leave-one-animal-out fold using training animals only, train CatBoost with default hyperparameters on the selected features, and save out-of-fold window probability traces for every training animal. Events are formed and scored with feature 001's unchanged event formation, rodent-scale scoring and MLflow logging. Why: establish the feature model's untuned LOAO performance and produce the out-of-fold traces that the later stage-1 hyperparameter search and stage-2 post-processing search will build on. No Optuna search, no U-Net and no test-split evaluation in this feature."

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`.

### User Story 1 - Every window has a broad, cached feature set (Priority: P1)

The researcher computes a broad set of candidate features for every window of every
training recording once. Later runs reuse them.

**Why this priority**: Screening and the model both depend on it. Computing features is the
slowest step, and it must not be repeated on every run.

**Independent Test**: Compute the features for all 40 training recordings, then confirm
that every window has a value for every feature, that no value is missing or infinite, and
that a second run reuses the cache.

**Acceptance Scenarios**:

1. **Given** the prepared training recordings from feature 001, **When** features are
   computed, **Then** every window has exactly one row with one finite value per candidate
   feature, aligned one to one with feature 001's windows (same start times and labels).
2. **Given** features already cached, **When** they are requested again with unchanged
   definitions, **Then** nothing is recomputed and the values are identical.
3. **Given** a change to any feature's definition, **When** features are requested,
   **Then** they are recomputed.
4. **Given** a flat or saturated stretch of signal, **When** its windows' features are
   computed, **Then** every value is finite and the window is kept, not removed
   (Principle VI: artifacts are flagged, never removed).

---

### User Story 2 - Features are screened inside each fold, using training animals only (Priority: P1)

For each of the 8 LOAO folds, the candidate features are screened for relevance to the
window label using only that fold's 7 training animals. The selected set is recorded.

**Why this priority**: Screening on all 8 animals would leak the evaluation animal into
feature choice and break Principle II. Recording the selection per fold also shows
whether the chosen features are stable or depend on which animal is held out.

**Independent Test**: Run screening for all 8 folds. Confirm that each fold's selection
used no window of its evaluation animal, and that the selected set and per-feature test
results are recorded for each fold.

**Acceptance Scenarios**:

1. **Given** a fold, **When** screening runs, **Then** it reads windows from that fold's
   training animals only. Changing the evaluation animal's data leaves the fold's
   selection unchanged.
2. **Given** screening has run for all folds, **When** the researcher inspects the record,
   **Then** each fold lists its selected features. Across folds, each feature shows how
   many of the 8 folds selected it.
3. **Given** screening that selects no features in a fold, **When** the fold continues,
   **Then** the run stops with a clear message naming the fold, rather than training on
   nothing.
4. **Given** the windows are heavily overlapping and correlated in time, **When**
   screening decides relevance, **Then** it does so by the rule in FR-007. Whether a
   feature passes reflects evidence across animals, not the inflated sample size of
   correlated windows.

---

### User Story 3 - One LOAO run of the untuned feature model produces scored events and saved traces (Priority: P1)

The researcher runs a single command. In each fold, the feature model is trained on the
selected features of the 7 training animals with default settings. It predicts a trace
for every recording of the evaluation animal. Feature 001's event formation and scoring
turn the traces into events and per-animal metrics.

**Why this priority**: This is the feature's purpose: the feature model's untuned
development number, and the out-of-fold traces that the stage-1 and stage-2 searches
need.

**Independent Test**: Run the full cross-validation. Confirm 8 folds, a trace for every
training recording, per-animal metrics for all 8 animals, and a summary over n = 8.

**Acceptance Scenarios**:

1. **Given** the cached features and the per-fold selections, **When** the run executes,
   **Then** each fold trains on exactly that fold's selected features, from its training
   animals only.
2. **Given** a completed run, **When** the traces are inspected, **Then** every training
   recording has exactly one out-of-fold trace, produced by the fold in which its animal
   was the evaluation animal, with one probability per window in time order.
3. **Given** the traces, **When** events are formed and scored, **Then** the event
   formation settings and rodent-scale scoring parameters are exactly those of feature
   001, unchanged.
4. **Given** the run is repeated with the same code and data, **When** the metrics are
   compared, **Then** they are identical.

---

### User Story 4 - Everything is traceable and the traces are reusable (Priority: P2)

After a run, the researcher can find each animal's metrics, each fold's selected
features, the model's settings and the code version in the tracking store. A later
feature can load the complete set of out-of-fold traces by referring to this run alone.

**Why this priority**: Principle VIII requires it. The stage-2 search (Principle III)
depends on retrieving these traces without refitting.

**Independent Test**: Open the tracking store after a run. Find the parent run, its 8
child runs, the per-fold feature selections and feature importances, and load all 40
traces using only the parent run's identifier.

**Acceptance Scenarios**:

1. **Given** a completed run, **When** the researcher opens the tracking store, **Then**
   it follows feature 001's layout: one parent run and one child run per evaluation
   animal, with settings, metrics, code version and dirty flag.
2. **Given** a child run, **When** it is inspected, **Then** it holds that fold's selected
   features with their test results, the model's feature importances, the trace and the
   predicted events.
3. **Given** only the parent run's identifier, **When** a later feature asks for the
   out-of-fold traces, **Then** it receives all 40 training recordings' traces, each
   tagged with its recording and animal.

---

### Edge Cases

- **A feature is constant across all training windows of a fold.** It is dropped from
  that fold's screening. The drop is recorded, and no error is raised.
- **A feature is undefined for a window** (e.g. a ratio with a zero denominator on a flat
  window). It takes a defined fallback value, so no window is ever lost (Principle VI).
- **An evaluation animal's metric is undefined.** It is recorded as missing, not 0, as in
  feature 001.
- **The feature cache is missing or stale for some recordings.** Only those recordings
  are recomputed.
- **The model predicts no events for a recording.** That recording scores as in feature
  001 (sensitivity 0, no false alarms), without error.

## Requirements *(mandatory)*

### Functional Requirements

**Feature computation**

- **FR-001**: The system MUST compute candidate features for every window of every
  training recording, using exactly feature 001's windows (2 s long, 0.5 s step) and
  window labels.
- **FR-002**: The candidate feature set MUST contain at most 30 features, chosen from v1's
  measured findings (owner's decision, 2026-12-11):
  - Morphology is expanded, as v1's strongest group (removing it cost 0.033 event F1,
    p = 0.001).
  - Rhythmicity is expanded, as v1's second strongest group (removing it cost 0.018,
    p = 0.001).
  - Spectral and wavelet are kept compact, because v1 found them redundant with each
    other (removing either alone was within noise; removing both cost 0.025).
  - A small complexity family is added.
  - Artifact indicators are excluded: v1 measured them as dead weight (+0.005 when
    removed).
  The v1 numbers come from `artifacts/phase2` and v1's README (tag `v1-complete`).
- **FR-003**: Every feature MUST be documented with a name, a one-line definition and the
  family it belongs to (morphology, rhythmicity, spectral, wavelet or complexity).
- **FR-004**: Every feature value MUST be finite. Undefined cases MUST use a documented
  fallback, and no window may be removed.
- **FR-005**: Features MUST be cached per recording and recomputed only when a feature
  definition, the window settings or the prepared recording changes.
- **FR-006**: The system MUST NOT compute features for test-split recordings in this
  feature.

**Screening**

- **FR-007**: For each fold, the system MUST screen candidate features with tsfresh's
  relevance testing, using that fold's training animals only. Relevance MUST be decided
  by a per-animal vote: each of the 7 training animals is tested separately, and a
  feature is selected if it is relevant in at least 4 of the 7 (owner's decision,
  2026-12-11). Rationale: overlapping windows are not independent, so a test pooled over
  millions of windows would pass almost every feature. The animal is the unit of
  evidence (Principle I).
- **FR-008**: Screening MUST NOT read any window of the fold's evaluation animal.
- **FR-009**: The system MUST record, per fold, every candidate feature's test result and
  whether it was selected. Across folds, it MUST report how many folds selected each
  feature.

**Model**

- **FR-010**: In each fold, the system MUST train the feature model on that fold's
  selected features, from its training animals' windows only, with the library's
  default settings and no class weighting (owner's decision, 2026-12-11). Rationale: v1
  found that balanced weighting inflates probabilities against the true ~4% seizure
  prior. Unweighted probabilities keep a real scale for the stage-2 threshold search.
- **FR-011**: Training MUST be deterministic: a fixed seed, so a repeat run reproduces
  every probability exactly.
- **FR-012**: The system MUST record each fold's feature importances.
- **FR-013**: No hyperparameter search, U-Net or test-split prediction is part of this
  feature.

**Traces, events, scoring**

- **FR-014**: The system MUST produce exactly one out-of-fold trace per training
  recording, from the fold in which its animal is the evaluation animal.
- **FR-015**: Events MUST be formed and scored with feature 001's event formation,
  rodent-scale scoring, per-animal pooling and mean ± SD summary across the 8 animals,
  unchanged.

**Tracking**

- **FR-016**: The system MUST log the run in feature 001's parent/child layout, adding
  per-fold selected features, test results and feature importances. Settings MUST
  include the full candidate feature list and the screening rule.
- **FR-017**: All 40 out-of-fold traces MUST be retrievable from the parent run's
  identifier alone, each tagged with recording and animal, so the stage-2 search can use
  them without refitting.

### Key Entities

- **Candidate feature**: a named, documented number computed from a window. Belongs to
  one family.
- **Feature table**: one row per window of a recording, one column per candidate
  feature. Aligned with feature 001's window table.
- **Fold selection**: the features screening kept for one fold, with every candidate's
  test result.
- **Selection stability**: for each feature, the number of the 8 folds that selected it.
- **Feature model**: one fold's trained classifier, with its settings and feature
  importances.
- **Out-of-fold trace set**: the 40 traces, one per training recording, each produced by
  the fold that held out its animal. This is the input to the stage-2 search.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of training windows have a finite value for every candidate feature,
  and the feature tables align row for row with feature 001's 6.9 million training
  windows.
- **SC-002**: Computing features for all training recordings runs once, in under 2 hours
  on the development laptop. A full 8-fold run from cached features completes in under
  2 hours.
- **SC-003**: An automated check confirms that no fold's screening or training read any
  window of its evaluation animal, and that no test-split recording was used anywhere.
- **SC-004**: Re-running with the same code and data reproduces every selection, every
  probability and every metric exactly.
- **SC-005**: In every fold, the feature model's AUPRC exceeds the evaluation animal's
  seizure prevalence. If it does not, that is reported as a finding, not hidden.
- **SC-006**: All 40 out-of-fold traces load from the parent run's identifier alone, with
  no refitting and no other input.
- **SC-007**: 100% of reported per-animal and summary metrics, per-fold selections and
  feature importances can be found in the run records, with settings and code version.

## Assumptions

- Feature 001's prepared recordings, windows, labels, event formation, scoring and
  tracking are reused unchanged. This feature adds no new preprocessing.
- "Default settings" means the library defaults, unweighted, with a fixed seed. Tuning is
  the stage-1 search, a later feature.
- Event metrics at feature 001's fixed 0.5 threshold are provisional, because the stage-2
  search sets the threshold. AUPRC is this feature's threshold-free measure of the model.
- The LOAO number produced here is untuned. Nothing is selected on the evaluation
  animals, so it is not a selected maximum (Principle II). It is the feature model's
  starting point, not its result.
- Feature 001's logistic-regression baseline is scaffolding. Its numbers are not compared
  with this feature's (owner's decision, 2026-12-11).
- No artifact indicators are candidate features (FR-002). Artifact flagging, which marks
  bad-signal windows without removing them (Principle VI), is a separate later feature.
  Screening is feature selection, not artifact handling.
- No group ablations are planned. Feature choice is made by screening, model settings by
  the stage-1 search, and post-processing by the stage-2 search. At n = 8, most of v1's
  ablation differences were within fold-to-fold noise.
- Test-split features are computed in the final-evaluation feature, with definitions
  frozen.
- Development happens on one Apple-silicon laptop. The feature model trains on CPU.
