# Feature Specification: CatBoost stage-1 search

**Feature Branch**: `003-catboost-stage1-search` (spec directory; no branch created)

**Created**: 2026-12-11

**Status**: Draft

**Input**: User description: "CatBoost stage-1 search: tune CatBoost hyperparameters with Optuna under the 8-fold LOAO from feature 002 (same 29 features, same per-fold screening), maximising mean per-animal AUPRC. Prune unpromising trials after 3 folds. Cap at 40 trials or 12 h, resumable in ≤ 8 h chunks from a SQLite-persisted study. Log one MLflow run per trial, then a final LOAO run with the best settings that saves out-of-fold traces in feature 002's layout. Why: the tuned classifier's traces are the input to the stage-2 post-processing search. No post-processing tuning, no U-Net, no test-split evaluation." (Owner invoked `/speckit-specify` with no text, after this draft was proposed. The draft is taken as the description.)

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`. A
**configuration** is one set of model settings that the search evaluates; Optuna calls
it a trial. That word is used here only in this sense, never for a data segment
(Principle IX).

### User Story 1 - A budgeted, resumable search finds the best model settings (Priority: P1)

The researcher starts the search with one command. It proposes configurations, evaluates
each one by cross-validation over the training animals, and keeps the configuration with
the highest mean per-animal AUPRC. It stops at a fixed budget. If it is interrupted or run
in chunks, it continues where it left off.

**Why this priority**: This is the feature's purpose. Principle III requires the model to
be tuned against a threshold-free score, separately from post-processing.

**Independent Test**: Run the search for a short chunk, interrupt it, and resume it.
Confirm that completed configurations are kept, not rerun, and that the search stops at
its budget with one best configuration.

**Acceptance Scenarios**:

1. **Given** feature 002's cached feature tables, **When** the search runs, **Then** each
   configuration is scored by the mean, over the 8 training animals, of each animal's
   out-of-fold AUPRC. Each animal is scored by a model that never saw it.
2. **Given** a configuration whose running score after its first folds is clearly worse
   than earlier configurations, **When** the pruning rule (FR-005) applies, **Then** it
   is stopped early, recorded as pruned and never chosen as best.
3. **Given** the search reached its configuration cap or time cap, **When** it is started
   again, **Then** it reports that the budget is spent and does no further work.
4. **Given** the search was interrupted partway, **When** it is restarted, **Then** it
   keeps every completed and pruned configuration, discards only the interrupted one,
   and continues toward the same budget.
5. **Given** any configuration, **When** it is evaluated, **Then** screening runs per fold
   exactly as in feature 002, on the same 29 candidate features, using training animals
   only.

---

### User Story 2 - The top three configurations produce tuned out-of-fold traces (Priority: P1)

After the search, the researcher runs each of the three best configurations once under
full 8-fold LOAO. This produces each one's out-of-fold traces, per-animal metrics and
summary, in feature 002's layout, so the stage-2 search can load all three.

**Why this priority**: The stage-2 search needs these traces. Principle II requires the
reported development number to come from full 8-fold LOAO. Three trace sets rather than
one let stage 2 check whether ranking by AUPRC also ranks by event-level performance
after post-processing. AUPRC is blind to the time order of a trace, so the
configuration with the best AUPRC is not guaranteed to be best for events (owner's
decision, 2026-12-11; explained in `docs/search-strategy.html`).

**Independent Test**: Run the final cross-validations. Confirm three runs, each with 8
folds and one trace per training recording, and that each run's traces load from its
identifier alone, exactly as for feature 002.

**Acceptance Scenarios**:

1. **Given** a finished search, **When** the final runs execute, **Then** they use exactly
   the settings of the three highest-scoring completed configurations, with feature
   002's screening, event formation and scoring unchanged.
2. **Given** any final run, **When** its traces are requested by its run identifier,
   **Then** all 40 training recordings' traces are returned, each tagged with recording
   and animal.
3. **Given** the final runs, **When** their summaries are reported, **Then** they sit
   beside feature 002's untuned run (AUPRC, event sensitivity, false alarms per hour).
   Each is labelled as a selected maximum (Principle II).
4. **Given** a final run is repeated with the same code, data and settings, **When** the
   results are compared, **Then** they are identical.

---

### User Story 3 - The search is fully traceable (Priority: P2)

The researcher can see every configuration the search tried: its settings, its per-animal
AUPRC, whether it completed or was pruned, and how long it took. The final run points back
to the search that chose it.

**Why this priority**: Principle VIII: every number traces to a record. It also shows
whether tuning mattered: how far the best configuration is from feature 002's defaults,
and how flat the score is across configurations.

**Independent Test**: After a search, open the tracking store. Find one record per
configuration and the search's summary. Confirm the final run names its search and best
configuration.

**Acceptance Scenarios**:

1. **Given** a search, **When** the researcher opens the tracking store, **Then** there is
   one record per configuration, with its settings, status (complete or pruned), the
   per-animal AUPRC of every fold it ran, its score, its wall time and the code version.
2. **Given** a search, **When** the researcher inspects its summary, **Then** it shows the
   search space, the budget, how much was used, the best configuration and its score, and
   the score of feature 002's default configuration under the same evaluation.
3. **Given** the final run, **When** it is inspected, **Then** it records the search it
   came from and the best configuration's settings.

---

### Edge Cases

- **A configuration fails** (for example, an invalid combination of settings or a fit
  error). It is recorded as failed with the reason. The search continues, and a failed
  configuration counts toward the cap.
- **Every configuration is pruned or failed.** The search reports that no configuration
  completed. No best configuration is chosen and no final run starts.
- **The time cap is reached mid-configuration.** The running configuration is allowed to
  finish or is discarded. The cap is not exceeded by more than one configuration's
  duration.
- **An animal's AUPRC is undefined in a fold.** That cannot occur on this data, since every
  training animal has seizures. If it did, the configuration would be recorded as failed
  rather than scored on fewer animals.
- **The best configuration is feature 002's defaults.** That is a valid result, reported as
  a finding: tuning did not help.
- **Fewer than three configurations complete.** Every completed configuration gets a final
  run, and the shortfall is reported.
- **The search's code or data changes between chunks.** Resuming refuses to continue and
  says so. A new search must be started, so one search never mixes evaluations.

## Requirements *(mandatory)*

### Functional Requirements

**Evaluation of a configuration**

- **FR-001**: Each configuration MUST be evaluated by 4-fold cross-validation over the 8
  training animals, with fixed pairs of animals held out together (owner's decision,
  2026-12-11; Principle II allows coarser animal-grouped folds for searches). Each fold
  trains on 6 animals and evaluates the other 2. Every animal is scored once, by a model
  that did not train on it. The pairs are fixed for the whole search and recorded with
  it.
- **FR-002**: A configuration's score MUST be the mean, over the 8 animals, of each
  animal's out-of-fold window AUPRC. AUPRC is threshold-free (Principle III). It is a
  search objective here, not a headline (Principle V).
- **FR-003**: Within each fold, screening MUST run exactly as in feature 002 (29
  candidates, local matching, drift probes, and a vote of at least 4 training animals,
  now out of 6). It MUST use that fold's training animals only.
- **FR-004**: The search MUST read training-split data only. No test-split recording may
  inform any choice (Principle II).

**Search**

- **FR-005**: Configurations whose running mean AUPRC, after 2 of the 4 folds, is below
  the median of earlier configurations at the same point MUST be stopped and
  recorded as pruned. The first several configurations MUST NOT be pruned, so the median
  rests on evidence.
- **FR-006**: The search space MUST cover tree depth, learning rate, number of trees, L2
  regularisation, class weighting (none, balanced, square-root balanced), random
  strength and row subsampling (the fraction of windows each tree sees). Ranges MUST be
  recorded with the search. (Amended at planning: minimum leaf size was replaced, because
  CatBoost ignores it for its default symmetric trees; research R4.)
- **FR-007**: The first configuration evaluated MUST be feature 002's default settings,
  so the search shows directly whether tuning beats the defaults.
- **FR-008**: The search MUST stop at 40 configurations (completed, pruned and failed
  together) or 12 hours of total search time, whichever comes first.
- **FR-009**: The search MUST be resumable. Its state MUST persist after each
  configuration, and it MUST be runnable in chunks of at most 8 hours. A resumed search
  MUST keep all completed, pruned and failed configurations and continue toward the
  same budget.
- **FR-010**: Resuming MUST refuse to continue if the code version, the feature
  definitions, the search space or the evaluation settings differ from the search's
  start.
- **FR-011**: The search MUST be seeded, so a search that runs uninterrupted proposes the
  same configurations in the same order.

**Final run**

- **FR-012**: After the search, each of the 3 highest-scoring completed configurations
  (all completed ones if fewer than 3) MUST get one full 8-fold LOAO run. Each run
  produces per-animal metrics, the summary and one out-of-fold trace per training
  recording. Each MUST use feature 002's screening and feature 001's event formation and
  scoring, unchanged. Rationale: the stage-2 search tunes post-processing on all three
  and reports whether the AUPRC ranking matches the event-F1 ranking after
  post-processing (owner's decision, 2026-12-11).
- **FR-013**: Each final run's traces MUST be retrievable from its run identifier alone, in
  feature 002's layout, so the stage-2 search can use them without refitting.
- **FR-014**: Each final run's summary MUST be labelled a selected maximum, and MUST NOT be
  presented as the generalisation estimate (Principle II).
- **FR-015**: The final runs MUST be deterministic: a repeat with the same settings
  reproduces every probability and metric exactly.
- **FR-015a**: Choosing which of the three goes forward is not part of this feature. That
  choice belongs to the stage-2 search, under a rule fixed in its specification before
  its results are seen.

**Tracking**

- **FR-016**: Every configuration MUST have its own tracking record (one record per
  configuration, constitution Tracking), with settings, status, per-fold AUPRC, score,
  wall time and code version.
- **FR-017**: The search MUST have a summary record with the search space, the budget,
  budget used, the best configuration, its score and the default configuration's score.
- **FR-018**: Each final run MUST record which search and which configuration it came
  from, and that configuration's AUPRC rank (1 to 3) in the search.

**Scope**

- **FR-019**: No post-processing tuning (stage 2), no change to the candidate features or
  the screening rule, no U-Net and no test-split evaluation are part of this feature.

**Explanation**

- **FR-020**: The project MUST include a standalone explanatory page in v2's HTML style
  (Principle IX), shared with later pages through one stylesheet. It MUST explain why the
  model and post-processing are tuned separately, what AUPRC can and cannot see, where
  the split can cost performance (pruning, choosing the winner), the top-3 check and its
  possible outcomes, and why a joint search was not chosen. Its figure MUST be generated
  by the project's own code (Principle IX). When the search and final runs complete,
  their results MUST be added to the page with their run identifiers (Principle VIII).

### Key Entities

- **Configuration**: one set of model settings proposed by the search, with its status
  (complete, pruned, failed), its per-animal AUPRC, its score and its wall time.
- **Search space**: the settings searched and their ranges.
- **Search**: the persisted record of all configurations under one budget and one fixed
  code and data version. It is resumable.
- **Best configuration**: the completed configuration with the highest score. The top
  three by score each get a final run.
- **Tuned out-of-fold trace set**: the 40 traces from one final run. There are three, one
  per top configuration, and they are the input to the stage-2 search.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The search, including every chunk, finishes within its budget: no more than
  40 configurations, and no more than 12 hours plus one configuration's duration.
- **SC-002**: A search interrupted and resumed loses at most the one configuration in
  progress at the interruption. Every completed configuration is kept.
- **SC-003**: The first configuration is feature 002's defaults. The search summary
  reports the best score and the defaults' score side by side, so the gain from tuning
  (which may be zero) is stated as a number.
- **SC-004**: For each of the three final runs, all 40 tuned out-of-fold traces load from
  that run's identifier alone, with no refitting.
- **SC-005**: Re-running a final run with the same settings reproduces every probability
  and metric exactly.
- **SC-006**: An automated check confirms that no configuration's screening or training
  read its held-out animals' windows, and that no test-split recording was used.
- **SC-007**: 100% of configurations, the search summary and the final run's metrics can
  be found in the tracking store, with settings and code version.
- **SC-008**: In every fold of every final run, AUPRC exceeds the evaluation animal's
  seizure prevalence. A miss is reported as a finding.
- **SC-009**: The explanatory page exists, and its figure is reproduced exactly by
  rerunning the project's generator. After the runs, every result it states carries its
  run identifier.

## Assumptions

- Feature 002's feature tables, screening, model wrapper, LOAO loop and tracking are
  reused. The only model change is which settings are passed in.
- Screening keeps all 29 features on this data (002 research R10). Screening still runs
  per fold, so the evaluation stays leak-free if that ever changes.
- The number of trees is a searched setting. No early stopping is used, because it would
  need an inner validation split.
- Class weighting is searched even though feature 002 chose unweighted. Feature 002's
  reason was to keep a real probability scale for the threshold. The stage-2 search tunes
  the threshold on whatever scale the tuned model produces, so the reason no longer rules
  weighting out. Which weighting wins is a finding.
- A default feature-002 run takes about 24 minutes under 8-fold LOAO. Under the search's
  4 folds (4 fits on 6 animals instead of 8 fits on 7), the defaults should take about
  10 minutes, so 40 configurations should take about 7 hours. Larger trees or more of
  them take longer, so the 12-hour cap may still end the search first.
- Search models train on 6 animals and the final run's on 7. Settings that depend on data
  size, such as the number of trees, are therefore tuned on slightly less data than the
  final model uses. That is the accepted price of the cheaper evaluation.
- The tuned LOAO number is a selected maximum (Principle II). The candidate features were
  also informed by v1 on the same animals (002 caveat), so it is mildly optimistic twice
  over. The test split, run once in the final-evaluation feature, is the honest estimate.
- Nested cross-validation (an inner search per outer fold) would remove the selection
  bias, but it would multiply the cost about 7 times. It is out of scope; the bias is
  documented instead.
- Determinism holds on the development laptop with a fixed thread count. A resumed search
  may propose different later configurations than an uninterrupted one would, because
  the proposer's state depends on the history. The final run is deterministic either
  way.
- Event metrics at the fixed 0.5 threshold remain provisional until the stage-2 search.
- Three final runs cost about 75 minutes (about 25 minutes each), against 25 for one. That
  is the price of measuring whether AUPRC picks the best model for events.
- Pruning can also discard a configuration that would have been good for events. That
  risk is judged low, because it needs a clearly worse ranking to give better events. It
  is accepted, not checked: checking it would mean scoring every configuration on
  events.
