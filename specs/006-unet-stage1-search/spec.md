# Feature Specification: U-Net stage-1 search

**Feature Branch**: `006-unet-stage1-search` (spec directory; no branch created)

**Created**: 2026-12-19

**Status**: Draft

**Input**: Proposed by Claude after feature 005 and approved by the owner ("that plan looks
great. Please proceed", 2026-12-19): tune the U-Net's training recipe with the same kind of
search as CatBoost's stage 1 (feature 003). Score configurations by mean per-animal AUPRC
over 4 folds of 2 held-out animals, with pruning. Spend about 22 of the constitution's 24 U-Net
hours, in chunks, so about 30–35 configurations fit (revised at specification to 25–30; see
FR-007). Run the top 3 under full 8-fold LOAO to
produce their out-of-fold traces for the U-Net's stage-2 search. The search space stays
inside the existing recipe: widths, kernel, training steps, learning rate, the
Dice/cross-entropy balance, the share of seizure draws and segment length. No new
architectures, no post-processing tuning, no test split.

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`. A
**configuration** is one set of U-Net settings that the search evaluates (Optuna's
"trial"; Principle IX).

### User Story 1 - A budgeted, resumable search finds the best U-Net recipe (Priority: P1)

The researcher starts the search with one command. It proposes configurations, evaluates
each by cross-validation over the training animals, and ranks them by mean per-animal
AUPRC. It stops at a fixed budget and continues where it left off when run in chunks.

**Why this priority**: The feature's purpose. Principle III: the model is tuned on a
threshold-free score, separately from post-processing.

**Independent Test**: Run a short chunk, interrupt it, resume it. Completed
configurations are kept; the search stops at its budget.

**Acceptance Scenarios**:

1. **Given** the prepared recordings, **When** the search runs, **Then** each configuration
   is scored by the mean, over the 8 training animals, of each animal's out-of-fold AUPRC
   on 0.1 s trace bins, each animal scored by a model that never saw it.
2. **Given** a configuration whose running score after 2 folds is below the median of
   earlier configurations at the same point, **When** the pruning rule applies, **Then** it
   stops early, is recorded as pruned and is never chosen.
3. **Given** a spent budget, **When** the search is started again, **Then** it says so and
   does no further work.
4. **Given** an interruption, **When** the search restarts, **Then** it keeps every
   completed, pruned and failed configuration, discards only the interrupted one, and
   continues toward the same budget.

---

### User Story 2 - The top three configurations produce tuned out-of-fold traces (Priority: P1)

After the search, each of the three best configurations runs once under full 8-fold LOAO,
producing per-animal metrics, a summary and one out-of-fold trace per training recording
in feature 005's layout (0.1 s bins, `trace_window_s` recorded), so the U-Net's stage-2
search can load all three.

**Why this priority**: Stage 2 needs these traces, and Principle II requires development
numbers from full 8-fold LOAO. Three trace sets, as in feature 003, let stage 2 check
whether the AUPRC ranking survives post-processing.

**Independent Test**: Run the finals; confirm three runs, each with 8 folds and 40 traces
that load from the run identifier alone.

**Acceptance Scenarios**:

1. **Given** a finished search, **When** the finals run, **Then** they use exactly the
   settings of the three highest-scoring completed configurations, with feature 005's
   training seed, binning, event formation and scoring unchanged.
2. **Given** a final run, **When** its traces are requested by run identifier, **Then** all
   40 recordings' traces are returned with their bin width.
3. **Given** the finals, **When** reported, **Then** they sit beside feature 005's untuned
   run, each labelled a selected maximum (Principle II).
4. **Given** a final run repeated with the same settings, **When** compared, **Then** its
   traces are identical.

---

### User Story 3 - The search is traceable and its cost is accounted (Priority: P2)

The researcher can see every configuration: settings, per-animal AUPRC, status, wall
time. The search summary shows the budget used, the best score beside the untuned
recipe's score under the same evaluation, and the U-Net hours spent so far against the
constitution's 24 h.

**Why this priority**: Principle VIII, and the constitution's U-Net compute budget.

**Independent Test**: After a chunk, find one record per configuration and a summary
with hours used.

**Acceptance Scenarios**:

1. **Given** a search, **When** the tracking store is opened, **Then** there is one record
   per configuration with settings, status, per-animal AUPRC, score, wall time and code
   version.
2. **Given** the summary, **When** inspected, **Then** it shows the space, the budget, what
   was used, the best configuration, the untuned recipe's score and the total U-Net hours.
3. **Given** a final run, **When** inspected, **Then** it names its search, configuration and
   AUPRC rank.

---

### Edge Cases

- **A configuration fails** (for example out of memory or a non-finite loss): recorded as
  failed with the reason; it counts toward the cap; the search continues.
- **Every configuration is pruned or failed**: no best configuration, no finals.
- **A cap is reached mid-configuration**: the running configuration finishes; a cap is
  exceeded by at most one configuration's duration.
- **The best configuration is the untuned recipe**: a valid finding (tuning did not help).
- **Fewer than three configurations complete**: every completed one gets a final run.
- **Code or settings change between chunks**: resuming refuses; one search never mixes
  versions.
- **Configurations differ widely in cost**: wide models and many steps take several times
  longer; the time cap, not the configuration count, may end the search.

## Requirements *(mandatory)*

### Functional Requirements

**Evaluation of a configuration**

- **FR-001**: Each configuration MUST be evaluated by 4-fold cross-validation with fixed
  pairs of animals held out together, the same pairs as feature 003. Each fold trains on 6
  animals and scores the other 2.
- **FR-002**: A configuration's score MUST be the mean over the 8 animals of each animal's
  out-of-fold AUPRC on 0.1 s bins (feature 005's trace). A search objective, not a
  headline (Principle V).
- **FR-003**: Training within a fold MUST follow feature 005 (fold seed rule, seizure draw,
  fixed step budget, no early stopping), reading the fold's training animals only, and
  never the test split.

**Search**

- **FR-004**: Pruning MUST follow feature 003: after 2 of 4 folds, a configuration below the
  median of earlier configurations at that point is pruned; the first 5 are never pruned.
- **FR-005**: The search space MUST cover: encoder widths (narrower, v1's, wider, and v1's
  with a fifth level), kernel size, training steps, peak learning rate, the
  Dice/cross-entropy balance, the share of seizure draws, and segment length. Segment
  length MUST NOT change the amount of signal per batch (each batch holds 320 s of signal),
  so it trades context against the number of segments rather than compute. Ranges MUST be
  recorded with the search.
- **FR-006**: The first configuration MUST be feature 005's untuned recipe.
- **FR-007**: The search MUST stop at 40 configurations or 14 hours of search time,
  whichever comes first, run in chunks of at most 6 hours. Together with feature 005's
  about 2.2 h and the finals, this keeps the U-Net within the constitution's 24 h.
- **FR-007a**: Before the finals start, their cost MUST be estimated from the chosen
  configurations' search times; if the estimate would take the U-Net total past 24 h,
  the finals MUST refuse and report the numbers, leaving the choice to the owner.
- **FR-008**: The search MUST persist after each configuration, resume after interruption,
  refuse to resume across a change of code, data or settings, and be seeded.

**Finals**

- **FR-009**: After the search, each of the 3 highest-scoring completed configurations (all
  completed ones if fewer) MUST get one full 8-fold LOAO run through feature 005's command
  path, with its settings, producing per-animal metrics, summary and 40 traces.
- **FR-010**: Each final run's traces MUST load from its run identifier alone, with the bin
  width recorded.
- **FR-011**: Each final run MUST be labelled a selected maximum, and MUST record its search,
  configuration and AUPRC rank.
- **FR-012**: Which of the three goes forward is not decided here; that belongs to the
  U-Net's stage-2 search.

**Tracking**

- **FR-013**: One tracking record per configuration (settings, status, per-animal AUPRC,
  score, wall time, code version) and one search summary (space, budget, used, best, the
  untuned recipe's score, U-Net hours to date).

**Scope**

- **FR-014**: No new architectures, no change to binning, event formation or scoring, no
  post-processing tuning and no test-split evaluation.

### Key Entities

- **Configuration**: one set of U-Net settings, with status, per-animal AUPRC, score and
  wall time.
- **Search space**: the U-Net settings searched and their ranges.
- **Search**: the persisted record of configurations under one budget and one code and
  data version.
- **Tuned out-of-fold trace set**: the 40 traces of one final run; three of them feed the
  U-Net's stage-2 search.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The search finishes within its budget: at most 40 configurations and at most
  14 hours plus one configuration's duration; each chunk at most 6 hours plus one
  configuration.
- **SC-002**: An interrupted search loses at most the configuration in progress.
- **SC-003**: The summary states the best score and the untuned recipe's score side by
  side.
- **SC-004**: For each final run, all 40 traces load from its identifier alone.
- **SC-005**: Re-running one fold of a final run reproduces its trace exactly.
- **SC-006**: An automated check confirms no configuration trained on its held-out animals
  and no test-split recording was read.
- **SC-007**: 100% of configurations, the summary and the finals are in the tracking store
  with settings and code version.
- **SC-008**: In every fold of every final run, AUPRC exceeds prevalence; a miss is a
  finding.
- **SC-009**: Total U-Net compute (feature 005, search, finals) stays at or below 24 hours.

## Assumptions

- Feature 005's model, sampler, training, piecewise prediction, binning and LOAO path are
  reused; only the settings passed in change. Feature 003's search machinery (Optuna TPE,
  median pruning, SQLite persistence, fingerprint, budget, chunking) is reused through a
  search definition rather than copied.
- Cost per configuration was benchmarked at planning (research): a training step takes
  49–351 ms across the space against 129 ms for v1's recipe. An average configuration
  should take about 35 minutes (about 18 pruned), so about 25–30 configurations fit in
  14 h. The cap is 14 h rather than the 15–16 h first sketched, so that the finals (each
  costing up to about twice its configuration's search time) fit inside 24 h.
- The widest base width (32 channels) was left out: its steps take about 3× v1's, and two
  or three such configurations would eat a chunk.
- Searched models train on 6 animals, the finals on 7; the step budget is tuned on
  slightly less data, as in feature 003.
- The tuned LOAO numbers are selected maxima, mildly optimistic (Principle II); the test
  split is the honest estimate. v1's recipe itself came from these animals.
- A resumed search may propose different later configurations than an uninterrupted one;
  each configuration and each final run is deterministic.
- AUPRC on bins is comparable across U-Net configurations (same bins, same labels), not
  with CatBoost's AUPRC on windows.
