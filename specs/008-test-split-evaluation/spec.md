# Feature Specification: Test-split evaluation

**Feature Branch**: `008-test-split-evaluation` (spec directory; no branch created)

**Created**: 2026-12-21

**Status**: Draft

**Input**: User description: "Test-split evaluation (phase 6): evaluate the two frozen pipelines once on the official test split (10 animals), as the constitution's Principle II requires. Pipelines: CatBoost configuration 26 with its frozen stage-2 setting (004 summary 57893aad) and U-Net configuration 27 with its frozen stage-2 setting (007 summary 20262410). Each model is refit once on all 8 training animals with its frozen settings (CatBoost: screening on all 8, then fit; U-Net: same steps and recipe); nothing is chosen after the test split is opened. Also evaluated, reporting only: each family's untuned model with its own frozen stage-2 setting (does 'tuning bought nothing at event level' hold on unseen animals?), and each chosen model at the provisional setting (the post-processing effect on unseen animals). Seeds: seed 0 is the primary result for every pipeline; seeds 1 and 2 of the chosen models are refit too and reported as seed spread only. Headlines: event sensitivity and false alarms per hour per test animal (mean ± SD over 10 animals); also event F1, event precision (diagnostic), sample-level F1/precision/recall (against the published benchmark, cited, not re-run), Cohen's kappa (one annotator), AUPRC within a model only. No burden or count error on the test split (cropped at 100 seizures). Primary comparison, reporting only: U-Net vs CatBoost, paired signed-rank across the 10 test animals. Development (nested LOAO, selected maxima) against test reported side by side per pipeline. Safeguards: a pre-registration file listing every frozen choice and its hash is committed before the run; the run refuses if the frozen definitions do not match it, and refuses if a test-split evaluation already exists. A rehearsal check runs the same refit-predict-score path on a training fold (train on 7, evaluate the 8th) and must reproduce the logged LOAO trace and nested result exactly, without reading test data. The README states that v2 re-evaluates the split v1 already saw (including v1's CatBoost collapse there). Results in a separate MLflow experiment, README section. Final HTML write-up pages are a later feature." (Proposed by Claude after feature 007; the owner said "let's start the next phase" and had authorised proceeding without questions unless critical. The run on the test split waits for the owner's confirmation.)

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`. A
**pipeline** is one model recipe plus one post-processing setting. A **frozen** pipeline
is one whose every choice was made on the 8 training animals before this feature. The
**test split** is the official held-out set of 10 animals (`test_M1` … `test_M10`); a
**test animal** is one of them.

### User Story 1 - Both frozen pipelines get their unselected number (Priority: P1)

The researcher runs one command, once. It refits each frozen model on all 8 training
animals, predicts every test recording, forms events with the pipeline's frozen setting
and scores each test animal. The result is each pipeline's event sensitivity and false
alarms per hour on 10 animals that no choice has seen in v2.

**Why this priority**: Every development number so far is a selected maximum (Principle
II). The test split is the only generalisation estimate the project produces, and it can
be produced only once.

**Independent Test**: Inspect the result record. Confirm that every frozen choice matches
the committed pre-registration, that every model was fitted only on training animals,
and that each test animal's metrics come from the frozen setting.

**Acceptance Scenarios**:

1. **Given** the committed pre-registration, **When** the evaluation runs, **Then** each
   model is refit on the 8 training animals with exactly the recorded recipe and seed,
   and no test-split recording enters any fit.
2. **Given** a refit model and a test recording, **When** events are formed, **Then**
   they use the pipeline's frozen setting at the trace's own row width, and the trailing
   truncated annotated event is dropped before scoring (Principle VI).
3. **Given** the scored test animals, **When** headlines are reported, **Then** they are
   event sensitivity and false alarms per hour, as mean ± SD over the 10 test animals,
   and no burden or count error appears.

---

### User Story 2 - The run is provably once and provably frozen (Priority: P1)

Before the run, every frozen choice is written to a pre-registration file with a hash,
and the owner commits it. The run checks the live definitions against that file and
refuses on any difference. It refuses if a completed test-split evaluation already
exists.

**Why this priority**: v1 already evaluated this split, and the project knows how v1's
CatBoost fared there. The only defence against the result shaping the pipeline is a
record, made before the run, that the pipeline did not change.

**Independent Test**: Change one frozen value and run: it refuses. Run with a completed
evaluation recorded: it refuses. Run with a matching pre-registration and no prior
evaluation, on the rehearsal path: it proceeds.

**Acceptance Scenarios**:

1. **Given** a pre-registration file, **When** any recorded value differs from the live
   frozen definitions (a model run, a setting, a seed, the scoring parameters, the data
   cache), **Then** the evaluation refuses before reading any test-split recording.
2. **Given** a completed test-split evaluation in the results store, **When** the
   evaluation is started again, **Then** it refuses and prints the existing result.
3. **Given** a completed evaluation, **When** it is reported, **Then** the record names
   the pre-registration hash and the git commit it ran from.

---

### User Story 3 - The rehearsal proves the path before the split is opened (Priority: P1)

Before the test run, the researcher runs a rehearsal: the same refit, predict, form and
score path, pointed at one training fold (fit on 7 training animals, evaluate the 8th).
It must reproduce that fold's logged trace and its logged nested and provisional results
exactly, for every model recipe in the evaluation.

**Why this priority**: The test run cannot be repeated, so a bug found after it costs the
split. Reproducing logged development results with the identical code path is the
strongest check available without opening the split.

**Independent Test**: Run the rehearsal. It reads no test-split recording and reports,
per recipe, whether the trace and the per-animal metrics match.

**Acceptance Scenarios**:

1. **Given** a recipe and the rehearsal fold, **When** the rehearsal refits on that fold's
   7 training animals with the fold's seed, **Then** the evaluation animal's trace equals
   the logged out-of-fold trace exactly.
2. **Given** that trace, **When** events are formed with the fold's own nested choice and
   with the provisional setting, **Then** the metrics equal the logged nested and
   provisional per-animal results exactly.
3. **Given** the rehearsal, **When** it runs, **Then** no test-split recording, label or
   feature table is read.

---

### User Story 4 - The results answer the questions phase 6 was for (Priority: P2)

The researcher sees, on the test split: the U-Net pipeline against the CatBoost pipeline,
paired across the 10 test animals; each chosen pipeline against its family's untuned
model with its own frozen setting; each chosen model at its frozen setting against the
provisional setting; development (nested LOAO) beside test for every pipeline; seed
spread for the chosen models; and the published benchmark beside the sample-level
numbers.

**Why this priority**: Development showed that, after stage 2, tuning bought nothing at
event level and the two families were equal. The test split says whether that holds on
unseen animals, and v1's collapse makes the CatBoost transfer the most watched number.

**Independent Test**: From the result record alone, reproduce every reported comparison,
with its paired test and p-value.

**Acceptance Scenarios**:

1. **Given** the per-animal test results, **When** comparisons are made, **Then** each
   uses a paired signed-rank test across the 10 test animals, reports the p-value, and
   reports differences with p ≥ 0.05 as inside the noise (Principle VIII).
2. **Given** a comparison, **When** it is reported, **Then** it is labelled reporting
   only: nothing is chosen from test-split results.
3. **Given** development and test numbers for a pipeline, **When** they are shown side by
   side, **Then** the development number is labelled a selected maximum and the two are
   not tested against each other as if paired (they are different animals).
4. **Given** the sample-level numbers, **When** the published benchmark is shown beside
   them, **Then** the benchmark numbers are labelled as cited from its paper, not
   computed here.

---

### User Story 5 - The result is traceable and the history is stated (Priority: P2)

Every reported number traces to a logged run in a separate results experiment. The README
gains a test-split section that states that v2 re-evaluates a split v1 already evaluated,
including what v1 found there, and that v2's choices were frozen before this run.

**Why this priority**: Principles II and VIII.

**Independent Test**: Pick any number in the README section and find it in the logged
runs; confirm the README states the re-evaluation and v1's result.

**Acceptance Scenarios**:

1. **Given** the README section, **When** a number is traced, **Then** it is found in the
   test-evaluation experiment with its run ID.
2. **Given** the README, **When** read, **Then** it states that v1 evaluated this split,
   that v1's feature pipeline collapsed there, and that v2's pipelines were frozen and
   pre-registered before the split was opened.

### Edge Cases

- **A test animal with no predicted events**: event precision is undefined for that
  animal; it is reported as such and excluded from that metric's mean and paired test,
  with the exclusion stated. Sensitivity and false alarms are still defined.
- **Identical values for both sides of a comparison in every animal**: reported with no
  non-zero differences and p = 1.0, as in features 004–007; the count of non-zero
  differences is always shown.
- **The run fails before any test animal is scored** (for example during a refit): no
  test-split result exists, and the run may be restarted under the same pre-registration.
  The failed attempt is recorded.
- **The run fails after scoring has begun**: the partial attempt is recorded. A restart
  is allowed only under the identical pre-registration, recomputes every result from the
  start, and the record shows both attempts. Nothing about the pipelines may change in
  between.
- **A refit model differs from what the pre-registration describes** (for example a
  different number of selected features is not a difference; a different recipe is): the
  recipe, seed and training recordings are what is checked, not fitted outputs.
- **Test recordings with a different native sampling rate**: they pass through the same
  signal chain as training recordings (Principle VI); nothing test-specific is added
  beyond dropping the trailing truncated event.
- **The U-Net compute budget**: the refits are evaluation, not search. Their compute is
  logged and reported beside the constitution's 24 h search budget (assumption below).

## Requirements *(mandatory)*

### Functional Requirements

**The evaluated pipelines**

- **FR-001**: The evaluation MUST include exactly these pipelines at seed 0:
  1. CatBoost configuration 26 at its frozen setting (004 summary run
     `57893aad8b034010b75610bd9bc8b35b`): the CatBoost **primary** pipeline;
  2. U-Net configuration 27 at its frozen setting (007 summary run
     `202624107f12418692eec3a87967f4a1`): the U-Net **primary** pipeline;
  3. CatBoost's untuned model (feature 002) at its own frozen setting from 004;
  4. the untuned U-Net (feature 005) at its own frozen setting from 007;
  5. CatBoost configuration 26 at the provisional setting;
  6. U-Net configuration 27 at the provisional setting.
  Pipelines 5 and 6 reuse the models of pipelines 1 and 2.
- **FR-002**: The chosen models (configurations 26 and 27) MUST also be refit with seeds 1
  and 2 and evaluated at their frozen settings. These are seed spread only: seed 0 is the
  result for every pipeline.
- **FR-003**: Each model MUST be refit once per seed on all 8 training animals, with the
  recipe of its development run: for CatBoost, feature screening on all 8 animals and
  then a fit with the run's settings; for the U-Net, the run's architecture and training
  settings, including the same number of training steps. Seeds for the refits MUST follow
  a rule fixed in the pre-registration.
- **FR-004**: No test-split recording, label or feature MUST enter any fit, screening or
  setting.

**Events and scoring**

- **FR-005**: Events MUST be formed from each test trace at its own row width with the
  pipeline's setting, and scored with the project's rodent-scale scoring (Principle IV).
- **FR-006**: The trailing truncated annotated event of each test recording MUST be
  dropped before event scoring (Principle VI).
- **FR-007**: Per test animal, the evaluation MUST report event sensitivity, false alarms
  per hour, event F1, event precision, sample-level F1, precision and recall, Cohen's κ
  and AUPRC. It MUST NOT report seizure burden or count error on the test split.
- **FR-008**: Summaries MUST be mean ± SD over the 10 test animals, never over recordings.

**Comparisons (all reporting only)**

- **FR-009**: The **primary comparison** MUST be U-Net pipeline 2 against CatBoost
  pipeline 1, paired signed-rank across the 10 test animals, on every metric of FR-007
  except AUPRC (the two families compute it on different rows).
- **FR-010**: The evaluation MUST also report, each with a paired signed-rank test across
  the 10 test animals: each primary pipeline against its family's untuned pipeline (the
  model effect under tuned post-processing); each primary pipeline against the same
  model at the provisional setting (the post-processing effect).
- **FR-011**: For every pipeline, the development result (nested LOAO for frozen
  settings, LOAO for the provisional setting) MUST be shown beside the test result, the
  development number labelled a selected maximum, with no paired test between them.
- **FR-012**: For the chosen models, the spread of each FR-007 metric over seeds 0, 1 and
  2 MUST be reported per test animal and as a summary.
- **FR-013**: Sample-level F1, precision and recall MUST be shown beside the published
  benchmark's numbers, cited from its paper and labelled as not computed here. v1's test
  numbers MAY be shown for context, labelled as v1.
- **FR-014**: Every comparison MUST be labelled reporting only. No pipeline, setting or
  claim of superiority MUST be chosen from test-split results beyond what the paired
  tests show.

**Safeguards**

- **FR-015**: A pre-registration file MUST list every frozen choice that decides the
  results: for each pipeline, its source runs, model recipe, seed rule and seeds,
  post-processing setting and trace width; the scoring parameters; the signal settings
  and data cache key; the list of test recordings; the metrics and comparisons of FR-007
  to FR-013. It MUST carry a hash of its contents.
- **FR-016**: The evaluation MUST rebuild the frozen definitions from the logged runs and
  refuse to start if they differ from the pre-registration, before reading any test-split
  recording.
- **FR-017**: The evaluation MUST refuse to start if a completed test-split evaluation
  exists in the results store, and print that result instead. An incomplete attempt MUST
  allow a restart under the identical pre-registration (Edge Cases).
- **FR-018**: The evaluation MUST refuse to start unless the pre-registration file is
  committed and unchanged in the working tree, and MUST record the commit.
- **FR-019**: A rehearsal MUST run the same refit, predict, form and score path on one
  training fold for each model recipe of FR-001 (CatBoost configuration 26, CatBoost
  untuned, U-Net configuration 27, U-Net untuned), and MUST pass only if the evaluation
  animal's trace and its nested and provisional per-animal results equal the logged
  development results exactly. It MUST read no test-split data.

**Records and outputs**

- **FR-020**: Results MUST be logged to a new experiment, separate from development
  experiments, with one run per pipeline and seed, and one summary run holding the
  per-animal tables, comparisons, seed spread and the pre-registration hash.
- **FR-021**: Each refit model and each test trace MUST be saved with its run, so any
  test result can be recomputed without refitting.
- **FR-022**: The README MUST gain a test-split section with the results, the
  comparisons labelled reporting only, the benchmark citation, and the statement that v2
  re-evaluates a split v1 already evaluated, with v1's result there.
- **FR-023**: The refits' compute MUST be logged, and the U-Net's reported beside the
  constitution's 24 h budget.

### Key Entities

- **Pre-registration**: the committed record of every frozen choice, the metrics and the
  comparisons, with a content hash.
- **Pipeline**: a model recipe (source run, seed) plus a post-processing setting and
  trace width.
- **Refit model**: one model fitted on the 8 training animals for one recipe and seed.
- **Test trace**: a refit model's probabilities over one test recording.
- **Test result**: one pipeline's per-test-animal metrics.
- **Comparison**: two pipelines' per-animal values on one metric, with a paired test.
- **Rehearsal result**: per recipe, whether the training-fold trace and metrics matched.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The rehearsal passes for all 4 model recipes, with zero differences in
  traces and per-animal metrics, before the test split is opened.
- **SC-002**: The test-split evaluation completes exactly once: at the end there is one
  completed evaluation record, and a second start refuses.
- **SC-003**: Changing any single frozen value makes the evaluation refuse before any
  test-split recording is read (shown in tests, not on the real split).
- **SC-004**: Every pipeline of FR-001 and every seed of FR-002 has a per-animal result
  for all 10 test animals.
- **SC-005**: Every number in the README section traces to a logged run.
- **SC-006**: Every comparison reports its paired test and p-value, and none is used to
  choose anything.
- **SC-007**: The whole evaluation, refits included, completes in under 3 hours.
- **SC-008**: The README states the re-evaluation of the split and v1's result there.

## Assumptions

- **Refit, not fold ensembles.** A frozen pipeline is deployed as one model trained on all
  training data. The 8 fold models of development are not averaged; the stage-2 setting
  was chosen on single-model traces.
- **Same training length.** The U-Net refit runs the same number of steps as its
  development folds, with 8 animals instead of 7. No early stopping exists to retune.
- **Seeds.** Seed 0 is primary because development used seed 0. Seeds 1 and 2 show how
  much one refit varies; they do not average into the result.
- **Untuned pipelines use their own frozen settings** from 004 and 007, chosen on the 8
  training animals in those features.
- **Compute budget.** The constitution's 24 h budget covers the U-Net search. Features 005
  and 006 counted the baseline and finals in it (22.9 h used). The refits and rehearsal
  here are evaluation, about 1.5 h of U-Net time; they are logged and reported beside the
  budget rather than counted in it. The owner confirms this before the run.
- **Benchmark numbers** are those v1 cited from arXiv:2601.00459 (AugUNet1D sample-level
  F1 about 0.90, precision 0.91, recall 0.90; Twin Peaks precision 0.67, recall 0.81).
  Their scoring is not v2's, so they are context, not a test.
- **Test data preparation.** The test recordings were prepared by the same code as the
  training recordings (feature 001), and their trailing truncated events are already
  dropped there. Feature tables and bin tables for test recordings are built by the same
  code in the evaluation run, after the safeguards pass.
- **The owner confirms** the pre-registration and commits it before the run. This feature
  builds and checks everything up to that point, then waits.
- **Out of scope**: changing any pipeline; any new search; analysing the cause of a
  train/test difference beyond reporting it (Principle VIII); the final HTML write-up
  pages (a later feature).
