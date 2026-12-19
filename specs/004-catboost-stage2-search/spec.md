# Feature Specification: CatBoost stage-2 search

**Feature Branch**: `004-catboost-stage2-search` (spec directory; no branch created)

**Created**: 2026-12-18

**Status**: Draft

**Input**: User description: "CatBoost stage-2 search: tune post-processing (hysteresis thresholds, smoothing, merge gap, minimum duration) against event F1 on the saved out-of-fold traces of feature 003's three final runs, without refitting. Nested inside the 8-fold LOAO: in each fold, choose the settings on the 7 training animals' traces and score the held-out animal. The threshold range must reach well above 0.5, because the tuned models use class weights. Include feature 002's untuned run as a fourth candidate, so whether stage-1 tuning helped at event level gets a fair answer. Fix the rule for choosing among the candidates in this spec, before results are seen (003 FR-015a). Report event sensitivity and false alarms per hour as headlines; event F1 ranks only. No refitting, no U-Net, no test split." (Owner invoked `/speckit-specify` with no text, directly after this plan was proposed. The plan is taken as the description.) Clarified 2026-12-18: the untuned run is eligible to be chosen; the selection rule is FR-013's; and configuration 21, the best tuned unweighted model, is added as a fifth candidate, because 003's top three are near copies and cannot test the AUPRC ranking at event level. Amended 2026-12-18, after the first full run (summary run
`62ada3fd26f94978929071bf542549ad`, now superseded): every fold's chosen setting sat at the
upper edge of the merge-gap and minimum-duration ranges, and the untuned model's at the
lower edge of the onset range. The owner widened the grid (FR-004a) and replaced the
one-word model-versus-post-processing verdict with the two effects reported separately
(FR-016). The widened range was chosen after seeing results on these same 8 animals; the
selection within it stays nested, and the test split stays unused. Amended again
2026-12-19, after the widened run (summary run `e6888d1e7da94725b317aa69bda5225b`, now
superseded): every fold chose the 6 s maximum merge gap. The scorer credits one detection
spanning several annotated events with all of them, so event F1 rewards merging that
undercounts seizures (by 2.6 events/h, against 23.5 annotated). The owner capped how far a
chosen setting may bridge (FR-004b) and added the seizure-count error, signed and
absolute, to the reported metrics (FR-016). The cap removes the systematic undercount;
it does not make each animal's count more accurate. The scored grid is unchanged; only which settings a fold may choose
changed.

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md`. A
**post-processing setting** is one combination of the event-formation parameters below.
A **candidate** is one saved out-of-fold trace set, from one model run.

### User Story 1 - Each candidate model gets an honest event-level number (Priority: P1)

The researcher runs one command. For each candidate, it evaluates a fixed set of
post-processing settings on the saved traces, and within each of the 8 LOAO folds it picks
the setting that does best on the 7 training animals and applies it to the evaluation
animal. The result is each candidate's per-animal event sensitivity, false alarms per hour
and the other metrics, where no animal's numbers came from settings chosen on that animal.

**Why this priority**: This is the feature's purpose. Principle III requires
post-processing to be tuned at event level, on saved probabilities, without refitting.
Every event-level number so far uses the provisional threshold of 0.5, which is wrong for
the class-weighted tuned models (003 research R14).

**Independent Test**: Run the search on one candidate. Confirm that each evaluation
animal's metrics come from a setting chosen without its own traces, and that the run never
fits a model.

**Acceptance Scenarios**:

1. **Given** a candidate's saved traces, **When** the search runs, **Then** every setting in
   the fixed set is scored on every training animal, by that animal's event F1.
2. **Given** fold *k*, **When** its setting is chosen, **Then** the choice maximises the mean
   event F1 over the 7 training animals of fold *k* only, and is then applied unchanged
   to the evaluation animal.
3. **Given** the provisional setting (threshold 0.5, no hysteresis, no smoothing, 0.5 s
   merge gap, 1 s minimum duration), **When** it is evaluated, **Then** it reproduces the
   candidate run's logged per-animal event metrics exactly.
4. **Given** any candidate, **When** the search finishes, **Then** its per-animal results,
   the 8 chosen settings and a summary over the 8 animals are reported, with event
   sensitivity and false alarms per hour as the headlines.

---

### User Story 2 - One model and one post-processing setting go forward (Priority: P1)

After the search, one candidate and one post-processing setting are selected as the
CatBoost pipeline, by the rule fixed in FR-013. This is the pipeline the final test-split
evaluation will run, and the one compared with the U-Net.

**Why this priority**: 003 deliberately left this choice to stage 2, under a rule fixed
before results are seen (003 FR-015a). Without it, the CatBoost side of the comparison has
no single answer.

**Independent Test**: Run the selection on recorded results. Confirm that it applies the
rule in FR-013 exactly, records its evidence, and produces one model and one frozen
setting.

**Acceptance Scenarios**:

1. **Given** all candidates' nested results, **When** the selection runs, **Then** it
   applies FR-013's rule and records which candidate won, why, and the paired-test
   evidence it used.
2. **Given** the chosen candidate, **When** its frozen setting is produced, **Then** that
   setting is chosen on all 8 training animals and recorded for the test-split
   evaluation.
3. **Given** the chosen pipeline's development numbers, **When** they are reported,
   **Then** they are labelled as a selected maximum (Principle II).

---

### User Story 3 - The results say how much comes from the model and how much from post-processing (Priority: P2)

The researcher sees four comparisons, each across the 8 animals with a paired test:
the untuned and the tuned model, each with the provisional and the tuned post-processing.
The researcher also sees whether the four tuned candidates rank the same by event F1 as
they did by AUPRC, and whether class weighting helps at event level once each model has
its own post-processing.

**Why this priority**: v1's central finding was that event-level performance is decided
by post-processing far more than by the classifier. Principle III exists to make that
claim testable. This feature can test it. It also closes 003's top-3 check, made
informative by a candidate that differs in class weighting.

**Independent Test**: From recorded results, produce the 2 × 2 table and the rank
comparison. Confirm that every difference carries a paired-test p-value, and that
differences inside the noise are labelled as such.

**Acceptance Scenarios**:

1. **Given** the results, **When** the 2 × 2 table is built, **Then** it shows event
   sensitivity, false alarms per hour and event F1 for {untuned model, chosen tuned model}
   × {provisional setting, stage-2 nested setting}. Each row and column difference carries
   a paired-test p-value across the 8 animals.
2. **Given** the four tuned candidates, **When** they are ranked by stage-2 event F1,
   **Then** that ranking is shown beside their AUPRC ranking, with whether they agree and
   whether the event-F1 differences are inside the noise.
3. **Given** configuration 26 (square-root balanced weights) and configuration 21 (no
   weights), **When** both have their nested stage-2 results, **Then** they are compared
   on the headlines and event F1 with a paired test.

---

### User Story 4 - The search is traceable and explained (Priority: P2)

The researcher can see every setting tried and its score on every animal, the chosen
setting in every fold, and each candidate's result, all pointing back to the trace run they
came from. The explanatory page gains a stage-2 section with its results and a figure made
by the project's code.

**Why this priority**: Principles VIII and IX. The 003 page promised stage-2 results.

**Independent Test**: Open the tracking store after a run. Find each candidate's result,
its per-setting score table and its link to its source run. Regenerate the page and confirm
it is unchanged.

**Acceptance Scenarios**:

1. **Given** a finished search, **When** the tracking store is opened, **Then** each
   candidate's result names its source trace run, and holds the per-setting, per-animal
   score table, the chosen setting per fold and the frozen setting.
2. **Given** the explanatory page, **When** its generator is rerun, **Then** the page is
   unchanged, and every stage-2 number on it carries its run identifier.

---

### Edge Cases

- **A setting predicts no events for an animal.** Its event F1 for that animal is 0, not
  undefined, so it can still be compared.
- **Two settings tie on the training animals.** A deterministic tie-break picks one (the
  plan fixes which), and the tie is recorded.
- **The chosen setting sits at the edge of a range** in some fold, for example the highest
  threshold offered. That suggests the range was too narrow. It is reported as a finding,
  with the folds and parameter affected.
- **The onset threshold is below the continuation threshold.** Such combinations are not
  valid hysteresis and are not in the set.
- **Folds choose very different settings.** That is a result about stability, not an
  error. The spread of chosen settings is reported.
- **A candidate's trace run cannot be loaded, or is missing recordings.** The search
  refuses to start, naming the run, rather than score a partial candidate.
- **Stage 2 makes a candidate worse than its provisional setting** on the evaluation
  animals. That is possible when choices do not transfer between animals. It is reported
  as a finding, with its paired test.

## Requirements *(mandatory)*

### Functional Requirements

**Candidates**

- **FR-001**: The candidates MUST be five saved out-of-fold trace sets: feature 003's three
  final runs (configurations 26, 25 and 27: `5620feb8…`, `13c71b62…`, `31821f0a…`),
  feature 002's untuned run (`b2ed33ac…`), and a final run of configuration 26's best
  unweighted rival, configuration 21 (FR-001a). All five are eligible under the same rule
  (owner's decisions, 2026-12-18). Rationale: the untuned run measures what tuning bought;
  configuration 21 separates the effect of class weighting from the rest of tuning, which
  003's near-identical top three cannot.
- **FR-001a**: Configuration 21 (search AUPRC 0.7584, the best completed configuration with
  no class weights) MUST get one full 8-fold LOAO run, made exactly as 003's final runs
  were (003 FR-012 to FR-015 and FR-018): same screening, event formation and scoring,
  traces saved, labelled a selected maximum, linked to the search run, deterministic. Its
  record MUST state that it was added after the search for its class weighting, not for
  its rank.
- **FR-002**: Traces MUST be loaded from their run identifiers alone. No model is fitted or
  changed. Only training-split data is read (Principle II).

**Post-processing**

- **FR-003**: A post-processing setting MUST consist of: an onset threshold and a
  continuation threshold (hysteresis: an event starts when the trace rises above the onset
  threshold and lasts while it stays above the continuation threshold; equal values mean a
  single threshold), a smoothing width applied to the trace before thresholding (including
  none), a merge gap and a minimum duration.
- **FR-004**: The threshold range MUST reach at least 0.95 and extend below 0.5, so it
  covers the scale of every candidate. The tuned models' median seizure-window
  probability is 0.94, against 0.77 for the untuned model. All ranges MUST be recorded.
- **FR-004a** (amendment, 2026-12-18): The ranges MUST extend beyond the edges the first
  run hit: onset thresholds down to 0.10, smoothing up to 4 s, merge gaps up to 6 s and
  minimum durations up to 6 s.
- **FR-004b** (amendment, 2026-12-19): A fold MUST choose only among settings that bridge
  gaps of at most 2 s, where a setting bridges the larger of its merge gap and half its
  smoothing width. Every setting in the grid is still scored and recorded. A parameter
  held at its largest value by this cap MUST be reported as bound by the cap, not as at
  the edge of its range. Rationale: event F1 as scored cannot see merging, and 4.2% of
  annotated inter-event gaps are under 2 s, so the cap keeps the annotator's distinct
  events distinct.
- **FR-005**: Everything else in event formation and scoring MUST stay fixed: the window
  probabilities are averaged onto the same 10 Hz grid, and events are scored with the same
  rodent-scale parameters (Principle IV).
- **FR-006**: The provisional setting MUST be expressible, and MUST be in the evaluated
  set, so stage 2 is compared with what came before and the new event formation is checked
  against the old.

**Search**

- **FR-007**: The set of settings MUST be fixed before any result is seen. It MUST be the
  same for every candidate and every fold, and MUST NOT adapt to scores. Rationale: an
  adaptive search guided by scores that include the evaluation animal would let that
  animal influence which settings are tried, a subtle leak. A fixed set removes it, and
  costs little because each setting takes seconds.
- **FR-008**: The size of the set MUST be fixed in advance and recorded, and the set MUST be
  reproducible from the recorded definition.
- **FR-009**: Each setting MUST be scored on each training animal by that animal's event F1,
  from the event counts of all its recordings together. Event F1 ranks only; it is not a
  headline (Principle V).
- **FR-010**: Nested selection: for each LOAO fold, the setting with the highest mean event
  F1 over that fold's 7 training animals MUST be chosen and applied, unchanged, to the
  evaluation animal. Ties MUST be broken deterministically.
- **FR-011**: For each candidate, the result MUST report per-animal metrics for the nested
  setting (event sensitivity and false alarms per hour as headlines; event F1, event
  precision, sample-level F1, precision and recall, burden error and Cohen's κ, each with
  its job stated, Principle V), a summary over the 8 animals, and the 8 chosen settings.
  Any chosen setting at the edge of a range, or bound by the cap (FR-004b), MUST be
  flagged.
- **FR-012**: Each candidate MUST also get a frozen setting, chosen the same way on all 8
  training animals. It is what a later test-split evaluation would use. Its own LOAO score
  is a selected maximum; the nested result is the development estimate.

**Choosing the pipeline**

- **FR-013**: The candidate that goes forward MUST be chosen by this rule (owner's decision,
  2026-12-18): configuration 26, the AUPRC rank 1, goes forward unless another candidate
  has a higher mean nested event F1 *and* a paired signed-rank test of its per-animal
  nested event F1 against configuration 26's gives p < 0.05. If several candidates
  qualify, the one with the highest mean nested event F1 goes forward. The rule MUST be
  applied mechanically and its evidence recorded. Rationale: switching needs evidence, so
  a winner picked on noise among near-equal candidates cannot replace the stage-1
  choice.
- **FR-014**: The chosen pipeline's development numbers MUST be labelled a selected maximum:
  the model was selected among candidates on the same 8 animals (Principle II).

**Comparisons**

- **FR-015**: Every comparison between two sets of per-animal results MUST use a paired
  signed-rank test across the 8 animals and report its p-value. Differences inside the
  noise MUST be reported as such (Principle VIII). With 8 animals, the smallest possible
  two-sided p-value is about 0.008, so most differences will not reach significance; that
  is a property of n = 8 and is stated.
- **FR-016**: The results MUST include the 2 × 2 comparison of User Story 3: {untuned model,
  chosen tuned model} × {provisional setting, nested stage-2 setting}, on event
  sensitivity, false alarms per hour, event F1 and the seizure-count error (burden error,
  predicted minus annotated events per hour), both signed (bias) and absolute (each
  animal's accuracy; added 2026-12-19, because signed errors cancel across animals). It
  MUST report the two effects
  separately, each with its paired test: the post-processing effect for each candidate
  (nested against provisional), and the model effect under tuned post-processing (chosen
  tuned model against the untuned model, both nested). It does not reduce them to one
  word (amendment, 2026-12-18: a one-word verdict depends on which model the
  post-processing effect is measured on).
- **FR-017**: The results MUST show the four tuned candidates' event-F1 ranking beside
  their AUPRC ranking, and state which of the explanatory page's three outcomes of the
  top-3 check occurred. They MUST also compare configurations 26 and 21 (class weights
  against none) on the headlines and event F1 (FR-015).

**Tracking and determinism**

- **FR-018**: Each candidate's stage-2 result MUST be one tracked run, in the layout of
  features 002 and 003 (per-animal records and events), linked to its source trace run. It
  MUST carry the per-setting, per-animal score table, the chosen setting per fold and the
  frozen setting.
- **FR-019**: A summary record MUST hold the candidates, the setting definition and its
  size, the selection rule, the selection outcome and all comparisons with their p-values.
- **FR-020**: The search MUST be deterministic: a rerun reproduces every score, choice and
  metric exactly.

**Scope**

- **FR-021**: No refitting beyond configuration 21's final run (FR-001a), no change to
  features, screening or model settings, no U-Net, no test-split evaluation and no
  artifact QC are part of this feature.

**Explanation**

- **FR-022**: The explanatory page (`docs/search-strategy.html`) MUST gain a stage-2 section:
  how the nested selection works and why the set of settings is fixed, the results with
  run identifiers, the 2 × 2 comparison and the top-3 outcome. It MUST have at least one
  figure generated by the project's own code, showing how event results depend on the
  threshold for each candidate (Principle IX).

### Key Entities

- **Candidate**: one saved out-of-fold trace set (40 traces, 8 animals), identified by its
  source run.
- **Post-processing setting**: onset and continuation thresholds, smoothing width, merge
  gap and minimum duration.
- **Setting set**: the fixed, recorded list of settings every candidate is scored on.
- **Score table**: event F1 for every setting on every animal, per candidate.
- **Nested result**: per candidate, each evaluation animal scored with the setting chosen on
  the other 7, with the 8 chosen settings.
- **Frozen setting**: per candidate, the setting chosen on all 8 animals.
- **Chosen pipeline**: the candidate and frozen setting selected by FR-013.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An automated check confirms that no evaluation animal's metrics came from a
  setting chosen using its own traces.
- **SC-002**: The provisional setting reproduces every candidate run's logged per-animal
  event metrics exactly.
- **SC-003**: The whole stage-2 search, all five candidates, finishes in under 4 hours on
  the development laptop, with no model fitted. (Configuration 21's final run, about 35
  minutes, is separate and comes first.)
- **SC-003a**: Configuration 21's final run has 8 folds and 40 traces that load from its run
  identifier alone, and AUPRC above prevalence in every fold.
- **SC-004**: A rerun reproduces every score, choice and metric exactly.
- **SC-005**: Every comparison reported carries a paired-test p-value across the 8 animals;
  none is stated as a difference without one.
- **SC-006**: For each candidate, the headline numbers (event sensitivity, false alarms per
  hour) are reported for both the provisional and the nested setting, with run
  identifiers.
- **SC-007**: Every chosen setting at the edge of a range or bound by the cap is reported;
  none goes unreported.
- **SC-008**: Exactly one candidate and one frozen setting are recorded as the chosen
  pipeline, with the rule's evidence.
- **SC-009**: The explanatory page's figures are reproduced exactly by rerunning the
  project's generator, and every stage-2 number on the page carries its run identifier.

## Assumptions

- Scoring one setting on all 40 training recordings takes about 0.24 s with cached
  traces (measured at planning, research R6). The first grid of 2,820 settings took 42
  minutes for all five candidates. The widened grid of 12,720 settings costs about 3 hours,
  within SC-003 as amended.
- A setting's score on an animal does not depend on the fold, because the traces are
  already out-of-fold. Each setting is therefore scored once per animal, and the nested
  selection reuses those scores. This is equivalent to rescoring per fold, and 8 times
  cheaper.
- At threshold 0.5 the tuned model flags 4.3% of windows, against a seizure prevalence of
  3.8%; it flags as many as the untuned model does at 0.5 only near 0.8 (measured on
  `5620feb8…` and `b2ed33ac…`). Hence FR-004.
- The scorer's own fixed rodent-scale rules still apply after post-processing. For example,
  it treats events closer than 0.5 s as one, so merge gaps below 0.5 s change little.
- The nested stage-2 number removes post-processing selection bias but not model selection:
  the tuned models were chosen on the same 8 animals in stage 1. Every development number
  stays a selected maximum (Principle II); only the test split is unselected.
- The candidate features were informed by v1 on the same animals (002 caveat). That
  optimism carries through unchanged.
- Feature 001's event formation remains the provisional default until this feature's chosen
  setting replaces it for the chosen pipeline. Earlier runs are not rewritten.
- Artifact QC, which flags bad-signal windows without removing them (Principle VI), is a
  later feature. Stage 2 scores every window.
- Configuration 21 was chosen after seeing stage-1 scores, for its class weighting. That is
  a choice on development data, which Principle II allows, and it is made before any
  stage-2 result exists, so it cannot bias the stage-2 comparison. It is recorded as such.
- Configuration 21's final run must be made before any project code changes for this
  feature: the stage-1 search refuses to be read by code that differs from the code that
  ran it (003 FR-010).
- FR-013 tests up to four candidates against configuration 26, each at p < 0.05 without
  correction, so a false switch is somewhat more likely than 5%. That is accepted: a switch
  can only happen when one candidate is better in nearly every animal, and the candidates
  are close, so a wrong switch costs little.
