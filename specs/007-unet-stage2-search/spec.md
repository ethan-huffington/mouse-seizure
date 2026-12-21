# Feature Specification: U-Net stage-2 search

**Feature Branch**: `007-unet-stage2-search` (spec directory; no branch created)

**Created**: 2026-12-20

**Status**: Draft

**Input**: User description: "U-Net stage-2 search: run feature 004's post-processing search on the U-Net's saved out-of-fold traces, so the U-Net gets its own tuned event formation and phase 6 can compare two frozen pipelines. Candidates: feature 006's three final runs (configuration 27 eb9be498, rank 1 by search AUPRC, the reference; configuration 6 21141b73; configuration 18 8dd383f8) and feature 005's untuned U-Net (seed 0, ff8b2e54) to measure what stage-1 tuning bought. Same 12,720-setting grid, same 2 s bridge cap, same nested per-fold selection on mean event F1 over the 7 training animals, same frozen setting chosen on all 8, same selection rule (the reference goes forward unless another candidate has a higher mean nested event F1 with paired signed-rank p < 0.05), same reporting (provisional vs nested per candidate, the 2 x 2 untuned/chosen x provisional/nested table, edge and cap flags, stage-1 vs stage-2 ranking). Stage 2 must form events from each trace at the trace's own row width (0.1 s for the U-Net, read from the run's trace_window_s; 2 s for CatBoost runs that predate it), and CatBoost's stage-2 results must re-score identically after the change. Add a cross-model LOAO comparison, reported but not deciding: the chosen U-Net pipeline vs the chosen CatBoost pipeline (configuration 26 at its frozen setting), both nested, paired across the 8 animals. Results in a separate MLflow experiment, README section, explanatory page update. No refitting, no new grid, no test-split evaluation." (Proposed by Claude after feature 006; the owner said "let's start the next phase" and had authorised proceeding without questions unless critical.)

## User Scenarios & Testing *(mandatory)*

The user is the project owner, acting as researcher. Terms follow `docs/glossary.md` and
feature 004's spec: a **post-processing setting** is one combination of onset and
continuation thresholds, smoothing width, merge gap and minimum duration; a **candidate**
is one saved out-of-fold trace set from one model run.

### User Story 1 - Each U-Net candidate gets an honest event-level number (Priority: P1)

The researcher runs one command. For each U-Net candidate, it scores feature 004's fixed
set of post-processing settings on the saved traces, and within each of the 8 LOAO folds
it picks the allowed setting that does best on the 7 training animals and applies it to
the evaluation animal. The result is each candidate's per-animal event sensitivity, false
alarms per hour and the other metrics, with no animal's numbers coming from settings
chosen on that animal.

**Why this priority**: Every U-Net event-level number so far uses the provisional setting,
which applies no smoothing to a 0.1 s trace and so favours CatBoost's smoother 2 s
windows. Principle III requires each model's post-processing to be tuned at event level,
on saved probabilities, without refitting. Without this, the U-Net has no pipeline to
take to the test split.

**Independent Test**: Run the search on one candidate. Confirm that each evaluation
animal's metrics come from a setting chosen without its own traces, that no model is
fitted, and that the provisional setting reproduces the candidate run's logged metrics.

**Acceptance Scenarios**:

1. **Given** a U-Net candidate's saved traces, **When** the search runs, **Then** every
   setting in the fixed set is scored on every training animal, with events formed from
   0.1 s rows.
2. **Given** fold *k*, **When** its setting is chosen, **Then** the choice maximises mean
   event F1 over fold *k*'s 7 training animals among settings within the bridge cap, and
   is applied unchanged to the evaluation animal.
3. **Given** the provisional setting, **When** it is evaluated on a candidate, **Then** it
   reproduces that candidate run's logged per-animal event metrics exactly.
4. **Given** CatBoost's stage-2 results from feature 004, **When** they are recomputed
   after stage 2 learns to read each trace's row width, **Then** every score, choice and
   metric is unchanged.

---

### User Story 2 - One U-Net pipeline goes forward (Priority: P1)

After the search, one U-Net candidate and one frozen post-processing setting are selected
by the rule in FR-010. This is the U-Net pipeline the test-split evaluation will run
beside CatBoost's.

**Why this priority**: Phase 6 compares two frozen pipelines. The CatBoost pipeline was
fixed in feature 004; this fixes the U-Net's under the same kind of rule, set before
results are seen.

**Independent Test**: Apply the selection to recorded results. Confirm that it follows
FR-010 exactly, records its evidence, and yields one candidate and one frozen setting.

**Acceptance Scenarios**:

1. **Given** all candidates' nested results, **When** the selection runs, **Then** it
   applies FR-010 and records which candidate won, why, and the paired-test evidence.
2. **Given** the chosen candidate, **When** its frozen setting is produced, **Then** it is
   chosen on all 8 training animals within the bridge cap and recorded for the test split.
3. **Given** the chosen pipeline's development numbers, **When** they are reported,
   **Then** they are labelled a selected maximum (Principle II).

---

### User Story 3 - The results separate model, post-processing and model family (Priority: P2)

The researcher sees, each with a paired test across the 8 animals: the post-processing
effect for every candidate (nested against provisional); the U-Net 2 × 2 table ({untuned,
chosen} × {provisional, nested}); whether the three tuned candidates rank the same by
event F1 as by AUPRC; and the chosen U-Net pipeline against the chosen CatBoost pipeline,
both nested.

**Why this priority**: Feature 004 found that under tuned post-processing all CatBoost
candidates land at the same event F1, so stage-1 tuning improved AUPRC but not events.
Whether that holds for the U-Net, whose stage-1 tuning gained much more AUPRC (+0.097),
tests v1's central claim on a second model. The cross-model comparison is the first fair
LOAO comparison of the two families, since each now has its own post-processing.

**Independent Test**: From recorded results, build the 2 × 2 table, the rank comparison
and the cross-model comparison. Confirm that every difference carries a paired-test
p-value and that differences inside the noise are labelled as such.

**Acceptance Scenarios**:

1. **Given** the results, **When** the 2 × 2 table is built, **Then** it shows event
   sensitivity, false alarms per hour, event F1 and the seizure-count error (signed and
   absolute) for {untuned U-Net, chosen U-Net} × {provisional, nested}, with each effect's
   paired test.
2. **Given** the three tuned candidates, **When** they are ranked by nested event F1,
   **Then** that ranking is shown beside their AUPRC ranking, with whether the orders agree
   and whether the differences are inside the noise.
3. **Given** the chosen U-Net pipeline and CatBoost's chosen pipeline (configuration 26,
   from feature 004's summary run), **When** they are compared on their nested per-animal
   results, **Then** every reported metric carries a paired test, and the comparison is
   stated as reporting only: it chooses nothing.

---

### User Story 4 - The search is traceable and explained (Priority: P2)

The researcher can find every setting's score on every animal, the chosen setting per
fold, the frozen setting and each candidate's result, all linked to the trace run they came
from. The explanatory page gains a U-Net stage-2 section, with a figure made by the
project's code.

**Why this priority**: Principles VIII and IX.

**Independent Test**: Open the tracking store after a run and find each candidate's result,
score table and source link. Rerun the page generator and confirm the page is unchanged.

**Acceptance Scenarios**:

1. **Given** a finished search, **When** the tracking store is opened, **Then** each
   candidate's result names its source trace run and holds the score table, the chosen
   setting per fold and the frozen setting.
2. **Given** the explanatory page, **When** its generator is rerun, **Then** the page is
   unchanged and every U-Net stage-2 number on it carries its run identifier.

---

### Edge Cases

- **A setting predicts no events for an animal.** Its event F1 is 0, not undefined.
- **Ties on the training animals.** Broken by feature 004's deterministic rule (lowest
  setting index); the number of tied settings is recorded.
- **A chosen setting sits at a range edge or is held by the bridge cap.** Reported as a
  finding, with folds and parameter. The grid is not widened in this feature; widening it
  would need a spec amendment, as in feature 004.
- **The unsmoothed 0.1 s trace fragments into many short detections at low thresholds.**
  This makes scoring slower, not wrong; the runtime is measured at planning.
- **A candidate run lacks a recorded trace width.** Treated as 2 s, the width of every run
  made before the U-Net (CatBoost). A U-Net run without one is refused rather than
  guessed.
- **A trace run is missing recordings or cannot be loaded.** The search refuses to start,
  naming the run.
- **Stage 2 makes a candidate worse than its provisional setting** on the evaluation
  animals. Reported as a finding, with its paired test.
- **The untuned U-Net qualifies under FR-010.** It is eligible and would go forward; that
  would mean stage-1 tuning did not help at event level, and is reported as such.

## Requirements *(mandatory)*

### Functional Requirements

**Candidates and traces**

- **FR-001**: The candidates MUST be four saved out-of-fold trace sets: feature 006's
  three final runs (configuration 27 `eb9be498…`, configuration 6 `21141b73…`,
  configuration 18 `8dd383f8…`) and feature 005's untuned U-Net, seed 0 (`ff8b2e54…`).
  All four are eligible under FR-010.
- **FR-002**: Traces MUST be loaded from their run identifiers alone. No model is fitted or
  changed, and only training-split data is read (Principle II).
- **FR-003**: Stage 2 MUST form events from each candidate's trace at that trace's own row
  width, as recorded on its run (0.1 s for the U-Net). A run without a recorded width is
  a pre-U-Net run and is read at 2 s. Feature 004's CatBoost results MUST be reproduced
  exactly after this change (every score, fold choice, frozen setting and metric).

**Post-processing and search (unchanged from feature 004)**

- **FR-004**: The setting set MUST be feature 004's, unchanged: the same 12,720 settings
  (onset thresholds 0.10–0.99, continuation up to 0.3 below onset and not below 0.10,
  median smoothing 0–4 s, merge gap 0.5–6 s, minimum duration 0.5–6 s), identified by the
  same recorded definition and hash. Rationale: the two families' pipelines are then
  chosen from the same options, and the set is fixed before any U-Net stage-2 result.
- **FR-005**: The bridge cap MUST be feature 004's: a fold, and the frozen choice, may only
  choose a setting that bridges gaps of at most 2 s (the larger of its merge gap and half
  its smoothing width). Every setting is still scored and recorded.
- **FR-006**: Everything else in event formation and scoring MUST stay fixed: the 10 Hz
  event grid and the rodent-scale scoring (Principle IV).
- **FR-007**: Scoring, nested selection, tie-break and the frozen setting MUST work as in
  feature 004: each setting scored once per animal by event F1 from the animal's summed
  counts; per fold, the allowed setting with the highest mean event F1 over the 7 training
  animals, applied unchanged to the evaluation animal; the frozen setting chosen the same
  way on all 8 animals.
- **FR-008**: For each candidate, the result MUST report per-animal metrics at the nested
  setting (event sensitivity and false alarms per hour as headlines; event F1, event
  precision, sample-level F1, precision and recall, the seizure-count error signed and
  absolute, and Cohen's κ, each with its job stated, Principle V), a summary over the 8
  animals, the 8 chosen settings, and the same for the provisional setting.
- **FR-009**: Any chosen setting (per fold or frozen) at the edge of a range, or bound by
  the cap, MUST be flagged.

**Choosing the U-Net pipeline**

- **FR-010**: The candidate that goes forward MUST be chosen by feature 004's rule, with
  configuration 27 as the reference: configuration 27, the stage-1 AUPRC rank 1, goes
  forward unless another candidate has a higher mean nested event F1 *and* a paired
  signed-rank test of its per-animal nested event F1 against configuration 27's gives
  p < 0.05. If several qualify, the highest mean nested event F1 wins. The rule MUST be
  applied mechanically and its evidence recorded. Rationale: as in feature 004, switching
  needs evidence; configurations 27 and 6 differ by 0.0004 in search AUPRC and their full
  LOAO runs are indistinguishable, so rank 1 is a convention, not a claim.
- **FR-011**: The chosen pipeline's development numbers MUST be labelled a selected
  maximum (Principle II).

**Comparisons**

- **FR-012**: Every comparison of two sets of per-animal results MUST use a paired
  signed-rank test across the 8 animals and report its p-value; differences inside the
  noise MUST be reported as such. With 8 animals the smallest two-sided p is about 0.008.
- **FR-013**: The results MUST include the U-Net 2 × 2 comparison ({untuned, chosen} ×
  {provisional, nested}) and report the post-processing effect for each candidate and the
  model effect under tuned post-processing (chosen against untuned, both nested)
  separately, each with its paired test, as feature 004 FR-016 does.
- **FR-014**: The results MUST show the three tuned candidates' nested event-F1 ranking
  beside their AUPRC ranking, and state which of feature 004's three top-3 outcomes
  occurred (orders agree; differ clearly; differ within the noise).
- **FR-015**: The results MUST compare the chosen U-Net pipeline with CatBoost's chosen
  pipeline (configuration 26, nested, from feature 004's summary run
  `57893aad8b034010b75610bd9bc8b35b`) on every reported metric, paired across the 8
  animals. The comparison MUST be stated as reporting only: it does not choose a model
  family. Both pipelines go to the test split. Sample-level metrics are comparable across
  the two; AUPRC is not (0.1 s bins against 2 s windows) and MUST NOT be compared.

**Tracking and determinism**

- **FR-016**: Results MUST go to their own tracking experiment, separate from CatBoost's.
  Each candidate's result MUST be one tracked run in feature 004's layout, linked to its
  source trace run, carrying the score table, the chosen setting per fold and the frozen
  setting. A summary record MUST hold the candidates, the setting definition and its hash,
  the rule, the selection outcome and every comparison with its p-value, and MUST link to
  the CatBoost summary it compares against.
- **FR-017**: The search MUST be deterministic: a rerun reproduces every score, choice and
  metric exactly.

**Scope and explanation**

- **FR-018**: No refitting, no change to the setting set or the cap, no change to scoring,
  no test-split evaluation and no artifact QC are part of this feature.
- **FR-019**: The README and the explanatory page (`docs/search-strategy.html`) MUST gain a
  U-Net stage-2 section: the results with run identifiers, the 2 × 2 comparison, the
  top-3 outcome and the cross-model comparison, with at least one figure generated by the
  project's own code showing event results against the onset threshold for each U-Net
  candidate (Principle IX).

### Key Entities

- **Candidate**: one saved out-of-fold trace set (40 traces, 8 animals), identified by its
  source run, with its trace row width.
- **Setting set**: feature 004's fixed list of 12,720 settings, unchanged.
- **Score table**: event counts and event F1 for every setting on every animal, per
  candidate.
- **Nested result**: per candidate, each evaluation animal scored with the setting chosen on
  the other 7, with the 8 chosen settings.
- **Frozen setting**: per candidate, the allowed setting chosen on all 8 animals.
- **Chosen U-Net pipeline**: the candidate and frozen setting selected by FR-010.
- **Cross-model comparison**: paired tests of the chosen U-Net and CatBoost pipelines'
  nested per-animal results.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: An automated check confirms that no evaluation animal's metrics came from a
  setting chosen using its own traces.
- **SC-002**: The provisional setting reproduces every U-Net candidate run's logged
  per-animal event metrics exactly.
- **SC-003**: Recomputing feature 004's CatBoost stage 2 after the change reproduces every
  score, fold choice, frozen setting and metric of its summary run exactly.
- **SC-004**: The whole U-Net stage-2 search, all four candidates, finishes in under 6
  hours on the development laptop, with no model fitted.
- **SC-005**: A rerun reproduces every score, choice and metric exactly.
- **SC-006**: Every comparison reported carries a paired-test p-value across the 8 animals;
  none is stated as a difference without one.
- **SC-007**: For each candidate, the headline numbers are reported for both the
  provisional and the nested setting, with run identifiers.
- **SC-008**: Every chosen setting at a range edge or bound by the cap is reported.
- **SC-009**: Exactly one U-Net candidate and one frozen setting are recorded as the chosen
  pipeline, with the rule's evidence.
- **SC-010**: The explanatory page's figures are reproduced exactly by rerunning the
  generator, and every U-Net stage-2 number on the page carries its run identifier.

## Assumptions

- The U-Net's 0.1 s rows map one-to-one onto the 10 Hz event grid, so each recording's
  grid trace has the same length as CatBoost's and the score table costs about the same
  per setting. Feature 004's 12,720-setting grid took about 3 hours for five candidates.
  The U-Net's unsmoothed trace may form more detections at low thresholds, which slows
  event scoring; the cost is measured at planning.
- Reusing feature 004's grid unchanged means it was chosen with CatBoost in view
  (widened twice on CatBoost results). It is not adapted to U-Net results, so the U-Net's
  nested selection stays honest; a range edge the U-Net hits is reported, not fixed.
- The nested number removes post-processing selection bias, not model selection: the
  U-Net candidates were selected on the same 8 animals in stage 1. Every development
  number stays a selected maximum; only the test split is unselected.
- FR-010 tests three candidates against configuration 27 at p < 0.05 without correction,
  accepted for the same reason as in feature 004.
- No compute from the U-Net's 24 h budget is used: stage 2 trains nothing.
- The sampler-reseed fix of feature 006 (research R8) changed the stored fingerprints of
  the finished searches. Stage 2 reads final runs by run identifier, not the search
  studies, so it is unaffected.
- Phase 6 (the test split) is a later feature. It will run both frozen pipelines once.
