---
description: "Task list for 004-catboost-stage2-search"
---

# Tasks: CatBoost stage-2 search

**Input**: Design documents from `specs/004-catboost-stage2-search/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Included. The spec requires automated checks:
- SC-001: no evaluation animal informs its own setting
- SC-002: the provisional setting reproduces the logged metrics
- SC-004: determinism

The constitution gate requires `uv run pytest` to pass. Within each story, write the
tests first and confirm they fail before implementing.

**Organization**:
- **Phase 1 comes first, without exception.** Configuration 21's final run must happen
  before any change under `src/mouse_seizure/`. After such a change, the stage-1 study
  refuses to be read (research R11).
- One phase per user story. US1 and US2 are P1; US3 and US4 are P2.
- The real run needs code from all four stories (it logs as it goes), so it is collected
  in Phase 7.
- Interfaces are in [contracts/library.md](contracts/library.md). Field constraints are
  cited as `data-model.md` `Entity.field`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1–US4 from spec.md

---

## Phase 1: Setup — the fifth candidate (before any `src/` change)

- [ ] T001 Add `--configuration N` (repeatable, `argparse`) to `experiments/catboost_finals.py` per [contracts/cli.md](contracts/cli.md).
  - When given, run exactly the named configurations instead of `search.top(...)`. Use the same loop body, with the configuration's true AUPRC rank among completed configurations.
  - Add the params `role = added` and `added_reason`, and the tag `added_by = 004-catboost-stage2-search` ([contracts/run-record.md](contracts/run-record.md)).
  - Exit 1, naming the configuration, if a named one is not `COMPLETE`.
  - Edit nothing under `src/`.
- [ ] T002 Run `caffeinate -s uv run python experiments/catboost_finals.py --configuration 21` in the background (about 35 min).
  - Confirm one 8-fold run with `auprc_rank = 16` and `role = added`.
  - Confirm AUPRC above prevalence in all 8 folds, and that `tracking.load_traces` gives 40 recordings and 8 animals (SC-003a).
  - Rerun it and confirm it is skipped.
  - Record the parent run ID for T003.

**Checkpoint**: all five candidates' traces exist. `src/` may now change.

---

## Phase 2: Foundational (blocking)

**Purpose**: the settings, the parameterised event formation and the trace-less logging
that every story builds on. Features 001–003 must not change in behaviour.

- [ ] T003 Extend `src/mouse_seizure/config.py` per [contracts/library.md](contracts/library.md) `config`.
  - Add the frozen `STAGE2` (research R4).
  - Add the frozen `Candidate` with the fields `data-model.md` `Candidate.name`, `Candidate.run_id`, `Candidate.configuration`, `Candidate.search_auprc`, `Candidate.auprc_rank` and `Candidate.class_weights`.
  - Add `CANDIDATES` in the order `c26, c25, c27, c21, untuned`, with T002's run ID for `c21`.
  - Give each a provenance docstring, as the existing constants have.
- [ ] T004 [P] Extend `tests/test_events.py`:
  - **Validation.** `PostProcessing` rejects `continuation > onset`, thresholds outside (0, 1) and negative durations, naming the field (`data-model.md` `PostProcessing.onset`, `PostProcessing.continuation`, `PostProcessing.smooth_s`, `PostProcessing.merge_gap_s`, `PostProcessing.min_duration_s`).
  - **`PROVISIONAL`** equals (0.5, 0.5, 0, 0.5, 1.0), built from `config`.
  - **Provisional identity.** On several synthetic traces, `form_events(s, p, d)` and `form_events(s, p, d, PROVISIONAL)` equal a frozen copy of feature 001's algorithm (threshold, merge, then minimum duration).
  - **`hysteresis`:**
    - a run above the continuation threshold is kept only if it reaches the onset threshold;
    - equal thresholds give `trace >= t`;
    - the result equals a `scipy.ndimage.label` reference on random traces, including runs that touch either end.
  - **`smooth`:** width 0 is the identity; a 1-bin spike disappears at 1 s; the edges of a long plateau stay in place.
  - **`grid_to_events`** with explicit merge gap and minimum duration behaves as with the defaults when given the defaults.
  - **Signature.** Update `test_signature_is_trace_and_duration_only` to allow exactly one extra keyword, `setting`, defaulting to `PROVISIONAL`.
- [ ] T005 Implement per [contracts/library.md](contracts/library.md) `events` in `src/mouse_seizure/events.py`.
  - Add `PostProcessing` with its validation (`data-model.md` `PostProcessing.*`), and `PROVISIONAL`.
  - Add `smooth` (median filter, research R2) and `hysteresis` (run-length, research R3).
  - Make `grid_to_events` take the merge gap and minimum duration, defaulting to the config values. Add `events_from_grid`, and `form_events(..., setting=PROVISIONAL)`.
  - Update the module docstring to describe the pipeline (research R1).
- [ ] T006 [P] Extend `tests/test_tracking.py`: a `CVResult` whose `traces` dict is empty logs children with `events.parquet` and no `trace.parquet`. Everything else matches a normal `log_cv` run.
- [ ] T007 Update `log_cv` in `src/mouse_seizure/tracking.py` to skip `trace.parquet` when the result has no trace for an animal (contract `tracking`).
- [ ] T008 Regression check (quickstart step 3). Run `uv run pytest`. Then, in the background:
  - `skeleton_loao.py` must be identical to `12fedec2`;
  - `catboost_loao.py` must be identical to `b2ed33ac`;

  comparing parent metrics, parent params and `load_traces` probabilities (helper `compare_runs.py` from 003 T010). Fix any difference before going on.

**Checkpoint**: the parameterised event formation is proven identical by default.

---

## Phase 3: User Story 1 — Each candidate gets an honest event-level number (P1)

**Goal**: for any candidate, a score table over the fixed grid, nested fold choices and
the nested per-animal result.

**Independent test**: on synthetic traces for 8 animals, a fold's choice is unchanged when
the evaluation animal's rows change, and the provisional rows equal `animal_metrics`' event
metrics.

### Tests

- [ ] T009 [P] [US1] Write `tests/test_stage2.py` (US1 part):
  - **Grid.** `setting_grid()` has 2,820 settings in the order of `data-model.md` `Setting grid.setting_id` and contains `PROVISIONAL`. Rebuilding from `grid_definition()` gives identical rows. `grid_hash()` is stable.
  - **Score table**, on small synthetic traces with known events:
    - counts sum over an animal's recordings;
    - `event_f1` is 0 when nothing is predicted, while `event_precision` is NaN (`data-model.md` `Score table.event_f1`, `Score table.event_precision`);
    - the event columns equal `scoring.animal_metrics` for the same events.
  - **`choose`:** the maximum mean over the given animals; the lowest index wins ties; `n_tied` is correct.
  - **Nesting (SC-001).** `fold_choices` is unchanged when every row of the evaluation animal is altered (`data-model.md` `Fold choice.training_animals`).
  - **`edge_flags`** flags the outer edges and not the "off" values (research R7; `data-model.md` `Fold choice.edge_flags`).
  - **`nested_result`:** its per-animal event metrics equal the score table rows for the chosen settings, and it holds no traces.
  - **`check_provisional`** returns nothing on matching metrics, and names the animal and metric on a mismatch.
  - **`load_candidate`** refuses traces missing a recording, naming the run.

### Implementation

- [ ] T010 [US1] Implement in `src/mouse_seizure/stage2.py` (new):
  - `grid_definition`, `grid_hash` and `setting_grid` (`data-model.md` `Setting grid.setting_id`; continuation floor and rounding per research R4).
  - `load_candidate` (`data-model.md` `Candidate.run_id`).
  - `score_table`, with the columns `data-model.md` `Score table.tp`, `.fp`, `.ref_true`, `.n_pred`, `.n_ref_annotated`, `.hours`, `.event_f1`, `.event_sensitivity`, `.false_alarms_per_hour` and `.event_precision`, and the caching of research R6.
  - `check_provisional`.
- [ ] T011 [US1] Implement in `src/mouse_seizure/stage2.py`:
  - `choose` and `edge_flags`.
  - `fold_choices`, producing `data-model.md` `Fold choice.evaluation_animal`, `.training_animals`, `.setting_id`, `.inner_mean_event_f1`, `.n_tied` and `.edge_flags`.
  - `frozen_choice` (`data-model.md` `Frozen setting.setting_id`, `.mean_event_f1`, `.mean_event_sensitivity`, `.mean_false_alarms_per_hour`, `.n_tied`, `.edge_flags`).
  - `nested_result`, returning a `loao.CVResult` per `data-model.md` `Nested result.per_animal`, `.events` and `.traces` (empty).
- [ ] T012 [US1] Write `experiments/catboost_stage2.py`, the candidate loop, per [contracts/cli.md](contracts/cli.md) behaviour steps 1–2:
  - grid checks;
  - for each candidate: load the traces and the recordings' events, build the score table, run the provisional check (exit 1 before logging on mismatch), compute fold choices, the nested result and the frozen setting;
  - print the per-candidate stdout block, with development numbers labelled "selected maximum".

  Logging comes in T021.

**Checkpoint**: running the script on one candidate prints honest nested numbers.

---

## Phase 4: User Story 2 — One model and one setting go forward (P1)

**Goal**: the FR-013 rule applied mechanically, with its evidence.

**Independent test**: on synthetic per-animal tables, the rule keeps the reference unless a
candidate is higher with p < 0.05, and picks the highest mean among several qualifiers.

- [ ] T013 [P] [US2] Extend `tests/test_stage2.py`:
  - **`paired_test`:** p = 0.0078 when all 8 differences share a sign; p = 1.0 with `n_nonzero = 0` when all are zero; `n_nonzero` counts correctly; animals are matched by ID, not by position.
  - **`select_pipeline`:**
    - the reference stays when no one qualifies;
    - a higher mean with p ≥ 0.05 does not qualify;
    - with two qualifiers, the higher mean wins;
    - the untuned candidate can win;
    - `data-model.md` `Selection.chosen`, `Selection.frozen_setting` and `Selection.untuned_qualifies` are set.
- [ ] T014 [US2] Implement `paired_test` (research R8) and `select_pipeline` (research R9; `data-model.md` `Selection.rule`, `.chosen`, `.chosen_run_id`, `.frozen_setting`, `.untuned_qualifies`, and the per-candidate rows) in `src/mouse_seizure/stage2.py`.
- [ ] T015 [US2] In `experiments/catboost_stage2.py`, apply the selection after the candidate loop and print the selection table and the chosen pipeline with its frozen setting.

**Checkpoint**: one pipeline is chosen by the fixed rule.

---

## Phase 5: User Story 3 — Model against post-processing (P2)

**Goal**: the 2 × 2 table, the comparisons, the verdict and the top-3 outcome.

**Independent test**: on synthetic results, every comparison row carries a p-value, the
outcome maps as research R9 says, and the verdict follows research R10.

- [ ] T016 [P] [US3] Extend `tests/test_stage2.py`:
  - **`top3_outcome`:** orders agree; differ within noise; differ clearly.
  - **`comparisons`** has the rows of research R10, each with the fields `data-model.md` `Comparison.comparison`, `.metric`, `.a`, `.b`, `.mean_a`, `.mean_b`, `.mean_diff`, `.n_nonzero`, `.statistic`, `.p` and `.inside_noise`.
  - **`two_by_two`** has 4 rows, and uses `c26` as "chosen" when the untuned model is chosen (`data-model.md` `Two-by-two table`).
  - **`verdict`** returns each of `postprocessing`, `model` and `cannot_separate` in the cases research R10 defines (`data-model.md` `Selection.verdict`).
- [ ] T017 [US3] Implement `top3_outcome` (`data-model.md` `Selection.outcome`), `comparisons`, `two_by_two` and `verdict` in `src/mouse_seizure/stage2.py` (research R9, R10).
- [ ] T018 [US3] In `experiments/catboost_stage2.py`, print the top-3 outcome, the 2 × 2 table, the verdict, and every comparison with its p-value, marking p ≥ 0.05 as inside the noise.

**Checkpoint**: the analysis is complete on screen.

---

## Phase 6: User Story 4 — Traceable and explained (P2)

**Goal**: every number in MLflow; the page can show stage 2.

**Independent test**: after a run on synthetic data in a temporary store, each candidate run
has its score table and source link, and the summary run has its artifacts.

- [ ] T019 [P] [US4] Extend `tests/test_tracking.py`:
  - a stage-2 candidate run carries the tags, params and artifacts of [contracts/run-record.md](contracts/run-record.md), with children holding `pp.*` params, `inner_mean_event_f1`, `n_tied` and `events.parquet`, and no trace;
  - `log_stage2_summary` writes `selection.json`, `comparisons.parquet`, `two_by_two.parquet` and `rankings.parquet`, with the `chosen_candidate`, `outcome` and `verdict` tags;
  - `find_stage2_summary` finds a run with the same grid hash and run IDs, and only that.
- [ ] T020 [US4] Implement in `src/mouse_seizure/tracking.py`: `STAGE2_FEATURE`, `log_stage2_summary` and `find_stage2_summary`. Add any helper needed to log a candidate run through `log_cv`, with the extra params, metrics, tags and artifacts of [contracts/run-record.md](contracts/run-record.md).
- [ ] T021 [US4] In `experiments/catboost_stage2.py`:
  - log each candidate run as soon as it is computed, and the summary run at the end;
  - if `find_stage2_summary` finds a matching run, print its results and exit 0, unless `--force` is given;
  - print every run ID.
- [ ] T022 [US4] Extend `experiments/make_search_figures.py` with the stage-2 threshold figure (research R13), drawn between new `<!-- figure:stage2-threshold -->` markers in `docs/search-strategy.html` from the candidate runs' `score_table.parquet`. Keep the placeholder when no summary run exists.
  - Add the stage-2 section shell to the page: how the nested selection works, why the grid is fixed, and a pending-results note.
  - Update the generator's docstring.

**Checkpoint**: every number the search produces is in MLflow, and the page can show it.

---

## Phase 7: Real run and validation

**Purpose**: the real stage-2 run (about 1 h). It needs Phases 1–6.

- [ ] T023 Smoke test on real data. In a scratch MLflow store, run `experiments/catboost_stage2.py` end to end with a monkeypatched 2-onset, 1-value-per-parameter grid. Confirm end-to-end logging, the "already done" path and `--force`.
- [ ] T024 Run `caffeinate -s uv run python experiments/catboost_stage2.py` in the background.
  - Confirm the provisional check passes for all five candidates (SC-002), the run takes under 2 h (SC-003), every comparison has a p-value (SC-005), both settings' headlines appear per candidate (SC-006), edge flags are listed (SC-007), and exactly one chosen pipeline is recorded (SC-008).
  - Rerun it and confirm it recomputes nothing.
- [ ] T025 Leakage check on the real artifacts (SC-001, quickstart step 5), as a scratchpad script (not committed) that calls `src/mouse_seizure/stage2.py`: recompute every fold choice from training-animal rows only, and match the logged choices.
- [ ] T026 Reproducibility (SC-004, quickstart step 6), as a scratchpad script that calls `src/mouse_seizure/stage2.py`: rebuild one candidate's score table, fold choices and nested metrics, and the selection, without logging. Compare them with the logged artifacts.

---

## Phase 8: Polish and cross-cutting concerns

- [ ] T027 [P] Add to `docs/glossary.md` (Principle IX): post-processing setting, candidate, hysteresis (onset and continuation thresholds), nested selection, frozen setting, chosen pipeline.
- [ ] T028 [P] Update `README.md`.
  - Add `catboost_stage2.py` and `catboost_finals.py --configuration` to "Running".
  - Add a short "Stage-2 search" section: the five candidates, the fixed grid, nested selection, the rule, and the headline result.
  - Link `docs/search-strategy.html` and `docs/metrics.html`.
- [ ] T029 Finish the page (FR-022, SC-009).
  - Regenerate the figures.
  - Write the stage-2 results into `docs/search-strategy.html`: each candidate's headlines under both settings, the selection, the 2 × 2 table, the class-weighting comparison and the top-3 outcome, each with its run ID.
  - Update the status in `docs/metrics.html`. Confirm a second generator run leaves the page byte-identical.
- [ ] T030 [P] Record the measured outcomes in `specs/004-catboost-stage2-search/research.md` under "R14. Outcomes":
  - configuration 21's final run;
  - runtime;
  - each candidate's frozen setting and edge flags;
  - the selection with its p-values;
  - the outcome and verdict;
  - the run IDs.
- [ ] T031 Run `ruff check --fix && ruff format` and `uv run pytest` from the repository root. Every check must be clean.
- [ ] T032 Run [quickstart.md](quickstart.md) top to bottom. Report SC-001 to SC-009 and SC-003a as pass or fail with run IDs, then give the owner the git commands (the owner commits).

---

## Dependencies

| phase | tasks | needs |
|---|---|---|
| Setup | T001–T002 | nothing; **must finish before any `src/` edit** |
| Foundational | T003–T008 | T002 (for the `c21` run ID in T003) |
| US1 | T009–T012 | Phase 2 |
| US2 | T013–T015 | T011 (nested results); T015 needs T012 |
| US3 | T016–T018 | T014 (selection); T018 needs T015 |
| US4 | T019–T022 | T007; T021 needs T018; T022 needs T020 |
| Real run | T023–T026 | Phases 1–6; T025 and T026 need T024 |
| Polish | T027–T032 | T029 and T030 need T024 |

Within a phase, a test task comes before its implementation.

## Parallel examples

```bash
# While T002 runs (35 min), nothing under src/ may change. Prepare tests in tests/ only:
Task: "Extend tests/test_events.py"      # T004
Task: "Extend tests/test_tracking.py"    # T006
# After Phase 2:
Task: "Write tests/test_stage2.py (US1)" # T009
Task: "Extend tests/test_tracking.py"    # T019, alongside US1–US3 work
```

Test files may be written while T002 runs, because the fingerprint covers only `src/` and
`experiments/catboost_search.py`.

## Implementation strategy

1. **Fifth candidate first (T001–T002).** It is the only step with an ordering trap.
2. **Foundation, then regressions (T008).** The event-formation change touches every
   earlier feature's path. Prove the default identical before building on it.
3. **MVP = US1.** Honest nested numbers for each candidate: the feature's core, and enough
   to see whether stage 2 fixes the false-alarm doubling.
4. **US2, then US3, then US4.** The choice, the comparisons, then logging and the page.
5. **Real run (Phase 7)**, about 1 h, then polish.

## Notes

- Do not edit `src/mouse_seizure/` or `experiments/catboost_search.py` before T002 is done
  and verified.
- After T003, `catboost_finals.py` refuses to read the stage-1 study. That is expected and
  permanent for this study.
- Do not commit. Give the owner the git commands at checkpoints.
