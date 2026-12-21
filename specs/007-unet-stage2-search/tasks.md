# Tasks: U-Net stage-2 search

**Input**: design documents in `specs/007-unet-stage2-search/`.
**Tests**: included. The spec requires exact reproduction (SC-002, SC-003, SC-005), and
feature 004's stage-2 tests must pass unchanged.

## Phase 1: Setup

- [X] T001 Add `Candidate.model` (default `"catboost"`), `UNET_STAGE2`, `UNET_CANDIDATES`
  and `CATBOOST_STAGE2_SUMMARY` to `src/mouse_seizure/config.py` (data-model.md
  Candidate.model; Stage2Definition.params, .candidates, .cross_model).

## Phase 2: Foundational (blocks every story)

- [X] T002 Trace width in `src/mouse_seizure/stage2.py`: add `candidate_window_s`, plus
  `window_s` on `score_table` and `nested_result` (research R1; data-model.md trace
  width).
- [X] T003 `Stage2Definition`, `catboost_definition()`, `unet_definition()` and
  `rule_text()` in `src/mouse_seizure/stage2.py`. Also make `select_pipeline` and
  `comparisons` take the rule and contrasts, and move in `rankings_table` (research R2;
  data-model.md Stage2Definition.contrasts, .feature).
- [X] T004 [P] Parametrise the stage-2 helpers in `src/mouse_seizure/tracking.py` by
  experiment and feature, and add `extra_tables` (contracts/library.md tracking).
- [X] T005 Move the driver into `src/mouse_seizure/stage2_cli.py` as
  `main(definition, argv)` and make `experiments/catboost_stage2.py` a wrapper around it
  (research R3).
- [X] T006 [P] Tests in `tests/test_stage2.py`:
  - width: 0.1 s rows give the same grid as 2 s rows filled per bin;
  - `candidate_window_s` fallback and refusal;
  - CatBoost `rule_text` equals `RULE`;
  - the U-Net comparisons have no `class_weights` rows;
  - `rankings_table` columns;
  - `cross_model` rows, no AUPRC.

  Add tracking lookups by experiment in `tests/test_tracking.py`.
- [X] T007 `experiments/check_stage2.py catboost` (research R6). Run it to show SC-003.

**Checkpoint**: CatBoost reproduces exactly, and the full test suite passes.

## Phase 3: US1 + US2, U-Net candidates and the chosen pipeline (P1)

- [X] T008 [US1] Add `experiments/unet_stage2.py` (contracts/cli.md). It logs
  `trace_window_s` and `model` on each candidate run (contracts/run-record.md).
- [X] T009 [US1] Add `load_family_nested` and `cross_model` to
  `src/mouse_seizure/stage2.py`. Wire the cross-model step into `stage2_cli` for
  definitions with `cross_model` (research R4; data-model.md Cross-model row).
- [X] T010 [US1][US2] Run `caffeinate -s uv run python experiments/unet_stage2.py`, about
  2 h. Record the summary run ID.
- [X] T011 [US2] Run `experiments/check_stage2.py nested <SUMMARY>` (SC-001), and rerun
  the script to confirm "already done".

## Phase 4: US3 + US4, comparisons, traceability, explanation (P2)

- [X] T012 [US4] Add the `unet-stage2-threshold` figure in
  `experiments/make_search_figures.py`, and the U-Net stage-2 section in
  `docs/search-strategy.html` (research R7). Regenerate, and confirm the page is
  unchanged on a second run (SC-010).
- [X] T013 [US3] Add a "U-Net stage-2 search" section to `README.md`: results with run
  IDs, the 2 × 2 table, the top-3 outcome, and the cross-model table labelled as
  reporting only. Add the commands too, and update the `docs/metrics.html` status line.
- [X] T014 [US4] Check MLflow: 4 candidate runs plus the summary; `source_run_id`,
  `trace_window_s` and `compare_summary_run_id` present; hashes equal CatBoost's.

## Phase 5: Polish

- [X] T015 `ruff check --fix && ruff format`; `uv run pytest`.

## Dependencies

T001 → T002–T004 → T005 → T006–T007 → T008–T009 → T010 → T011–T014 → T015. T012 and T013
can be drafted while T010 runs.
