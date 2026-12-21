# Tasks: Test-split evaluation

**Input**: design documents in `specs/008-test-split-evaluation/`.
**Tests**: included. The safeguards (SC-002, SC-003) can only be shown in tests before
the real run, and the rehearsal (SC-001) must pass before the split is opened.

## Phase 1: Setup

- [X] T001 Add `FINAL` params to `src/mouse_seizure/config.py`: experiment `test-split`,
  rehearsal fold `train_M1`, chosen-model seeds `(0, 1, 2)`, the recipe source and
  stage-2 runs, the benchmark and v1 test numbers (data-model.md Recipe.source_run_id,
  Recipe.stage2_run_id, Recipe.seeds; Definition.benchmark, Definition.v1_test).

## Phase 2: Foundational (blocks every story)

- [X] T002 `unet.fold_seed` for a fold with no held-out animal, in
  `src/mouse_seizure/unet.py` (research R1; contracts/library.md).
- [X] T003 In `src/mouse_seizure/final.py`, add `FinalFold`, `Recipe` and the
  `refit`/`predict`/`score`/`test_metrics` path (research R1, R5; data-model.md FinalFold,
  Recipe.params, Recipe.window_s, Test result).
- [X] T004 [P] Tests in `tests/test_final.py`:
  - `FinalFold` is accepted by `screen_fold`;
  - the final seed rule, with development seeds unchanged;
  - `score` on a synthetic recording equals `animal_metrics`;
  - `test_metrics` has no burden columns.

**Checkpoint**: the shared path works on synthetic data.

## Phase 3: US3, the rehearsal (P1)

- [X] T005 [US3] `final.rehearse` in `src/mouse_seizure/final.py`. It refuses test-split
  recordings, compares traces bit for bit and metrics exactly (AUPRC within 1e-6), and
  uses the fold choice from `fold_choices.parquet` (research R4; data-model.md Rehearsal
  result).
- [X] T006 [US3] Add the `rehearse` command to `experiments/final_evaluation.py`
  (contracts/cli.md).
- [X] T007 [US3] Run the rehearsal for all 4 recipes and record the timings in
  research R8 (SC-001).

**Checkpoint**: the 4 recipes reproduce development exactly.

## Phase 4: US2, the pre-registration and safeguards (P1)

- [X] T008 [US2] In `src/mouse_seizure/final.py`, add `definition`, `with_hash`,
  `verify_hash`, `write_preregistration`, `check_preregistration` (with git tracked and
  unchanged checks) and `completed_run` (research R2, R3; data-model.md Definition.hash,
  Definition.code_hash, Pipeline.setting_source).
- [X] T009 [P] [US2] Tests in `tests/test_final.py`:
  - the definition is deterministic;
  - changing any one value (a setting, a seed, a scoring parameter, the cache key, a
    recording, the code) yields a listed difference;
  - an untracked or modified file is refused;
  - a broken hash is refused;
  - a `complete = true` run is refused.

  These show SC-003 and SC-002.
- [X] T010 [US2] Add the `preregister` command to `experiments/final_evaluation.py`.
  Write `specs/008-test-split-evaluation/preregistration.json` (contracts/cli.md).

**Checkpoint**: stop here. The owner confirms the pre-registration (pipelines, seeds,
compute accounting) and commits the code and the file.

## Phase 5: US1 + US4, the test run (P1, P2)

- [X] T011 [US4] `compare` and `seed_spread`, plus development tables, in
  `src/mouse_seizure/final.py` (research R6, R7; data-model.md Comparison row).
- [X] T012 [P] [US4] Tests: comparisons drop animals with undefined values and record
  them, include no AUPRC in `family` or `postprocessing`, and are labelled reporting only.
  Add a seed-spread table check (`tests/test_final.py`).
- [X] T013 [US1] Add the `run` and `show` commands to `experiments/final_evaluation.py`.
  `run` follows the refusal order before anything is read; then it does attempt
  bookkeeping, 8 refits with model files, test traces and 10 pipeline evaluations, logs to
  `test-split`, and prints the results (research R3; contracts/run-record.md).
- [X] T014 [P] [US1] An end-to-end test of `run`'s core on synthetic recordings with a
  stub fitter, in `tests/test_final.py`. It checks run-record artifacts, no burden
  metrics, and that a second call refuses.
- [X] T015 [US1] After the owner's confirmation, run
  `caffeinate -s uv run python experiments/final_evaluation.py run` once. Then rerun it
  to show the refusal (SC-002, SC-004, SC-007).

## Phase 6: US5 and polish (P2)

- [X] T016 [US5] Add a README test-split section, with results, run IDs, comparisons
  labelled reporting only, the benchmark citation, v1's result and the re-evaluation
  statement. Add the `final_evaluation.py` commands. Update the status line in
  `docs/metrics.html` (SC-005, SC-008).
- [X] T017 MLflow check: every README number is in `test-split`, no burden metrics are
  logged, and the pre-registration hash on the run equals the committed file.
- [X] T018 Run `ruff check --fix && ruff format` and `uv run pytest`.

## Dependencies

- T001 → T002, T003 → T004.
- T003 → T005 → T006 → T007.
- T003 → T008 → T009, T010.
- T007, T010 → owner checkpoint → T015.
- T011 → T012; T011, T013 → T014 → T015 → T016, T017.

## Parallel opportunities

- T004, T009, T012 and T014 are test tasks. They can be written beside their
  implementation tasks, but they share `tests/test_final.py`, so edit them in sequence.
- T007, the rehearsal (about 1 h), runs in the background while T008–T014 are written.

## Implementation strategy

- **Build first:** everything up to and including T014. Only T015 opens the split, and it
  waits for the owner.
- **MVP:** US3 plus US2, the rehearsal plus the pre-registration. These prove the run is
  safe before it exists.
