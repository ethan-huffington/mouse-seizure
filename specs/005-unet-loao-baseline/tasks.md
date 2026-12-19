---
description: "Task list for 005-unet-loao-baseline"
---

# Tasks: U-Net LOAO baseline

**Input**: Design documents from `specs/005-unet-loao-baseline/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Included. The spec requires automated checks: SC-002 (leakage), SC-003
(reproduction), SC-006 (CatBoost unchanged). The constitution gate requires `uv run
pytest` to pass. Within each story, write the tests first and confirm they fail.

**Organization**: Phase 2 (trace width) blocks everything. US1 and US4 share the logging
script, so US4's checks follow the first real run. Interfaces are in
[contracts/library.md](contracts/library.md); field constraints are cited as
`data-model.md` `Entity.field`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1–US4 from spec.md

---

## Phase 1: Setup

- [X] T001 Add `UNetParams` (frozen dataclass with validation and `as_dict()`), `UNET`, `UNET_EXPERIMENT = "unet-loao"` and `TRACE_BIN_S = 0.1` to `src/mouse_seizure/config.py`, per `data-model.md` `UNetParams.*` (all fields and validation rules).
- [X] T002 [P] Add `UNetParams` validation tests to `tests/test_config.py` (odd kernel, increasing widths, piece divisibility, margin bound, segment divisibility).

---

## Phase 2: Foundational — trace width in event formation (FR-007)

- [X] T003 Add tests to `tests/test_events.py`: `form_events` signature gains `window_s` after `setting` with default `config.WINDOW_S`; `trace_on_grid(..., window_s=2.0)` equals the default call on random traces; with `window_s=0.1`, a trace of one row per grid bin is returned unchanged (including a final row past the grid's end, which is clipped).
- [X] T004 Add `window_s` to `trace_on_grid` and `form_events` in `src/mouse_seizure/events.py` (row width `round(window_s × TRACE_FS)` bins); update the module docstring.
- [X] T005 Add `window_s` to `loao.run` in `src/mouse_seizure/loao.py`, passed to `form_events`; add a test in `tests/test_loao.py` that a spy `fit_fold` with 0.1 s tables and `window_s=0.1` produces events matching the bins.
- [X] T006 SC-006 regression in `experiments/check_unet.py catboost`: load run `b2ed33ac`'s traces, re-form events with the changed `form_events`, re-score per animal, and compare events and per-animal metrics with the logged ones; print PASS/FAIL. Run it.

**Checkpoint**: CatBoost unchanged; the suite passes.

---

## Phase 3: User Story 1 — untuned U-Net LOAO with traces (P1)

**Goal**: an 8-fold LOAO run of the U-Net, logged with its out-of-fold traces.

**Independent test**: a synthetic 8-animal run with a tiny model completes and logs.

### Tests

- [X] T007 [P] [US1] `tests/test_unet.py`: model output length equals input length; a length not divisible by `2 ** len(widths)` raises; parameter count of the default model is 1,944,513.
- [X] T008 [P] [US1] `tests/test_unet.py`: `dice_bce_loss` equals a hand computation on a small tensor; is 0-ish on a perfect confident prediction.
- [X] T009 [P] [US1] `tests/test_unet.py`: `predict_samples` equals one full-length forward pass (to 1e-5) on a synthetic signal with a tiny model in eval mode; lengths not divisible by the piece size are handled.
- [X] T010 [P] [US1] `tests/test_unet.py`: `bin_mean` and `bin_table` per `data-model.md` `Bin table.start_s` and `Bin table.label` (strict majority; partial last bin; row count `ceil(n / 40)`).
- [X] T011 [P] [US1] `tests/test_unet.py`: `SegmentSampler` refuses test-split and too-short recordings; with `positive_fraction=1` every segment overlaps an event; with 0.5 the share is near half over many draws; the same seed gives the same draws.
- [X] T012 [P] [US1] `tests/test_unet.py`: synthetic 8-animal `loao.run` with `make_fit_fold` and a tiny `UNetParams` on CPU: one trace per recording with `ceil(n/40)` rows; every fold's `training_recordings` excludes the evaluation animal (SC-002); two runs with the same seed give identical traces (SC-003); a different seed changes them.

### Implementation

- [X] T013 [US1] `src/mouse_seizure/unet.py`: `ResidualBlock`, `UNet1D`, `dice_bce_loss` (research R4).
- [X] T014 [US1] `src/mouse_seizure/unet.py`: `SegmentSampler` from `Recording.events` (research R4), `train` with one-cycle AdamW and the training record per `data-model.md` `Training record.*`; non-finite loss raises naming the step.
- [X] T015 [US1] `src/mouse_seizure/unet.py`: `predict_samples` (research R3), `bin_mean`, `bin_table` (research R2), `pick_device`.
- [X] T016 [US1] `src/mouse_seizure/unet.py`: `make_fit_fold` per contracts/library.md (fold seed, recording lookup, params and metrics per `data-model.md` `Fold fit`).
- [X] T017 [US1] `src/mouse_seizure/tracking.py`: `find_cv_run(settings_hash)` and `load_per_animal(run_id)`; tests in `tests/test_tracking.py`.
- [X] T018 [US1] `experiments/unet_loao.py` per [contracts/cli.md](contracts/cli.md) and [contracts/run-record.md](contracts/run-record.md) (settings hash skip, `--folds` unlogged, `--force`, per-fold printout).
- [X] T019 [US1] Real run, seed 0: `caffeinate -s uv run python experiments/unet_loao.py --seed 0`. Record the run ID, wall time (SC-001) and per-fold AUPRC against prevalence (SC-004).

**Checkpoint**: seed-0 run logged.

---

## Phase 4: User Story 2 — comparison with CatBoost (P1)

**Goal**: paired comparisons of the U-Net with CatBoost's untuned run and configuration 26.

**Independent test**: the comparison command runs on logged runs and logs a comparison run.

- [X] T020 [P] [US2] Tests in `tests/test_unet.py` for the comparison-table builder: one row per comparison × metric per `data-model.md` `Comparison row.*`; animals matched by ID; mismatched animals raise.
- [X] T021 [US2] `src/mouse_seizure/unet.py`: `compare_per_animal(a, b, metrics) -> pl.DataFrame` using `stage2.paired_test`; `tracking.log_table_run`.
- [X] T022 [US2] `experiments/unet_compare.py` per [contracts/cli.md](contracts/cli.md).

---

## Phase 5: User Story 3 — seed spread (P2)

- [X] T023 [US3] Real run, seed 1: `caffeinate -s uv run python experiments/unet_loao.py --seed 1`.
- [X] T024 [US3] Run `uv run python experiments/unet_compare.py`; record all three blocks.

---

## Phase 6: User Story 4 — traceability and reusable traces (P2)

- [X] T025 [US4] `experiments/check_unet.py leakage RUN` and `traces RUN`: SC-002 (every child's `training_recordings` excludes its evaluation animal and holds no test-split ID), SC-005 (traces of the seed-0 run reload by parent ID, 40 recordings, `ceil(n_samples/40)` rows each, `trace_window_s = 0.1` on the parent). Run it.
- [X] T026 [US4] SC-003: `uv run python experiments/unet_loao.py --seed 0 --folds train_M1 --compare-to <seed-0 run>` reports the trace identical; add `--compare-to` to the script if not present.

---

## Phase 7: Polish

- [X] T027 [P] `docs/glossary.md`: U-Net, training segment, seizure draw, training step, trace bin, receptive field, seed spread.
- [X] T028 [P] `README.md` and `docs/metrics.html`: the U-Net baseline's status and headline numbers, with run IDs.
- [X] T029 `ruff check --fix && ruff format`; `uv run pytest`; mark tasks done.

---

## Dependencies

- Phase 1 → Phase 2 → Phase 3. T019 needs T013–T018.
- US2 (T020–T022) can be written while T019 runs; T022 runs after T019.
- US3 needs T019 and T022. US4 checks need T019.

## Implementation strategy

MVP is US1: the seed-0 run with its traces. Write US2's comparison code while the seed-0
run trains, then run seed 1 while writing the docs.
