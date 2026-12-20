---
description: "Task list for 006-unet-stage1-search"
---

# Tasks: U-Net stage-1 search

**Input**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: included (SC-002, SC-005, SC-006 need automated checks; feature 003's search
tests must pass unchanged). Write tests first within each phase.

## Format: `[ID] [P?] [Story] Description`

---

## Phase 1: Setup

- [X] T001 Add `UNET_STAGE1`, `UNET_SPACE`, `BATCH_SIGNAL_S`, `UNET_SEARCH_BASE`, `UNET_UNLOGGED_HOURS` and `UNetParams.receptive_half_n` (+ margin validation) to `src/mouse_seizure/config.py`, per `data-model.md` "U-Net search settings" and "UNetParams (addition)".
- [X] T002 [P] Tests in `tests/test_config.py` (space bounds, budget, base pieces) and `tests/test_unet.py` (receptive bound holds empirically on a small model: perturbing one input sample changes no output beyond `receptive_half_n`; margin validation).

## Phase 2: Foundational — a model-agnostic search (research R1)

- [X] T003 `src/mouse_seizure/search.py`: `SearchDefinition`, `catboost_definition()`, `definition=None` on every public function per contracts/library.md; configurations-table column types from the space (`data-model.md` "Configurations table").
- [X] T004 `src/mouse_seizure/tracking.py`: stage-1 functions take the definition (experiment, feature tag); `log_search_summary(..., extra_metrics=None)`; `unet_hours()`.
- [X] T005 Run `tests/test_search.py` and `tests/test_tracking.py` unchanged: all pass.
- [X] T006 `src/mouse_seizure/unet.py`: `fold_seed` for group folds (single-animal values unchanged); move `run_settings` from `experiments/unet_loao.py` (identical output for `config.UNET`); update the script. Test: `run_settings` hash for `config.UNET` equals feature 005's logged `settings_hash`.

## Phase 3: US1 — the search (P1)

- [X] T007 [P] [US1] `tests/test_unet_search.py`: `to_params` (defaults → v1 recipe on the search base; batch from segment length; widths parsed); `evaluate` on 8 synthetic animals with a tiny base scores all 8 animals, reports running means, never trains on held-out animals (SC-006), prunes when told; a 2-configuration `run_chunk` on synthetic animals is deterministic and resumable.
- [X] T008 [US1] `src/mouse_seizure/unet_search.py`: `definition()`, `to_params`, `evaluate` (research R2, R7).
- [X] T009 [US1] `experiments/unet_search.py` per contracts/cli.md and run-record.md.
- [X] T010 [US1] Smoke: `--limit 1` on a scratch copy of the MLflow and Optuna stores; check timing against research R5.
- [X] T011 [US1] Chunk 1 of the real search (background, ≤ 6 h).

## Phase 4: US2 — finals (P1)

- [X] T012 [US2] `experiments/unet_finals.py` with the budget guard (FR-007a) and `--dry-run`.
- [X] T013 [US2] After the budget is spent: dry run, finals, `check_unet.py leakage/traces` on each, one-fold reproduction (SC-005).

## Phase 5: US3 — traceability (P2)

- [X] T014 [US3] Confirm one configuration run per configuration, the summary metrics (incl. `unet_hours_total`) and the finals' search links in MLflow.

## Phase 6: Polish

- [X] T015 [P] `docs/glossary.md` (batch signal), `README.md` (U-Net search section, commands), `docs/metrics.html` status — results after T013.
- [X] T016 `ruff check --fix && ruff format`; `uv run pytest`.

## Dependencies

T001 → T003–T006 → T007–T009 → T010 → T011. T012 can be written while chunks run. T013
needs the budget spent (3 chunks). T015's results wait for T013.
