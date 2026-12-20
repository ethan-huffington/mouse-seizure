# Implementation Plan: U-Net stage-1 search

**Branch**: `main` (spec directory `006-unet-stage1-search`; no feature branch) | **Date**: 2026-12-19 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/006-unet-stage1-search/spec.md`

## Summary

Feature 003's search, run on the U-Net. Optuna proposes U-Net recipes (widths, kernel,
steps, learning rate, Dice/cross-entropy balance, seizure-draw share, segment length);
each is scored by mean per-animal AUPRC on 0.1 s bins over feature 003's 4 fixed pairs of
held-out animals, with median pruning after 2 folds. The search stops at 40 configurations
or 14 h, in chunks of at most 6 h. The top 3 then run under full 8-fold LOAO through
feature 005's path, producing traces for the U-Net's stage-2 search.

`search.py` becomes model-agnostic through a `SearchDefinition` (research R1); CatBoost's
definition is the default, so feature 003's behaviour and tests are unchanged.

## Technical Context

**Language/Version**: Python 3.13 (uv, `src/` layout).

**Primary Dependencies**: present: torch 2.14.0 (MPS), optuna, mlflow, polars, numpy,
scikit-learn. Nothing to add.

**Storage**: Optuna SQLite `artifacts/optuna/unet-stage1.db` (gitignored); MLflow experiment
`unet-stage1` for the search run, configuration runs and finals.

**Testing**: pytest; the search machinery's existing tests unchanged; new tests run a tiny
U-Net search on synthetic animals on the CPU.

**Target Platform**: Apple M4, PyTorch MPS.

**Project Type**: `src/mouse_seizure/` library, `experiments/` drivers.

**Performance Goals**: about 35 min per complete configuration, 18 per pruned (research
R5); search ≤ 14 h; U-Net total ≤ 24 h (SC-009).

**Constraints**: same-seed reproducibility per configuration and per final (MPS measured
deterministic in feature 005); no held-out animal or test-split recording in training
(SC-006).

**Scale/Scope**: up to 40 configurations × 4 folds; 3 finals × 8 folds.

## Constitution Check

*GATE: checked before Phase 0 and after Phase 1, against constitution 1.0.1. Result:
**PASS**.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Animal is the unit | Folds hold out animals; the score is a mean of per-animal AUPRCs. | PASS |
| II. One dev loop, one final eval | Search folds are animal-grouped (coarser folds allowed for searches); finals are full 8-fold LOAO, labelled selected maxima. No test-split recording. | PASS |
| III. Separate searches | Stage 1 ranks by threshold-free AUPRC; the finals' traces feed a separate stage 2. | PASS |
| IV. Rodent-scale scoring | Finals use the unchanged scoring and provisional event formation. | PASS |
| V. One job per metric | AUPRC is the stage-1 objective only, as in feature 003. | PASS |
| VI. Data facts | Same prepared recordings and bins. | PASS |
| VII. Libraries; small codebase | Optuna; the search module is generalised, not copied. | PASS |
| VIII. Claims no stronger than the data | Finals are selected maxima; the untuned recipe is the first configuration, so the gain from tuning is a number; seed spread from feature 005 (about 0.005 in AUPRC) is the noise floor for reading score gaps. | PASS |
| IX. One vocabulary | Configuration, search space, pruning already in the glossary; new: batch signal. | PASS |
| U-Net compute budget | 24 h total, chunks ≤ 8 h (here ≤ 6 h); tracked and enforced before the finals (FR-007a). | PASS |

**Post-design re-check**: unchanged.

## Project Structure

### Documentation (this feature)

```text
specs/006-unet-stage1-search/
├── plan.md
├── research.md          # R1–R7
├── data-model.md
├── quickstart.md
├── contracts/{library.md, cli.md, run-record.md}
├── checklists/requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── config.py        # + UNET_STAGE1, UNET_SPACE, UNET_SEARCH_BASE, BATCH_SIGNAL_S, UNET_UNLOGGED_HOURS; UNetParams.receptive_half_n
├── search.py        # CHANGED: SearchDefinition; every function takes definition=None (CatBoost)
├── unet_search.py   # NEW: the U-Net definition, settings → UNetParams, evaluate over group folds
├── unet.py          # CHANGED: fold_seed for group folds; run_settings moved here
└── tracking.py      # CHANGED: stage-1 functions take the definition; unet_hours()

experiments/
├── unet_search.py   # NEW: one chunk of the U-Net search
├── unet_finals.py   # NEW: top-3 full LOAO runs, with the budget guard
└── unet_loao.py     # CHANGED: uses unet.run_settings

tests/
├── test_search.py       # unchanged behaviour (CatBoost default)
├── test_unet_search.py  # NEW
├── test_unet.py         # + receptive bound, group-fold seed
└── test_config.py       # + space and budget
```

**Structure Decision**: one new module, `unet_search.py`, parallel to `catboost_model.py`'s
role in feature 003's search: it supplies what is model-specific. Everything generic stays
in `search.py`.

## Complexity Tracking

No violations.
