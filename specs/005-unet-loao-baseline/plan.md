# Implementation Plan: U-Net LOAO baseline

**Branch**: `main` (spec directory `005-unet-loao-baseline`; no feature branch) | **Date**: 2026-12-19 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/005-unet-loao-baseline/spec.md`

## Summary

This feature adds the second model family the constitution names: a dense 1-D residual
U-Net, trained on the 400 Hz signal with v1's recipe as fixed defaults.

- **Training.** In each of the 8 LOAO folds, the U-Net is trained for 2,500 steps on 20 s
  segments from the 7 training animals, half drawn to contain an annotated event. No early
  stopping, no tuning.
- **Trace.** The per-sample probabilities of each held-out recording are averaged into
  0.1 s bins, one row per bin, in the existing trace layout.
- **Event formation.** The only shared-code change: `trace_on_grid`, `form_events` and
  `loao.run` learn how wide each trace row is (`window_s`, default 2 s). With 0.1 s rows the
  grid step is the identity, so smoothing, hysteresis, merging and the minimum duration are
  applied unchanged. CatBoost's calls are untouched.
- **Scoring and logging.** Feature 002's LOAO loop, scoring and MLflow layout, with a new
  experiment `unet-loao`. Each run logs `trace_window_s = 0.1`, so stage 2 can read the
  traces correctly later.
- **Comparisons.** A second command compares the U-Net with CatBoost's untuned run and its
  chosen stage-1 configuration (26), and seed 1 with seed 0, by paired Wilcoxon tests on
  the logged per-animal metrics.

## Technical Context

**Language/Version**: Python 3.13 (uv, `src/` layout).

**Primary Dependencies**: all present. torch 2.14.0 (MPS backend), numpy, polars, mlflow,
scipy, timescoring. Nothing to add.

**Storage**:
- Reads the prepared-recording cache (`data/interim/prepared`, memory-mapped signal and
  mask). No new cache.
- MLflow: the existing SQLite store, new experiment `unet-loao`. No weights are stored
  (FR-015).

**Testing**: pytest on synthetic signals with a tiny model on the CPU. Real-data checks
(leakage, one-fold reproduction, 002 regression) run as scripts, as in features 003–004.

**Target Platform**: Apple M4 laptop, PyTorch MPS for training and prediction, CPU for
tests.

**Project Type**: the `src/mouse_seizure/` library, driven by scripts in `experiments/`.

**Performance Goals** (SC-001): measured 130 ms per training step on the GPU, so about
5.4 min per fold and 45 min per 8-fold run, plus prediction (under 1 s per hour of
signal, about 2 min per run). Budget 90 min per run, 3 h for both seeds; well within the
constitution's 24 h U-Net budget.

**Constraints**:
- Same seed, same results (SC-003). Measured: identical outputs from two same-seed runs on
  the GPU.
- Nothing from the evaluation animal or the test split reaches training (SC-002).
- CatBoost's logged numbers must not change (SC-006).

**Scale/Scope**: 40 training recordings (962 h), 8 folds, 2 seeds, 1.94 M parameters,
about 34.6 M trace rows per run (one per 0.1 s).

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1, against constitution 1.0.1.
Result: **PASS**.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Animal is the unit | Folds by animal; metrics pooled per animal; comparisons are paired over the 8 animals. | PASS |
| II. One dev loop, one final eval | Training sees only the fold's 7 training animals (logged and checked, SC-002). No test-split recording is opened. Nothing is tuned: v1's recipe is fixed in `config.UNET` before any run. | PASS |
| III. Separate searches | Out-of-fold traces for all 40 recordings are logged and loadable by parent run ID, with their bin width, ready for the U-Net stage-2 search. | PASS (enabling) |
| IV. Rodent-scale scoring | `scoring` and `config.SCORING` reused unchanged; event formation unchanged at the provisional setting. | PASS |
| V. One job per metric | Same metric table and `metric_jobs.json`. AUPRC on 0.1 s bins is not comparable with AUPRC on 2 s windows and is reported as a within-model diagnostic only (FR-012). | PASS |
| VI. Data facts | Same prepared recordings; bins follow the samples exactly (R2). | PASS |
| VII. Libraries; small codebase | PyTorch for the network and optimiser. One new module (`unet.py`). Event formation gains one argument instead of a second code path. | PASS |
| VIII. Claims no stronger than the data | Two seeds measure training noise before any model comparison is read. Every comparison carries its p-value and the n = 8 animals. v1's recipe was tuned on these animals in v1, so the "untuned" U-Net is mildly optimistic, as 002's candidate features were; results say so. | PASS with note |
| IX. One vocabulary | New terms (U-Net, segment, seizure draw, training step, trace bin, receptive field, seed spread) go into `docs/glossary.md`. | PASS |
| Workflow gates | pytest and ruff; numbers in MLflow; CatBoost regression (SC-006) on run `b2ed33ac`. | Planned |

**Post-design re-check**: unchanged. The contracts add no scoring parameter. `window_s` has
a default equal to the old constant, and the regression check covers it.

## Project Structure

### Documentation (this feature)

```text
specs/005-unet-loao-baseline/
├── plan.md
├── research.md          # R1–R10
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── cli.md
│   ├── library.md
│   └── run-record.md
├── checklists/requirements.md
└── tasks.md             # /speckit-tasks
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── config.py      # + UNetParams / UNET, UNET_EXPERIMENT, TRACE_BIN_S
├── unet.py        # NEW: model, loss, segment sampler, training, piecewise prediction, binning, fit_fold
├── events.py      # CHANGED: window_s argument on trace_on_grid and form_events
├── loao.py        # CHANGED: window_s argument on run, passed to form_events
├── tracking.py    # CHANGED: find_cv_run(settings_hash), load_per_animal(run_id)
└── (everything else unchanged)

experiments/
├── unet_loao.py      # NEW: one seeded LOAO run, logged (US1, US3, US4)
└── unet_compare.py   # NEW: paired comparisons from logged runs (US2, US3)

tests/
├── test_unet.py      # NEW: shapes, loss, sampler, seams, binning, determinism, fit_fold leakage
├── test_events.py    # CHANGED: window_s default equals old output; 0.1 s rows map one-to-one
└── test_loao.py      # CHANGED: window_s reaches form_events
```

**Structure Decision**: one new module, as `catboost_model.py` was for the feature model.
`unet.py` holds everything the U-Net needs, from network to `fit_fold`, because none of it
is shared. The only shared-code change is the trace width, so both families keep one event
formation and one scoring path.

## Complexity Tracking

No violations.
