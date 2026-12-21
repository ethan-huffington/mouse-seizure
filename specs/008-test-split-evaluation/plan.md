# Implementation Plan: Test-split evaluation

**Branch**: `main` (spec directory `008-test-split-evaluation`; no feature branch) | **Date**: 2026-12-21 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/008-test-split-evaluation/spec.md`

## Summary

One library module, `src/mouse_seizure/final.py`, and one driver,
`experiments/final_evaluation.py`, with four commands:

- `preregister` writes the frozen definition to `specs/008-test-split-evaluation/preregistration.json`.
  The definition is rebuilt from the logged development runs and carries a content hash
  (research R2).
- `rehearse` runs the evaluation path on training fold `train_M1` for each of the 4 model
  recipes. It must reproduce the logged out-of-fold trace and the nested and provisional
  per-animal results exactly. It reads no test-split data (research R4).
- `run` evaluates the test split once (research R3). It refuses unless:
  - the pre-registration is committed and unchanged;
  - it matches the live definition, code hash included;
  - no completed evaluation exists.

  It then refits 8 models on all 8 training animals (research R1), predicts the 10 test
  recordings, scores 10 pipeline evaluations, and logs everything.
- `show` prints the completed result.

Refits reuse the existing fold fitters through a `FinalFold` that holds out no animal.
Event formation, scoring and the paired test are the ones used in development.

## Technical Context

**Language/Version**: Python 3.13 (uv, `src/` layout).

**Primary Dependencies**: present: catboost, torch (MPS), polars, numpy, scipy, mlflow,
timescoring. Nothing to add.

**Storage**: MLflow experiment `test-split` (new). It holds:
- one attempt/summary parent run;
- one child run per refit model, with its model file and test traces;
- one child run per pipeline evaluation.

The pre-registration file is in the spec directory and is committed by the owner.

**Testing**: pytest. New `tests/test_final.py` covers:
- definition building and hashing;
- refusal on every safeguard;
- the final seed rule;
- burden columns removed;
- comparisons with undefined values;
- the end-to-end path on synthetic recordings, with a stub model.

**Target Platform**: Apple M4 (CatBoost on CPU, U-Net on MPS).

**Project Type**: `src/mouse_seizure/` library, `experiments/` driver.

**Performance Goals**: rehearsal about 1 h; test run under 3 h (SC-007). Estimates are in
research R8.

**Constraints**:
- The test split is read only by `run`, and only after every safeguard passes.
- Nothing chosen from test results.
- No burden or count error on the test split.

**Scale/Scope**:
- 8 refits: CatBoost c26 × 3 seeds, CatBoost untuned × 1, U-Net c27 × 3, U-Net untuned × 1;
- 10 test animals (one recording each, 61.5 h);
- 10 pipeline evaluations: 6 at seed 0, plus seeds 1 and 2 of the chosen models.

## Constitution Check

*GATE: checked before Phase 0 and after Phase 1, against constitution 1.0.1. Result:
**PASS**.*

| Principle | How this plan complies | Status |
|---|---|---|
| I. Animal is the unit | Test results per test animal (n = 10); paired tests across test animals; split-prefixed IDs. | PASS |
| II. One dev loop, one final eval | Every choice comes from features 002–007. Pre-registration is committed before the run. The run refuses a second completion. Development numbers are labelled selected maxima. The README states the re-evaluation of v1's split. | PASS |
| III. Separate searches | No search. Frozen stage-1 recipes and stage-2 settings are applied unchanged. | PASS |
| IV. Rodent-scale scoring | Same `config.SCORING`; its values are in the pre-registration. | PASS |
| V. One job per metric | Headlines are sensitivity and FA/h. Sample-level metrics are compared with the benchmark. κ is labelled one annotator. AUPRC and event precision are diagnostics; AUPRC is compared within a family only. | PASS |
| VI. Data facts | Same prepared recordings. The trailing truncated test event is dropped at preparation. No burden on the test split. | PASS |
| VII. Libraries; small codebase | Reuses fit_fold, form_events, scoring and paired_test. One new module, one driver. | PASS |
| VIII. Claims no stronger than the data | Paired signed-rank across 10 animals for every comparison, p reported. "Noise" where p ≥ 0.05. Development against test is not tested as paired. No cause asserted for any shift. | PASS |
| IX. One vocabulary | "Test split", "test animal", "pipeline", "frozen" used as the glossary defines them. Final pages are deferred to a later feature. | PASS |
| U-Net compute budget | The refits are evaluation, not search (about 1.5 h of U-Net time with the rehearsal). They are logged and reported beside the 24 h; the owner confirms before the run (research R8). | PASS (owner to confirm) |

**Post-design re-check**: unchanged.

## Project Structure

### Documentation (this feature)

```text
specs/008-test-split-evaluation/
├── plan.md
├── research.md            # R1–R9
├── data-model.md
├── quickstart.md
├── preregistration.json   # written by `preregister`; committed by the owner before `run`
├── contracts/{library.md, cli.md, run-record.md}
├── checklists/requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── final.py        # NEW: definition, pre-registration, refit, evaluate, comparisons, rehearsal
├── unet.py         # CHANGED: fold_seed handles a fold with no held-out animal
└── config.py       # CHANGED: FINAL params (experiment, rehearsal fold, seeds, benchmark)

experiments/
└── final_evaluation.py   # NEW: preregister | rehearse | run | show

tests/
└── test_final.py         # NEW
```

**Structure Decision**: a new module rather than an extension of `loao.py`. `loao.run`
refuses test-split recordings by design, and that guard stays.

## Complexity Tracking

No violations.
