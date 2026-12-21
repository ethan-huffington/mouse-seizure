# Data model: U-Net stage-2 search

Feature 004's data model (`specs/004-catboost-stage2-search/data-model.md`) applies
unchanged to the setting grid, score table, fold choice, frozen setting, selection,
comparison and 2 × 2 table. This file lists only what is new or changed.

## Candidate (changed)

| Field | Type | Notes |
|---|---|---|
| name | str | `c27`, `c6`, `c18`, `untuned` for the U-Net |
| run_id | str | 32-hex 8-fold LOAO parent run holding the traces |
| configuration | int \| None | None for the untuned run |
| search_auprc | float | 006 search score; untuned: 006's configuration 0 (0.7741) |
| auprc_rank | int \| None | rank among 006's 18 completed configurations |
| class_weights | str | `"n/a"` for the U-Net |
| model | `"catboost"` \| `"unet"` | **new**, default `"catboost"`; decides the fallback width |

U-Net candidates (`config.UNET_CANDIDATES`), in this order:

| name | run | configuration | search AUPRC | rank |
|---|---|---|---|---|
| c27 | `eb9be498261b4180b8c3b707b46a39d7` | 27 | 0.8697 | 1 |
| c6 | `21141b73326d4623b489776e0bf345b6` | 6 | 0.8693 | 2 |
| c18 | `8dd383f82d6149a29d11bb550fa31e6a` | 18 | 0.8312 | 3 |
| untuned | `ff8b2e5409c64218b0f61e025f4722ef` | None | 0.7741 | None |

**Trace width** (`candidate_window_s`): the run's `trace_window_s` param; else 2.0 if
`model == "catboost"`; else refused.

## Stage2Definition (new)

| Field | Type | CatBoost | U-Net |
|---|---|---|---|
| params | Stage2Params | `config.STAGE2` | `config.UNET_STAGE2` (experiment `unet-stage2`, reference `c27`; grid and cap identical) |
| candidates | tuple[Candidate, ...] | `config.CANDIDATES` | `config.UNET_CANDIDATES` |
| feature | str | `004-catboost-stage2-search` | `007-unet-stage2-search` |
| contrasts | tuple[(label, a, b), ...] | `(("class_weights", "c26", "c21"),)` | `()` |
| cross_model | str \| None | None | `config.CATBOOST_STAGE2_SUMMARY` (`57893aad8b034010b75610bd9bc8b35b`) |

Validation: the reference and every contrast side name a candidate; exactly one candidate
has `configuration is None`; the tuned candidates' `auprc_rank`s are distinct.

## Cross-model row (new)

One row per metric. Metrics: the five `REPORTED` plus event precision, sample F1, sample
precision, sample recall and Cohen's κ.

| Field | Type |
|---|---|
| comparison | `"family:nested"` |
| metric | str |
| a | e.g. `"unet:c27/nested"` |
| b | `"catboost:c26/nested"` |
| mean_a, mean_b, mean_diff | float |
| n_nonzero | int |
| statistic, p | float |
| inside_noise | bool (p ≥ alpha) |
| reporting_only | bool, always true |
