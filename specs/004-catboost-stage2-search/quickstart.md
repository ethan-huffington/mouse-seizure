# Quickstart: validating the CatBoost stage-2 search

Run from the repository root. Long runs use `caffeinate -s`, which also prevents system
sleep (003 research R14).

## Prerequisites

- Features 001–003 done: the prepared cache, the stage-1 study
  `artifacts/optuna/catboost-stage1.db`, and the final runs `5620feb8…`, `13c71b62…`,
  `31821f0a…` and `b2ed33ac…` in the MLflow store.
- Working tree: no change under `src/mouse_seizure/` yet (step 1 needs it).

## 1. Configuration 21's final run (FR-001a), before any `src/` change

```bash
caffeinate -s uv run python experiments/catboost_finals.py --configuration 21
```

Expected:
- One final run, about 35 min, labelled a selected maximum. It has role `added` and
  `auprc_rank = 16`.
- AUPRC above prevalence in all 8 folds (SC-003a).
- Rerunning skips it.

Then fill in its run ID as `c21` in `config.CANDIDATES`.

## 2. Tests and lint

```bash
uv run pytest
ruff check --fix && ruff format
```

Expected: everything passes. The new tests cover:

| check | what it asserts |
|---|---|
| provisional identity | `form_events` with no setting, and with `PROVISIONAL`, return feature 001's events |
| hysteresis | a run is kept only if it reaches the onset threshold; equal thresholds act as one; run-length equals labelling |
| smoothing | width 0 is the identity; a lone spike shorter than half the width is removed |
| setting validation | continuation above onset, or negative durations, are rejected |
| grid | 12,720 settings, fixed order, contains `PROVISIONAL`, rebuilt identically from its definition |
| score table | event F1 is 0 when nothing is predicted; counts sum over recordings |
| nesting | a fold's choice is unchanged when the evaluation animal's rows are altered |
| tie-break | the lowest index wins, and the tie count is recorded |
| selection rule | the reference stays unless a candidate is higher with p < 0.05; with several, the highest mean |
| outcome | the three top-3 outcomes map as in research R9 |
| paired test | p = 1.0 when all differences are zero; p = 0.0078 when all 8 agree |
| logging | `log_cv` without traces logs no `trace.parquet`; the summary run holds its artifacts |

## 3. Regressions

The default event formation must be unchanged.

```bash
caffeinate -s uv run python experiments/skeleton_loao.py    # identical to 12fedec2
caffeinate -s uv run python experiments/catboost_loao.py    # identical to b2ed33ac
```

Compare the parent metrics, the parent params and the `load_traces` probabilities, as in
003 T010.

## 4. The stage-2 search (US1–US3)

```bash
caffeinate -s uv run python experiments/catboost_stage2.py
```

Expected:
- About 3 h when every score table is built (SC-003: under 4 h). When the score tables of
  an earlier run of the same grid exist, they are reused and checked, and the run takes
  a few minutes (research R4b).
- The provisional check passes for all five candidates (SC-002).
- Five candidate runs and one summary run, with the run IDs printed.
- The selection, the top-3 outcome, the 2 × 2 table and the two effects. Every comparison
  carries a p-value (SC-005); those with p ≥ 0.05 are labelled inside the noise.
- Each candidate shows its headlines under the provisional and the nested settings
  (SC-006). Edge flags and bound flags are listed (SC-007); every chosen setting bridges
  at most 2 s (FR-004b).
- Exactly one chosen pipeline and frozen setting (SC-008).

Rerunning prints the existing summary and recomputes nothing.

## 5. Leakage check (SC-001)

The nesting test in step 2 covers the logic. On the real run, reload one candidate's
`score_table.parquet` and `fold_choices.parquet`. Then, for every fold, recompute the
choice from the training animals' rows only, among the settings within the bridge cap,
and confirm it matches the logged one.

## 6. Reproducibility (SC-004)

In a short `uv run python -c` script, rebuild one candidate's score table, fold choices,
nested per-animal metrics and the selection, without logging. Compare them with the
logged artifacts: they must be identical.

## 7. Explanatory page (FR-022, SC-009)

```bash
uv run python experiments/make_search_figures.py
open docs/search-strategy.html
```

Expected:
- The two existing figures are unchanged.
- The stage-2 threshold figure is present.
- The stage-2 section cites the summary run and each candidate run by ID.
- Rerunning the generator leaves the page byte-identical.
