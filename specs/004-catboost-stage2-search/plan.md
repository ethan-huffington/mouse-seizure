# Implementation Plan: CatBoost stage-2 search

**Branch**: `main` (spec directory `004-catboost-stage2-search`; no feature branch) | **Date**: 2026-12-18 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/004-catboost-stage2-search/spec.md`

## Summary

This feature tunes post-processing on saved traces, nested inside 8-fold LOAO, for five
CatBoost candidates. It then chooses one pipeline by a rule fixed in advance.

- **Fifth candidate first.** Configuration 21, the best tuned unweighted model, gets a
  full 8-fold LOAO run through `catboost_finals.py --configuration 21`. This must run
  before any `src/` change, or the stage-1 search refuses to be read (R11).
- **Event formation.** `events.form_events` gains a `PostProcessing` setting: median
  smoothing, hysteresis with run-length logic, then the existing merge and minimum
  duration. Its default is the provisional setting and reproduces feature 001's output
  exactly (R1–R3).
- **Grid.** 12,720 settings: 16 onset thresholds from 0.10 to 0.99, 4 continuation
  drops, 5 smoothing widths, 6 merge gaps and 8 minimum durations (R4). Widened on
  2026-12-18 from the first grid of 2,820 settings, whose edges every fold hit (R4a).
- **Scoring.** Each setting is scored once per animal on each candidate's traces, giving
  a score table. Nested selection reuses the table for every fold, with the lowest-index
  tie-break. That takes about 3 h in total (R5–R7). A fold may choose only settings that
  bridge gaps of at most 2 s (R4b, amended 2026-12-19); the score tables are unchanged
  and reused.
- **Choice and comparisons.**
  - Configuration 26 goes forward unless another candidate is better with paired
    signed-rank p < 0.05.
  - The comparisons cover the post-processing effect, the model effect, class weighting
    and the 2 × 2 table, each with its p-value, on the headlines, event F1 and the
    seizure-count error (R8–R10, R4b).
- **Tracking and page.**
  - A new MLflow experiment, `catboost-stage2`: one `log_cv`-layout run per candidate,
    without traces, plus one summary run (R12).
  - A stage-2 section and a threshold figure for the explainer page (R13).

## Technical Context

**Language/Version**: Python 3.13 (uv, `src/` layout).

**Primary Dependencies**: all present, nothing to add. numpy, scipy 1.18 (median filter,
signed-rank test), polars, timescoring, mlflow. CatBoost and Optuna are used only by
configuration 21's final run, through feature 003's code.

**Storage**:
- MLflow: the existing SQLite store, with a new experiment `catboost-stage2`. The
  candidates' traces are read from `catboost-features` (run `b2ed33ac…`) and
  `catboost-stage1`.
- The stage-1 Optuna study is read once, by configuration 21's final run.

**Testing**: pytest on synthetic traces. The tests cover:
- the provisional setting reproduces feature 001's events;
- hysteresis and smoothing behave correctly at the edges, and run-length hysteresis
  equals labelling;
- the grid's size, order and provisional member;
- nested selection never uses the evaluation animal, and its tie-break;
- the selection rule and the outcome mapping;
- the paired test's edge cases (all differences zero, fewer than 8 non-zero);
- logging without traces.

Real-data checks skip when the caches are absent. The 001, 002 and 003 suites and the
skeleton and 002 regression runs must still pass unchanged.

**Target Platform**: Apple M4 laptop (10 cores, 16 GB), CPU only.

**Project Type**: The `src/mouse_seizure/` library, driven by scripts in `experiments/`.

**Performance Goals**:
- 0.24 s per setting across 40 recordings: the first grid took 42 min, the widened grid
  about 3 h (SC-003: under 4 h).
- Configuration 21's final run takes about 35 min.

**Constraints**:
- No evaluation animal influences its own setting (SC-001).
- The grid is fixed before results (FR-007).
- Deterministic (FR-020).
- No model is fitted except configuration 21's final run.
- The test split is not read.
- Memory: one candidate's traces at a time (about 7 M rows), plus grid and smoothed
  traces (about 35 M floats × 3).

**Scale/Scope**: 5 candidates × 12,720 settings × 40 recordings. Score tables of 101,760
rows per candidate. 5 candidate runs × 8 children, plus 1 summary run.

## Constitution Check

*GATE: checked before Phase 0 and again after Phase 1, against constitution 1.0.1.
Result: **PASS**.*

| Principle | How this plan complies |
|---|---|
| I. The animal is the unit | Every score is per animal (counts summed over its recordings). Selection means and every test are over the 8 animals, never pooled windows. |
| II. One development loop, one final evaluation | All selection is inside LOAO: per-fold settings from 7 training animals, the frozen setting and the candidate choice from the 8. The chosen pipeline's numbers are labelled a selected maximum (FR-014). The test split is not read. |
| III. Model and post-processing searched separately | Post-processing is tuned on saved out-of-fold probabilities, at event level, with no refitting. Configuration 21's run is stage 1's procedure applied to one more configuration, not a refit in stage 2. |
| IV. Rodent-scale scoring | Scoring goes through `scoring.score_recording` and `config.SCORING`, unchanged. No new function accepts scoring parameters. |
| V. Each metric has one job | Event F1 ranks settings and candidates, and is never a headline. Event sensitivity and false alarms per hour are the headlines. Every reported metric keeps its job from `METRIC_JOBS`. |
| VI. Data facts fixed | Windows, labels, the grid trace and the scored events are unchanged. No window is removed. |
| VII. Libraries preferred | SciPy for the median filter and the signed-rank test; timescoring for scoring. Event formation is ours, as the principle says. Optuna is not used for stage 2: every setting is evaluated, so a sampler adds nothing (R4). |
| VIII. Every number traces to MLflow; paired tests | Each candidate's run holds its full score table. The summary run holds every comparison with its paired-test p-value. Differences with p ≥ 0.05 are labelled inside the noise. |
| IX. One vocabulary, visual deliverables | New glossary terms (R13). The page section and its figure come from project code. "Trial" is not used. |
| Tracking: one run per Optuna trial | Not applicable: no Optuna study. Per-setting results live in the score table instead of 14,100 runs (R12). |
| Repository hygiene | Everything written lands under gitignored `artifacts/`. |

**Recorded note (II, optimism).** The nested stage-2 numbers remove the post-processing
selection bias. Model selection (stage 1, and choosing configuration 21) and the v1-informed
features remain on the same 8 animals. Every development number stays a selected maximum.

**Post-design re-check.** The data model, contracts and quickstart add no violation.
`form_events`' default reproduces feature 001's output, so the skeleton (`12fedec2`) and
002 (`b2ed33ac`) regression runs must remain identical.

## Project Structure

### Documentation (this feature)

```text
specs/004-catboost-stage2-search/
├── spec.md
├── plan.md              # this file
├── research.md          # R1–R13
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
├── config.py            # + STAGE2 (experiment, grid values, alpha, reference), CANDIDATES
├── events.py            # + PostProcessing, PROVISIONAL, smooth, hysteresis; form_events(setting=)
├── stage2.py            # NEW: grid, candidates, score table, nested choices, frozen,
│                        #      nested result, selection, paired test, comparisons
└── tracking.py          # log_cv skips absent traces; + log_stage2_summary, find_stage2_runs

experiments/
├── catboost_finals.py   # + --configuration N (run named configurations; role "added")
├── catboost_stage2.py   # NEW: the whole stage-2 search, selection and comparisons
└── make_search_figures.py   # + stage-2 threshold figure

tests/
├── test_events.py       # + PostProcessing, hysteresis, smoothing, provisional identity
├── test_stage2.py       # NEW: grid, score table, nesting, tie-break, rule, outcome, test
└── test_tracking.py     # + log_cv without traces, stage-2 summary

docs/
├── search-strategy.html # + stage-2 section and figure
├── metrics.html         # status
└── glossary.md          # + new terms
```

**Structure Decision**: the same single-library layout as 001–003. Event formation stays
in `events.py`. Stage-2 logic lives in `stage2.py`, testable without real data. The
scripts only orchestrate.

## Complexity Tracking

No constitution violations to justify.
