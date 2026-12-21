# Implementation Plan: Final write-up pages

**Branch**: `009-final-writeup-pages` (spec directory; no branch created) | **Date**: 2026-12-21 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/009-final-writeup-pages/spec.md`

## Summary

Write the v2 deliverable as three new standalone pages in `docs/`:
- `index.html`: the overview;
- `pipeline.html`: how a recording becomes a seizure count;
- `results.html`: every number with its evidence.

They join the existing `metrics.html` and `search-strategy.html` under one navigation bar and the one stylesheet.

Prose is written by hand. Every block that holds a computed number is generated and written between named markers by `experiments/make_writeup.py`:
- the data facts, the headline tiles and the findings;
- the side-by-side and comparison tables;
- all five figures.

A small library, `src/mouse_seizure/writeup.py`, does the work:
- loads the logged results;
- applies the excerpt rules;
- formats numbers;
- builds deterministic SVG;
- replaces the content between markers;
- runs the page checks.

`make_writeup.py --check` regenerates in memory, confirms every page is unchanged, and confirms every cited run ID resolves. `tests/test_writeup.py` checks links, the stylesheet, the navigation bar, placeholders and forbidden words, on the real pages and on planted faults.

Nothing is fitted or scored anew. The one computation that is not a read is re-forming events from logged traces for the two excerpt figures. That uses the project's own `form_events`, and the test excerpt's events are checked against the logged `events.parquet`.

## Technical Context

**Language/Version**: Python 3.13 (uv).

**Primary Dependencies**: existing ones only:
- `mlflow` (read);
- `polars` / `pandas` (tables);
- `numpy`;
- `timescoring` (false-alarm marking, through `scoring.py`).

There are no new packages. SVG is written as strings, as `make_search_figures.py` already does.

**Storage**:
- reads: the MLflow SQLite store and the prepared-data cache (`data/interim/prepared`, for the signal in the two excerpts and the data facts);
- writes: only `docs/*.html` and `docs/style.css`, plus `docs/glossary.md` by hand.

**Testing**: pytest. The page checks run on the committed pages and need no MLflow or data. The MLflow-dependent check is in `make_writeup.py --check`.

**Target Platform**: static HTML read from GitHub or a local checkout, in any current browser; light theme by default.

**Project Type**: documentation generator plus pages.

**Performance Goals**: full regeneration takes under 5 minutes. Downloading the c27 training trace (about 4.3 M rows) is the slowest step.

**Constraints**:
- byte-identical regeneration: fixed number formatting, sorted inputs, no timestamps in generated blocks;
- each page is under 1.5 MB: excerpt signals are drawn as min/max envelopes over at most 720 columns.

**Scale/Scope**: 3 new pages and 2 updated pages; 5 figures and about 8 generated tables or blocks.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How this feature meets it | Status |
|---|---|---|
| I. Animal is the unit | Every mean ± SD is over animals: 8 in development, 10 on the test split. The per-animal figure plots one point per test animal. | PASS |
| II. One final evaluation | No choice is made. The test split is only read from its logged run. Development numbers are labelled selected maxima on every page. The README keeps the statement that v2 re-evaluates a previously seen split. | PASS |
| III. Two stages | The pipeline page explains the two stages. The results page shows the stage-1 effect (model) and the stage-2 effect (post-processing) separately. | PASS |
| IV. Rodent-scale scoring | The scoring table is generated from `config.SCORING` beside the timescoring defaults. False alarms in the excerpt are marked by the same `timescoring` call the scores use. | PASS |
| V. Metric jobs | Each metric is introduced with its job; tables carry a job row or caption. The headlines are event sensitivity and false alarms per hour; κ is labelled one annotator; AUPRC is within a family only. | PASS |
| VI. Data facts | The facts come from the prepared-data manifest. No burden is shown on the test split, and the reason is stated. | PASS |
| VII. Small codebase | One library module, one script and one test file; no new dependency. | PASS |
| VIII. Claims | Every number-bearing block is generated from cited runs, and `--check` resolves every cited ID. Every comparison shows its test and p-value, with p ≥ 0.05 called inside the noise. No cause is asserted for the train/test shift. | PASS |
| IX. Clarity | One glossary, extended with the new terms. The pages are standalone HTML in v1's style with one stylesheet, light by default. Figures with computed values are generated; "trial" and "epoch" are banned by test. | PASS |

Re-check after design: PASS (no change).

## Project Structure

### Documentation (this feature)

```text
specs/009-final-writeup-pages/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── library.md
│   └── cli.md
└── tasks.md
```

### Source Code (repository root)

```text
src/mouse_seizure/
├── writeup.py          # new: sources, excerpt rules, formatting, SVG, markers, page checks
└── scoring.py          # + false_alarm_events(): predicted events timescoring counts as FP
experiments/
└── make_writeup.py     # new: generate all blocks; --check (idempotent + run IDs resolve)
docs/
├── index.html          # new: overview
├── pipeline.html       # new: how a recording becomes a seizure count
├── results.html        # new: development beside test, comparisons, context
├── metrics.html        # + nav bar, status line
├── search-strategy.html# + nav bar, status line
├── style.css           # + .nav, .tiles, .finding
└── glossary.md         # + pipeline, test animal, provisional setting, pre-registration, rehearsal, …
tests/
└── test_writeup.py     # new
README.md               # status → complete; link to docs/index.html; make_writeup commands
```

**Structure Decision**: single project, src layout, as in features 001–008. Page prose lives in the HTML files; generated content lives only between markers.

## Complexity Tracking

No violations.
