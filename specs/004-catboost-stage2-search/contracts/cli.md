# Contract: experiment commands

Run from the repository root. Settings live in `config.py`; the only argument added is
`--configuration` on the final-runs command.

## `caffeinate -s uv run python experiments/catboost_finals.py --configuration 21`

Feature 003's final-runs command, extended (FR-001a, research R11).

- **New option**: `--configuration N`, repeatable. When given, the command runs exactly
  the named configurations instead of the top 3, through the same code path. Without it,
  behaviour is unchanged.
- **Precondition**: as before (budget spent), plus each named configuration must be
  `COMPLETE`. Otherwise it exits 1, naming it.
- **Ordering constraint**: run it before any change under `src/mouse_seizure/`. Afterwards
  the stage-1 fingerprint no longer matches, and the command refuses (exit 1), as 003
  FR-010 intends.
- **Writes**: one 003-style final run per named configuration, in experiment
  `catboost-stage1` (see [run-record.md](run-record.md)).
- **Behaviour**: it skips a configuration that already has a final run with the same
  fingerprint, as before.
- **Stdout**: as before. The comparison table lists the named runs, with their true AUPRC
  rank.
- **Exit codes**: `0` done; `1` budget not spent, fingerprint mismatch, or a named
  configuration not complete.

## `caffeinate -s uv run python experiments/catboost_stage2.py`

Runs the whole stage-2 search, the selection and the comparisons (US1–US4).

- **Precondition**: every candidate in `config.CANDIDATES` has a run ID, and its traces
  load with 40 recordings and 8 animals.
- **Reads**: the candidates' traces (MLflow), and the training-split recordings' annotated
  events and durations (prepared cache). It reads no signal, feature table or model.
- **Writes**: experiment `catboost-stage2` (see [run-record.md](run-record.md)).
- **Behaviour**:
  1. Builds the grid. Checks it has 2,820 settings and contains `PROVISIONAL`.
  2. For each candidate, in `config.CANDIDATES` order:
     - Loads its traces.
     - Builds its score table.
     - Checks that the provisional rows equal the source run's logged per-animal event
       metrics (SC-002). On any mismatch it stops with exit 1 before logging anything.
     - Computes the fold choices, the nested result and the frozen setting, and logs the
       candidate run.
  3. Applies the selection rule, computes the comparisons and the 2 × 2 table, and logs
     the summary run.
  - If a summary run with the same `grid_hash` and the same candidate run IDs already
    exists, it prints that run's results and exits 0 without recomputing. `--force`
    recomputes and logs new runs.
- **Stdout**:
  - Per candidate:
    - the time taken and the provisional check result;
    - a fold table (evaluation animal, chosen setting, inner mean event F1, ties, edge
      flags, then the evaluation animal's sensitivity, false alarms per hour and event
      F1);
    - the summary under the provisional and nested settings;
    - the frozen setting.
  - Then the selection table (mean nested event F1, p against configuration 26,
    qualifies), the chosen pipeline, the top-3 outcome, the 2 × 2 table, the verdict,
    every comparison with its p-value and "inside the noise" where p ≥ 0.05, and all run
    IDs.
  - Development numbers are labelled "selected maximum".
- **Exit codes**:
  - `0`: done, or already done.
  - `1`: a candidate has no run ID, its traces are incomplete, or the provisional check
    failed.

## `uv run python experiments/make_search_figures.py`

Unchanged behaviour, plus:

- If a stage-2 summary run exists, it also writes the stage-2 threshold figure between
  the `figure:stage2-threshold` markers in `docs/search-strategy.html`, from the
  candidate runs' `score_table.parquet` artifacts. Otherwise the markers keep their
  placeholder.
- **Writes**: only between figure markers.
