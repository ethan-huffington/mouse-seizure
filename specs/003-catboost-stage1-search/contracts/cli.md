# Contract: experiment commands

Run from the repository root. The commands take no arguments; all settings live in
`config.py`.

## `caffeinate -s uv run python experiments/catboost_search.py`

Runs one chunk of the stage-1 search (US1, US3).

- **Precondition**: the prepared cache and feature tables exist. If they are missing,
  they are built first, as in feature 002.
- **Reads**: training-split feature tables only.
- **Writes**:
  - the study in `artifacts/optuna/catboost-stage1.db`
  - experiment `catboost-stage1` in the MLflow store
- **Behaviour**:
  - It creates the study on first use and resumes it afterwards. On resume it reports
    any interrupted configuration and continues.
  - It stops at the first of these:
    - 40 configurations
    - 12 h of total search time
    - 8 h in this invocation

    A configuration that has started always finishes.
  - If the fingerprint differs from the study's, it refuses and names what changed.
- **Stdout**:
  - One line per configuration: number, role, status, per-fold running mean, score,
    minutes, and `best so far` when it leads.
  - At the end, the budget used, the top 3, and the defaults' score beside the best
    score.
- **Exit codes**:
  - `0`: the chunk ended normally (budget spent or chunk limit reached). It prints which,
    and whether to run it again.
  - `1`: the fingerprint did not match, or no feature tables were found.
  - `2`: the budget is spent and no configuration completed.

## `caffeinate -s uv run python experiments/catboost_finals.py`

Runs the full 8-fold LOAO for the top 3 configurations (US2).

- **Precondition**: the search budget is spent (data-model `budget_spent = 1`), and at
  least one configuration completed.
- **Writes**: one feature-002-style run record per configuration, in experiment
  `catboost-stage1`.
- **Behaviour**:
  - It skips a configuration that already has a final run carrying the same search
    fingerprint.
  - It runs fewer than 3 if fewer completed, and says so.
- **Stdout**:
  - For each run: rank, configuration, search score, the fold lines as in
    `catboost_loao.py`, and the summary labelled "selected maximum".
  - Then a comparison table: each final run against feature 002's untuned run
    `b2ed33ac` (AUPRC, event sensitivity, false alarms per hour).
  - The parent run IDs.
- **Exit codes**:
  - `0`: done.
  - `1`: the budget is not spent, or nothing completed.

## `uv run python experiments/make_search_figures.py`

Regenerates the explanatory page's figures. This is `make_search_schematic.py`, renamed
(research R13).

- It always writes the schematic figure.
- If the study exists, it also writes the search-history figure.
- **Writes**: only between the figure markers in `docs/search-strategy.html`.

## Unchanged

- `experiments/catboost_loao.py`: must still reproduce feature 002's run `b2ed33ac`
  exactly (regression check).
- `experiments/skeleton_loao.py`: must still reproduce `12fedec2`.
