---
description: "Task list for 003-catboost-stage1-search"
---

# Tasks: CatBoost stage-1 search

**Input**: Design documents from `specs/003-catboost-stage1-search/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Included. The spec requires automated checks:
- SC-002: resume
- SC-005: determinism
- SC-006: isolation of held-out animals and the test split

The constitution gate requires `uv run pytest` to pass. Within each story, write the
tests first and confirm they fail before implementing.

**Organization**:
- One phase per user story. US1 and US2 are P1; US3 is P2.
- The long real-data runs need code from all three stories (the search must log each
  configuration as it ends), so they are collected in Phase 6.
- Interfaces are in [contracts/library.md](contracts/library.md). Field constraints are
  cited as `data-model.md` `Entity.field`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1–US3 from spec.md

---

## Phase 1: Setup

- [X] T001 Add Optuna with `uv add optuna`. This updates `pyproject.toml` and `uv.lock`; never hand-edit them. Confirm that `uv run python -c "import optuna; print(optuna.__version__)"` prints 5.1.x (research R1).
- [X] T002 [P] Confirm the study location is ignored: `git check-ignore -v artifacts/optuna/catboost-stage1.db` must match the `artifacts/**` rule. No `.gitignore` change is expected.

---

## Phase 2: Foundational (blocking)

**Purpose**: the settings, grouped folds, and parameterised CatBoost wrapper that every
story builds on. Features 001 and 002 must not change in behaviour.

- [X] T003 Extend `src/mouse_seizure/config.py` per [contracts/library.md](contracts/library.md) `config`: `OPTUNA_DIR`, the frozen `STAGE1` dataclass and `STAGE1_SPACE` (research R4). Give each its provenance docstring, as the existing constants have. Add a `stage1_settings()` helper that returns everything the fingerprint covers except code and data (research R7).
- [X] T004 [P] Extend `tests/test_loao.py`:
  - `grouped_folds(train_ids, 2)` gives the 4 pairs of research R2, in sorted order.
  - Every animal is held out exactly once, and no fold trains on its own pair.
  - It rejects test-split animals, and an animal count not divisible by the group size.
  - `Fold("train_M3", ...).held_out == ("train_M3",)`, and `.name == "train_M3"`.
- [X] T005 Implement per [contracts/library.md](contracts/library.md) `loao` in `src/mouse_seizure/loao.py`: the `Fold.held_out` and `Fold.name` properties, the frozen `GroupFold`, and `grouped_folds`. `run` is unchanged.
- [X] T006 [P] Extend `tests/test_screening.py`:
  - `screen_fold(GroupFold(...), training)` works with 6 training animals.
  - Its `evaluation_animal` column equals the fold name, for example `train_M1+train_M2`.
  - It raises if either held-out animal appears in `training_tables` (SC-006).
  - Results for an ordinary `Fold` are unchanged.
- [X] T007 Update `src/mouse_seizure/screening.py` to use `fold.held_out` and `fold.name` (contract `screening`).
- [X] T008 [P] Extend `tests/test_catboost_model.py`:
  - `fit(X, y, {"depth": 2})` gives a model whose `get_all_params()["depth"] == 2`, with the seed and other `config.CATBOOST` settings intact.
  - `make_fit_fold({"iterations": 30})` fits 30 trees.
  - `FoldFit.params` includes `learning_rate`.
  - `make_fit_fold()` predictions equal `fit_fold`'s exactly.
- [X] T009 Implement `fit(X, y, params=None)`, `make_fit_fold(params=None)` and `fit_fold = make_fit_fold()` in `src/mouse_seizure/catboost_model.py`. Add the resolved `learning_rate` from `get_all_params()` to `FoldFit.params` (contract `catboost_model`).
- [X] T010 Regression check. Run `uv run pytest`, then:
  - `uv run python experiments/skeleton_loao.py`: identical to `12fedec2`.
  - `caffeinate -i uv run python experiments/catboost_loao.py`: identical to `b2ed33ac`, compared on parent metrics, parent params and `load_traces` probabilities.

  The only expected difference is the new `learning_rate` child param. Stop and investigate if anything else moves.

**Checkpoint**: grouped folds and settings-driven CatBoost exist, and features 001 and 002
reproduce exactly.

---

## Phase 3: User Story 1 — A budgeted, resumable search finds the best settings (P1)

**Goal**: a seeded, pruned, budgeted search over the space in research R4, scored by mean
per-animal AUPRC on the 4 grouped folds, resumable across chunks.

**Independent Test**: on synthetic tables with tiny CatBoost settings and a temporary
study:
- Configuration 0 is the defaults.
- A below-median configuration is pruned after fold 2.
- The cap counts the right states.
- An interrupted configuration is marked and excluded.
- A changed setting blocks resuming.

### Tests for User Story 1 (write first; they must fail)

- [X] T011 [P] [US1] Write `tests/test_search.py`. Budget and state tests build studies with `optuna.trial.create_trial` and need no model fits. Model tests use the synthetic 8-animal feature tables (reuse `tests/test_screening.py`'s generator) with `iterations` around 20. Point `config.OPTUNA_DIR` at `tmp_path`.
  - **Space**: `space_dict()` matches `config.STAGE1_SPACE`. `suggest` on `optuna.trial.FixedTrial` returns all 7 settings within bounds.
  - **Open**: `open_search` creates the study with every attribute in `data-model.md` `Search` (`fingerprint`, `fingerprint_items`, `folds`, `space`, `budget`, `pruning`, `created_utc`). It enqueues configuration 0 with no params and `data-model.md` `Configuration.role` = `defaults`.
  - **Evaluate**: `evaluate` returns 8 finite per-animal AUPRCs. `report` is called after each fold with the running mean over 2, 4, 6 and 8 animals. When `report` returns true at fold index 1, `evaluate` raises `TrialPruned`, and the 4 AUPRCs already computed are kept (`data-model.md` `Configuration.auprc_<animal>`, `Configuration.fold_seconds`).
  - **Leakage**: `evaluate` never passes a held-out animal's table to screening or fitting (spy on `catboost_model.make_fit_fold`'s callable; SC-006).
  - **Pruning**: in `run_chunk` with a stubbed `evaluate_fn`, configurations 0–4 are never pruned, a configuration well below the median is pruned after fold 2, and a pruned configuration is never returned by `top` (research R6).
  - **Budget**: `budget` counts `COMPLETE`, `PRUNED`, and `FAIL` with `fail_reason` toward the cap. It does not count interrupted ones. Hours used includes interrupted `fold_seconds` (`data-model.md` `Configuration` state rules). `run_chunk` stops with `cap` at 40, `time_cap` at 12 h and `chunk_limit` at 8 h, using a fake clock.
  - **Resume**: a study left with a `RUNNING` configuration, reopened by `open_search`, has it marked `FAIL` with `data-model.md` `Configuration.interrupted` = true. The cap is unchanged, and `run_chunk` continues.
  - **Fingerprint**: reopening after changing `STAGE1.max_configurations` (monkeypatched) raises `ValueError` naming that item (FR-010).
  - **Failure**: an `evaluate_fn` that raises leaves a `FAIL` configuration with `data-model.md` `Configuration.fail_reason` set. The chunk continues, and the failure counts toward the cap.
  - **Determinism**: two fresh studies driven by the same deterministic stub propose identical settings for their first 8 configurations (FR-011).
  - **Tables**: `configurations_table` has the schema of `data-model.md` "Configurations table", with `status` values `complete`, `pruned`, `failed` and `interrupted`. `top(study, 3)` orders by `data-model.md` `Configuration.value`, breaking ties toward the lower number.

### Implementation for User Story 1

- [X] T012 [US1] Implement `src/mouse_seizure/search.py` per [contracts/library.md](contracts/library.md) `search` and research R2–R8.
  - `space_dict`, `suggest`, `params_of`.
  - `fingerprint`: hash `src/mouse_seizure/**/*.py` and `experiments/catboost_search.py` contents, plus `FEATURES_VERSION`, the cache key and `config.stage1_settings()`.
  - `open_search`: SQLite storage at `config.OPTUNA_DIR`, `TPESampler(seed=STAGE1.sampler_seed)`, `MedianPruner(n_startup_trials=5, n_warmup_steps=1)`. It marks stale `RUNNING` configurations as interrupted, and enqueues the defaults on creation.
  - `evaluate`: per grouped fold, screen (using cached screenings), fit through `catboost_model.make_fit_fold(params)`, and predict each held-out animal's recordings. Compute per-animal AUPRC with `average_precision_score` on concatenated windows (research R3). Store `auprc_<animal>`, `fold_seconds` and `learning_rate_resolved` as configuration attributes as each fold ends. Ask the pruner only after fold 2.
  - `budget`, `run_chunk`, `configurations_table`, `top`.
- [X] T013 [US1] Implement `experiments/catboost_search.py` per [contracts/cli.md](contracts/cli.md).
  - Prepare the cache and feature tables if they are missing. Load the training feature tables grouped by animal, and the grouped folds.
  - Call `search.open_search`. On a fingerprint mismatch, print the changed items and exit 1.
  - Report any interrupted configurations found on opening.
  - Run `search.run_chunk` with the real `evaluate`. Print one line per configuration (number, role, status, running means, score, minutes, `best so far`).
  - At the end, print the budget used, the top 3 and the defaults' score beside the best. Exit 0, or 2 when the budget is spent with nothing completed.
  - Leave an `on_end` hook for T020.

**Checkpoint**: the search runs and resumes. It is fully tested on synthetic data.

---

## Phase 4: User Story 2 — The top three produce tuned out-of-fold traces (P1)

**Goal**: full 8-fold LOAO runs for the top 3 configurations, in feature 002's layout,
labelled as selected maxima, that stage 2 can load by run ID.

**Independent Test**: on a synthetic study with 3+ complete configurations and the
synthetic 8-animal recordings:
- The final-runs logic picks the right three in order.
- It refuses while the budget is unspent.
- It skips configurations that already have a final run.
- Each run's traces load with `load_traces`.

### Tests for User Story 2 (write first; they must fail)

- [X] T014 [P] [US2] Add to `tests/test_search.py`:
  - `top(study, 3)` with only 2 complete configurations returns 2.
  - `finals_ready(study)` returns false with a reason while another configuration may start, and also when the budget is spent with nothing completed. It returns true once the budget is spent and at least one configuration completed (contract `search`).
- [X] T015 [P] [US2] Extend `tests/test_loao.py` with an end-to-end final run on the synthetic 8-animal fixture: `loao.run(recs, tables, catboost_model.make_fit_fold({"iterations": 50, "depth": 4}))`. It gives 8 folds and one trace per recording, and a repeat gives identical per-animal tables and probabilities (SC-005).

### Implementation for User Story 2

- [X] T016 [US2] Add `finals_ready` to `src/mouse_seizure/search.py` per [contracts/library.md](contracts/library.md) `search`.
- [X] T017 [US2] Implement `experiments/catboost_finals.py` per [contracts/cli.md](contracts/cli.md).
  - Open the study read-only, without enqueueing. Check `finals_ready`, and exit 1 with the reason if it fails.
  - For each of `search.top(study, STAGE1.n_final)`, run `loao.run` over the 8 folds with `catboost_model.make_fit_fold(search.params_of(trial))`.
  - Print rank, configuration, search score, fold lines (as `catboost_loao.py` prints them) and the summary, labelled "selected maximum".
  - Then print a comparison table against feature 002's run `b2ed33ac`: AUPRC, event sensitivity, false alarms per hour.
  - Leave the logging and skip logic to T021.

**Checkpoint**: tuned final runs work end to end on synthetic data.

---

## Phase 5: User Story 3 — The search is fully traceable (P2)

**Goal**:
- one MLflow run per configuration, nested under a search run that carries the summary
- final runs in feature 002's layout, pointing back to the search
- a search-history figure on the explanatory page

**Independent Test**: log a synthetic study and a synthetic final run to a temporary
store. Confirm:
- the run kinds, tags, params, metrics and artifacts of [contracts/run-record.md](contracts/run-record.md)
- that `load_traces` works on the final run

### Tests for User Story 3 (write first; they must fail)

- [X] T018 [P] [US3] Extend `tests/test_tracking.py`:
  - **`log_configuration`.** It creates a nested `search_config` run with tags `configuration`, `role` and `status`, the settings as params, and metrics `auprc_<animal>`, `score` (complete only) and `seconds`. The defaults configuration logs `role = defaults` and `learning_rate_resolved`.
  - **`log_search_summary`.** It sets every metric in `data-model.md` "Search summary" (`configurations_used`, `hours_used`, `n_complete`, `n_pruned`, `n_failed`, `n_interrupted`, `best_score`, `best_configuration`, `defaults_score`, `gain_over_defaults`, `budget_spent`). It writes `configurations.parquet` and `search_space.json`. Calling it twice overwrites them rather than duplicating.
  - **`log_cv(..., tags={...})`.** It adds the tags to the parent run. Feature 001 and 002 behaviour is unchanged without `tags`.

### Implementation for User Story 3

- [X] T019 [US3] Implement `log_configuration`, `log_search_summary` and the optional `tags` argument of `log_cv` in `src/mouse_seizure/tracking.py` (contract `tracking`; research R9).
- [X] T020 [US3] Wire logging into `experiments/catboost_search.py`.
  - On study creation, open the `catboost-stage1` experiment and create the `search` run with the params of [contracts/run-record.md](contracts/run-record.md). Store its ID as `data-model.md` `Search.mlflow_run_id`.
  - Pass `on_end = log_configuration`. Log interrupted configurations found on opening.
  - Call `log_search_summary` at the end of every chunk.
- [X] T021 [US3] Wire logging into `experiments/catboost_finals.py`.
  - Log each final run with `tracking.log_cv`, using feature 002's params and artifacts plus the tags and params of `data-model.md` "Final run" (`search_run_id`, `selected_maximum`, `configuration`, `auprc_rank`, `search_score`, `search_fingerprint`, `catboost.<setting>`).
  - Skip a configuration whose final run already exists with the same `search_fingerprint` (search MLflow by tags).
  - Print each parent run ID.
- [X] T022 [US3] Rename `experiments/make_search_schematic.py` to `experiments/make_search_figures.py` with `git mv`, and update its docstring and the page's figure caption.
  - Add a search-history figure, written between new `<!-- figure:search-history -->` markers in `docs/search-strategy.html`.
  - The figure shows score by configuration number. Complete configurations are dots, pruned ones are hollow at their fold-2 running mean, and failed ones are crosses. The defaults and the top 3 are labelled.
  - It is drawn only when the study exists; otherwise the markers keep a placeholder (research R13).
  - Add a section shell to the page for the figure, marked as pending results.

**Checkpoint**: every number the search and the final runs produce is in MLflow, and the
page can show the search.

---

## Phase 6: Real runs and validation

**Purpose**: the long runs on the real data. They need Phases 2–5.

- [X] T023 [US1] Run `caffeinate -i uv run python experiments/catboost_search.py` until it reports the budget spent (expect 2 chunks).
  - During the first chunk, do the resume check: Ctrl-C partway through a configuration, then rerun. Confirm the interrupted configuration is reported and not counted, and the search continues (SC-002).
  - At the end, confirm: configuration 0 is the defaults; 0–4 were not pruned; at most 40 configurations; total time within 12 h plus one configuration (SC-001); and the defaults' score is reported beside the best (SC-003).
  - Record the top 3, the gain over defaults, and the counts of pruned and failed configurations.
- [X] T024 [US2] Run `caffeinate -i uv run python experiments/catboost_finals.py`. Confirm 3 final runs of 8 folds each, labelled selected maxima, and AUPRC above prevalence in every fold of every run (SC-008). Then run it again: all three must be skipped.
- [X] T025 [US3] Validate traceability with quickstart steps 5–6.
  - `load_traces(parent_id)` gives 40 recordings and 8 animals for each final run (SC-004).
  - The search run lists every configuration in `configurations.parquet`, and each configuration has its nested run (SC-007).
  - Refitting the rank-1 configuration without logging reproduces its probabilities and per-animal metrics exactly (SC-005).

---

## Phase 7: Polish and cross-cutting

- [X] T026 [P] Add the new terms to `docs/glossary.md`: configuration (with the note that Optuna calls it a trial, never a data segment), search, grouped fold, pruning, selected maximum, defaults configuration (Principle IX).
- [X] T027 [P] Update `README.md`.
  - Add `catboost_search.py`, `catboost_finals.py` and `make_search_figures.py` to "Running".
  - Add a short "Stage-1 search" section: 4 grouped folds, mean per-animal AUPRC, the budget, and the top 3 carried to stage 2.
  - Add the selected-maximum caveat, and link `docs/search-strategy.html`.
- [X] T028 Finish the explanatory page (FR-020, SC-009).
  - Run `uv run python experiments/make_search_figures.py`, and confirm the schematic is unchanged and the search-history figure is drawn.
  - Fill the results section from the run records: the defaults' score against the best, the gain, a top-3 table (configuration, settings, search score, final-run AUPRC, event sensitivity, false alarms per hour), and the counts of pruned and failed configurations. Cite the search run ID and the three final run IDs.
  - Change the footer status from "planned".
- [X] T029 [P] Record the measured outcomes in `specs/003-catboost-stage1-search/research.md` under a new "R14. Outcomes": chunk count and wall time, minutes per configuration, pruned, failed and interrupted counts, gain over defaults, the top 3 and their settings, final-run times and summaries, and the run IDs.
- [X] T030 Run `ruff check --fix && ruff format` and `uv run pytest` from the repository root. Every check must be clean, and data-dependent tests may skip only when their caches are absent.
- [X] T031 Run [quickstart.md](quickstart.md) top to bottom. Report SC-001 to SC-009 as pass or fail with run IDs, then give the owner the git commands (the owner commits).

---

## Dependencies and execution order

### Phases

| phase | tasks | depends on |
|---|---|---|
| Setup | T001–T002 | nothing |
| Foundational | T003–T010 | T001; blocks all stories |
| US1 | T011–T013 | Phase 2 |
| US2 | T014–T017 | Phase 2; T016 extends T012's module |
| US3 | T018–T022 | Phase 2; T020 needs T013; T021 needs T017 |
| Real runs | T023–T025 | Phases 2–5; T024 needs T023; T025 needs T024 |
| Polish | T026–T031 | T028 and T029 need T025 |

### Story dependencies

- **US2** needs US1's study to choose the top 3 at run time. At the code level it needs
  only `search.top` and `params_of`, both from T012.
- **US3** wraps US1's and US2's scripts with logging. Its tracking functions (T019) are
  independent.
- None of the real runs starts before all logging is in place, so no configuration goes
  unlogged (FR-016).

### Within each story

Write the tests first and confirm they fail. Then the library module, then the script.

### Parallel opportunities

- **Setup**: T001 and T002.
- **Foundational**: the tests T004, T006 and T008 together. Their implementations T005,
  T007 and T009 touch different files and can also run together.
- **Across stories**: T011 (search tests), T018 (tracking tests) and T015 (final-run LOAO
  test) can all be written together once Phase 2 is done.
- **Long runs**: the T010 regression run (about 24 min) can run while T011 is written. T026
  and T027 can be written during the search run (T023). T029 is filled in as results
  arrive.

## Parallel example: after Phase 2

```bash
Task: "Write tests/test_search.py"                          # T011
Task: "Extend tests/test_tracking.py"                       # T018
Task: "Extend tests/test_loao.py with a tuned final run"    # T015
```

## Implementation strategy

1. **Foundation, then the regression check (T010).** The `Fold` and CatBoost-wrapper
   changes touch the verified 001 and 002 paths. Prove them unchanged first.
2. **MVP = US1.** A tested, resumable search on synthetic data. It is the core of the
   feature and the riskiest logic: budget, resume, fingerprint, pruning.
3. **US2, then US3.** Final runs, then logging for both scripts and the search-history
   figure.
4. **Real runs (Phase 6).** Search (about 7–11 h in 2 chunks), then the three final runs
   (about 1.5–3 h).
5. **Polish.** Glossary, README, the page's results, recorded outcomes, lint and tests, and a
   quickstart pass.

## Notes

- No post-processing tuning, feature or screening changes, U-Net, or test-split work in
  this feature (FR-019).
- Choosing among the top 3 belongs to stage 2, under a rule fixed in its spec before its
  results are seen (FR-015a).
- Do not commit. Give the owner the git commands at checkpoints.
