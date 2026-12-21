# Research: U-Net stage-2 search

Decisions behind [plan.md](plan.md). Measured on 2026-12-20 on the development laptop.

## R1. Trace width

**Decision.** `score_table` and `nested_result` take `window_s`, the trace's row width,
and pass it to `trace_on_grid` and `form_events`. The width is resolved per candidate by
`stage2.candidate_window_s(candidate)`:

- the run's logged `trace_window_s` param, if present;
- otherwise `config.WINDOW_S` (2 s) for a CatBoost candidate (`Candidate.model ==
  "catboost"`). Every CatBoost run predates the param;
- otherwise refused, for a U-Net candidate without the param (spec edge case).

**Rationale.** Feature 005 already made event formation width-aware and logs the width on
every U-Net run. Stage 2 alone still assumed 2 s. At 2 s, a 0.1 s row would be spread over
20 grid bins, which smears the trace and breaks the provisional check.

**Measured.** At 0.1 s, the provisional setting reproduces configuration 27's logged
per-animal event metrics exactly (`check_provisional` returns no problems). U-Net rows
map one to one onto the 10 Hz grid.

**Alternatives.** A fixed width per candidate in `config`: rejected. It duplicates a fact
the run already records (FR-003).

## R2. A definition object, as in feature 006

**Decision.** A frozen `Stage2Definition` holds:

- `params`: `Stage2Params`, which covers the grid, cap, alpha, reference and experiment;
- `candidates`;
- `feature`: the feature tag;
- `contrasts`: extra named nested-versus-nested pairs. CatBoost has `("class_weights",
  "c26", "c21")`; the U-Net has none;
- `cross_model`: the other family's stage-2 summary run, or None.

`stage2.catboost_definition()` builds CatBoost's definition from `config` at call time,
and every function that took `candidates`/`params` keeps those arguments. Existing
callers and tests are therefore unchanged. `stage2.unet_definition()` builds the
U-Net's.

- `config.UNET_STAGE2 = replace(STAGE2, experiment="unet-stage2", reference="c27")`. The
  grid fields are identical, so `grid_hash` and `selection_hash` are the same as
  CatBoost's. That match is what shows the grid is unchanged (FR-004, FR-005).
- **Rule text.** `RULE` becomes `rule_text(reference_candidate)`. For c26 it produces
  exactly the logged string ("Configuration 26 (c26) goes forward …"), which SC-003
  checks.
- **Comparison order.** `comparisons()` takes the contrasts from the definition and keeps
  the row order: post-processing per candidate, model provisional, model nested,
  contrasts, selection per candidate. CatBoost's table is therefore unchanged.
- **Rankings.** `rankings_table` moves into `stage2` with a `candidates` argument and
  keeps its columns. The U-Net candidates carry `class_weights = "n/a"`.

**Alternatives.** Copying `stage2.py` for the U-Net: rejected (Principle VII). Branching on
a model string inside each function: rejected, because a definition is testable and
already the pattern from feature 006.

## R3. One driver for both families

**Decision.** Move `main` and the print functions from `experiments/catboost_stage2.py`
into `src/mouse_seizure/stage2_cli.py` as `main(definition, argv)`. Each script becomes a
three-line wrapper. The U-Net run prints and logs the cross-model section as well.

**Rationale.** Experiments cannot import one another without `sys.path` changes, which
the user's global rules forbid. The orchestration is about 300 lines, and copying it
would drift.

**Tracking.** `find_stage2_summary`, `find_stage2_score_table` and `log_stage2_summary`
take the experiment and the feature tag. Their defaults stay CatBoost's.

## R4. Cross-model comparison (FR-015)

**Decision.**
- **Inputs.** CatBoost's side is read from summary run `57893aad…`. The candidate
  its `selection.json` names as chosen (c26) is used, and its label is recorded on every
  row. Its `stage2.<chosen>` param gives the candidate run, and that run's
  `per_animal_metrics.parquet` holds the nested per-animal results. The U-Net side is the chosen candidate's nested
  per-animal table.
- **Tests.** Paired signed-rank tests, one per metric, on the five `REPORTED` metrics plus
  event precision, sample F1, sample precision, sample recall and Cohen's κ.
- **Excluded metric.** AUPRC is left out, because the two families compute it on
  different rows (FR-015).
- **Output.** The result is logged as `cross_model.parquet` on the U-Net summary run,
  with param `compare_summary_run_id`. Every row is labelled `reporting_only = true`.

**Rationale.** Nested per-animal results are the honest development numbers for both
families. Both were chosen from the same grid under the same cap, so the comparison is
like for like.

## R5. Runtime (SC-004)

**Measured.** 13 hysteresis groups (624 settings, sampled at random with seed 0, plus the
provisional group) on configuration 27's 40 recordings: 85.7 s, which is 0.137 s per
setting. Loading the traces took 1.7 s for 34.6 M rows.

**Estimate.** 12,720 × 0.137 s ≈ 29 min per candidate, about 2 h for all four in series.
That is under SC-004's 6 h. The sample held only one low-onset group, and low thresholds
on an unsmoothed trace form more detections, so the real time may run somewhat higher.

## R6. Checks

- **SC-003 (CatBoost reproduces).** Rescoring all five CatBoost candidates costs about
  3 h, so `check_stage2.py catboost` checks two things instead:
  1. It rescores 13 sampled hysteresis groups (seed 0, plus the provisional group) for
     every candidate at the resolved width, and compares them with the logged score
     tables row for row, exactly.
  2. From the logged score tables and the traces, it recomputes every fold choice, frozen
     setting, nested per-animal table, the selection, comparisons, the 2 × 2 table and
     the rankings. It compares each with summary `57893aad…`'s artifacts exactly.

  It logs nothing.
- **SC-001 (nesting).** `check_stage2.py nested SUMMARY_RUN` takes each candidate's
  logged score table and corrupts the evaluation animal's rows (event F1 set to 1 for
  every setting). It then recomputes that fold's choice and requires it unchanged, for
  every fold of every candidate.
- **SC-002** is checked inside the run (`check_provisional`); nothing is logged if it
  fails.
- **SC-005**: rerunning with `--force --rescore` reproduces the score tables (exact
  comparison in `check_stage2.py rerun`, optional; about 2 h).

## R7. Explanatory page

**Decision.** `make_search_figures.py` gains a `unet-stage2-threshold` figure. It is the
same function as `stage2-threshold`, fed the U-Net summary, with c27 and the untuned
U-Net highlighted. The page gets a "Stage 2 for the U-Net" section after the CatBoost
stage-2 section. That section holds the results with run identifiers, the 2 × 2 table,
the top-3 outcome and the cross-model table.
