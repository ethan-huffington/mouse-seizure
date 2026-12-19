# Contract: library interfaces (new and changed)

The signatures here are indicative. The names and the role of each argument are binding.

## config (additions)

- `STAGE2`: a frozen dataclass:

  | field | value |
  |---|---|
  | `experiment` | `"catboost-stage2"` |
  | `onsets` | `(0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)` |
  | `drops` | `(0.0, 0.1, 0.2, 0.3)` |
  | `min_continuation` | `0.10` |
  | `smooth_s` | `(0.0, 1.0, 2.0, 3.0, 4.0)` |
  | `merge_gap_s` | `(0.5, 1.0, 2.0, 3.0, 4.0, 6.0)` |
  | `min_duration_s` | `(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)` |
  | `alpha` | `0.05` |
  | `reference` | `"c26"` |

- `Candidate`: a frozen dataclass (data-model "Candidate"). `CANDIDATES`: a tuple of 5, in
  the order `c26, c25, c27, c21, untuned`. The `c21` run ID is filled in after its final
  run.

## events (changed)

- New frozen `PostProcessing(onset, continuation, smooth_s, merge_gap_s, min_duration_s)`.
  It validates itself (data-model). New `PROVISIONAL`, built from the existing config
  constants.
- `smooth(trace, smooth_s) -> np.ndarray`: median filter; the identity when `smooth_s = 0`.
- `hysteresis(trace, onset, continuation) -> np.ndarray[bool]`: run-length logic
  (research R3).
- `grid_to_events(above, merge_gap_s=config.MERGE_GAP_S,
  min_duration_s=config.MIN_DURATION_S)`. The defaults keep every existing call and test
  unchanged.
- `events_from_grid(trace, setting) -> np.ndarray`: smooth, hysteresis, then
  `grid_to_events`.
- `form_events(start_s, probability, duration_s, setting=PROVISIONAL)`. The one new
  argument is post-processing configuration, not model input, so feature 001's rule that
  event formation sees only the trace still holds. The signature test is updated to allow
  exactly this keyword with this default.
- **Guarantee**: `form_events(s, p, d)` and `form_events(s, p, d, PROVISIONAL)` return
  exactly what feature 001's version returned.

## stage2 (new)

- `grid_definition(params=config.STAGE2) -> dict` and `grid_hash(definition) -> str`
  (data-model "Setting grid").
- `setting_grid(definition) -> list[PostProcessing]`, where the index is `setting_id`.
- `bridge_s(setting) -> float`: `max(merge_gap_s, smooth_s / 2)` (research R4b).
  `selectable_ids(grid, params=config.STAGE2) -> list[int]`: the settings within
  `params.bridge_cap_s`. `selection_hash(definition, params) -> str`: SHA-256 of the grid
  hash and the cap.
  `grid_frame(grid) -> pl.DataFrame`: the same as a table.
- `load_candidate(candidate, recordings) -> pl.DataFrame`: its traces. Raises `ValueError`
  naming the run unless they cover exactly the usable training recordings.
- `score_table(traces, recordings, grid) -> pl.DataFrame` (data-model). It caches each
  recording's grid trace and smoothed versions, and the hysteresis runs per (smoothing,
  onset, continuation) (research R6).
- `choose(table, animals, allowed=None) -> tuple[int, float, int]`: the best `setting_id`
  by mean event F1 over `animals`, among `allowed` if given, its mean, and the number
  tied. Lowest index wins ties.
- `fold_choices(table, grid, params=config.STAGE2) -> pl.DataFrame`: one row per
  evaluation animal, from `choose` over the other 7 among `selectable_ids`, with edge and
  bound flags.
- `frozen_choice(table, grid, params=config.STAGE2) -> dict`: the same over all 8.
- `edge_flags(setting, params) -> list[str]` (grid edges, minus bound parameters) and
  `bound_flags(setting, params) -> list[str]` (held at the largest value the cap allows).
- `nested_result(traces, recordings, choices, grid) -> loao.CVResult`: the evaluation
  animals' full metrics under their fold choices, with no traces.
- `check_provisional(table, grid, logged_per_animal) -> list[str]`: mismatches with the
  source run's logged event metrics. An empty list means SC-002 holds.
- `per_animal_at(table, setting_id) -> pl.DataFrame`: one setting's rows as a per-animal
  table with `REPORTED` = the headlines, event F1, `burden_error_eph` and
  `abs_burden_error_eph` (used for the
  provisional results).
- `candidate_record(candidate, table, choices, frozen, definition, *, seconds,
  source_experiment, score_table_run_id=None, params=None) -> (params, tags, artifacts,
  metrics)`: what `tracking.log_cv` logs
  for a candidate run (run-record.md).
- `paired_test(a, b) -> dict`: research R8. `a` and `b` map animal ID to value; they are
  matched by ID, and different animal sets are refused.
- `select_pipeline(nested, frozen=None) -> dict`: data-model "Selection", research R9.
  `nested` and `frozen` are keyed by candidate name. The caller adds `chosen_run_id` and
  `outcome`.
- `top3_outcome(nested, selection) -> str`.
- `comparisons(provisional, nested, selection) -> pl.DataFrame` and
  `two_by_two(...) -> pl.DataFrame`: data-model; research R10.

## tracking (changed)

- `log_cv`: if `result.traces` has no entry for an animal, its child logs no
  `trace.parquet`. Everything else is unchanged.
- `STAGE2_FEATURE = "004-catboost-stage2-search"`.
- `log_stage2_summary(selection, comparisons, two_by_two, rankings, settings) -> str`.
- `find_stage2_summary(selection_hash, run_ids) -> str | None`: an existing summary with
  the same grid, bridge cap and candidates.
- `find_stage2_score_table(source_run_id, grid_hash) -> str | None`: the earliest finished
  candidate stage-2 run that scored this grid for this source run, whose score table can
  be reused (research R4b).
