# Contract: library interfaces (new and changed)

The signatures here are indicative. The names and the role of each argument are binding.

## config (additions)

- `STAGE2`: a frozen dataclass:

  | field | value |
  |---|---|
  | `experiment` | `"catboost-stage2"` |
  | `onsets` | `(0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)` |
  | `drops` | `(0.0, 0.1, 0.2, 0.3)` |
  | `min_continuation` | `0.10` |
  | `smooth_s` | `(0.0, 1.0, 2.0)` |
  | `merge_gap_s` | `(0.5, 1.0, 2.0, 3.0)` |
  | `min_duration_s` | `(0.5, 1.0, 1.5, 2.0, 3.0)` |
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

- `grid_definition() -> dict` and `grid_hash() -> str` (data-model "Setting grid").
- `setting_grid() -> list[PostProcessing]`, where the index is `setting_id`.
- `load_candidate(candidate, recordings) -> pl.DataFrame`: its traces. Raises `ValueError`
  naming the run unless they cover exactly the usable training recordings.
- `score_table(traces, recordings, grid) -> pl.DataFrame` (data-model). It caches each
  recording's grid trace and smoothed versions, and the hysteresis runs per (smoothing,
  onset, continuation) (research R6).
- `choose(table, animals) -> tuple[int, float, int]`: the best `setting_id` by mean event
  F1 over `animals`, its mean, and the number tied. Lowest index wins ties.
- `fold_choices(table, animals) -> pl.DataFrame`: one row per evaluation animal, from
  `choose` over the other 7, with edge flags.
- `frozen_choice(table, grid) -> dict`: `choose` over all 8.
- `edge_flags(setting) -> list[str]`.
- `nested_result(traces, recordings, choices, grid) -> loao.CVResult`: the evaluation
  animals' full metrics under their fold choices, with no traces.
- `check_provisional(table, grid, logged_per_animal) -> list[str]`: mismatches with the
  source run's logged event metrics. An empty list means SC-002 holds.
- `paired_test(a, b) -> dict`: research R8. `a` and `b` are per-animal values in the same
  animal order.
- `select_pipeline(nested: dict[str, pl.DataFrame]) -> dict`: data-model "Selection",
  research R9.
- `top3_outcome(nested, selection) -> str`.
- `comparisons(provisional, nested, selection) -> pl.DataFrame` and
  `two_by_two(...) -> pl.DataFrame`: data-model; research R10.
- `verdict(comparisons, selection) -> str`.

## tracking (changed)

- `log_cv`: if `result.traces` has no entry for an animal, its child logs no
  `trace.parquet`. Everything else is unchanged.
- `STAGE2_FEATURE = "004-catboost-stage2-search"`.
- `log_stage2_summary(selection, comparisons, two_by_two, rankings, settings) -> str`.
- `find_stage2_summary(grid_hash, run_ids) -> str | None`: an existing summary with the
  same grid and candidates.
