# Library contract: U-Net stage-2 search

Changes to `src/mouse_seizure/`. Every function in feature 004's library contract keeps
its signature and behaviour when called without the new arguments.

## config

- `Candidate.model: str = "catboost"`. The new field comes last, so existing positional
  constructions are unchanged.
- `UNET_STAGE2: Stage2Params`: `replace(STAGE2, experiment="unet-stage2",
  reference="c27")`.
- `UNET_CANDIDATES: tuple[Candidate, ...]`, the four rows in data-model.md, each with
  `model="unet"`.
- `CATBOOST_STAGE2_SUMMARY = "57893aad8b034010b75610bd9bc8b35b"`.

## stage2

- `candidate_window_s(candidate) -> float`. Raises `ValueError` for a U-Net run without
  `trace_window_s`.
- `score_table(traces, recordings, grid, progress=None, *, window_s=config.WINDOW_S)`.
- `nested_result(traces, recordings, choices, grid, *, window_s=config.WINDOW_S)`.
- `Stage2Definition` (frozen dataclass, data-model.md); `catboost_definition()`,
  `unet_definition()`.
- `rule_text(definition=None) -> str`. For CatBoost it returns the old `RULE` exactly.
  `RULE` stays as CatBoost's constant.
- `select_pipeline(nested, frozen=None, candidates=None, params=None, rule=None)`. When
  `rule` is None the rule text comes from `rule_text()` with the given candidates and
  params.
- `comparisons(provisional, nested, selection, candidates=None, contrasts=None)`. When
  `contrasts` is None, CatBoost's class-weights contrast is derived as before.
- `rankings_table(nested, candidates=None) -> pl.DataFrame` (moved from the script).
- `load_family_nested(summary_run_id) -> tuple[str, str, pl.DataFrame]` returns the chosen
  candidate's name, its run ID and its nested per-animal table.
- `cross_model(a_name, a_nested, b_name, b_nested, alpha) -> pl.DataFrame` (data-model
  "Cross-model row").

## stage2_cli

- `main(definition: Stage2Definition, argv: list[str] | None = None) -> int`. Flags
  `--force` and `--rescore`, exit codes as in feature 004's CLI contract.

## tracking

- `find_stage2_summary(selection_hash, run_ids, experiment=config.STAGE2.experiment)`.
- `find_stage2_score_table(source_run_id, grid_hash, experiment=config.STAGE2.experiment)`.
- `log_stage2_summary(selection, comparisons, two, rankings, settings, *,
  feature=STAGE2_FEATURE, extra_tables=None)`. `extra_tables`, for example
  `{"cross_model": df}`, are logged as parquet.
