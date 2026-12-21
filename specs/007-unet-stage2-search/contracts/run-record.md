# Run-record contract: U-Net stage-2 search

Experiment `unet-stage2`. The layout is feature 004's run-record contract, with these
differences.

## Candidate run (`run_kind = cv_parent`, 8 `cv_fold` children)

- **Tag `feature`.** `007-unet-stage2-search`.
- **Unchanged params, tags, artifacts and metrics.** Everything in 004's candidate run
  stays as it was, including `source_run_id`, `score_table` and `fold_choices`.
- **Extra param `trace_window_s`.** The width the traces were read at.
- **Extra param `model`.** The model family, `unet`.

## Summary run (`run_kind = stage2_summary`)

- **Tag `feature`.** `007-unet-stage2-search`.
- **Params.** `rule` names configuration 27 (c27). `reference = c27`. The
  `candidate.<name>` and `stage2.<name>` run IDs are present, along with `grid_hash`,
  `bridge_cap_s` and `selection_hash`. The last three equal CatBoost's summary values.
- **Extra param `compare_summary_run_id`.** The CatBoost summary run.
- **Artifacts.** As in 004: `selection.json`, `comparisons.parquet`,
  `two_by_two.parquet` and `rankings.parquet`.
- **Extra artifact `cross_model.parquet`.** The cross-model rows.
- **Comparisons table.** It has no `class_weights` rows.
