# Contract: library interfaces (new and changed)

The signatures here are indicative. The names and the role of each argument are binding.

## config (additions)

- `UNetParams`, `UNET = UNetParams()`: see [data-model.md](../data-model.md) "UNetParams".
- `UNET_EXPERIMENT = "unet-loao"`.
- `TRACE_BIN_S = 0.1`: width of a U-Net trace row; `round(TARGET_FS × TRACE_BIN_S)` = 40
  samples per bin.

## events (changed)

- `trace_on_grid(start_s, probability, duration_s, window_s: float = config.WINDOW_S)`:
  each row covers `round(window_s × TRACE_FS)` grid bins from its start. Default output is
  bit-identical to before.
- `form_events(start_s, probability, duration_s, setting=PROVISIONAL, window_s: float = config.WINDOW_S)`.

## loao (changed)

- `run(recordings, tables, fit_fold, window_s: float = config.WINDOW_S) -> CVResult`:
  passes `window_s` to `form_events`. Nothing else changes.

## unet (new)

- `UNet1D(widths, kernel)`: `torch.nn.Module`; input `(batch, 1, n)`, output logits
  `(batch, n)`; `n` divisible by `2 ** len(widths)`.
- `dice_bce_loss(logits, target, bce_weight, smooth) -> Tensor`.
- `SegmentSampler(recordings, segment_n, positive_fraction, rng)`:
  - `recordings` are training-split `Recording`s; their IDs are kept in
    `sampler.recording_ids`.
  - Event onsets come from `Recording.events` (seconds → samples).
  - `draw(batch) -> (x: float32 (batch, segment_n), y: float32 (batch, segment_n))`.
  - Raises `ValueError` for a test-split recording or one shorter than a segment.
- `train(model, sampler, params, device) -> pl.DataFrame`: the training record; raises
  `FloatingPointError` naming the step on a non-finite loss.
- `predict_samples(model, signal, params, device) -> ndarray[float32]`: one probability
  per sample, by overlapping pieces (research R3).
- `bin_mean(values, bin_n) -> ndarray`: mean over consecutive `bin_n`-sample bins; the
  last bin averages what it has.
- `bin_table(rec) -> pl.DataFrame`: the bin table of [data-model.md](../data-model.md).
- `pick_device() -> torch.device`: MPS if available, else CPU.
- `make_fit_fold(recordings, *, seed, params=config.UNET, device=None) -> FitFold`:
  - The returned `fit_fold(fold, training_tables)` looks up each training table's
    recording by `recording_id` and trains a fresh model with the fold's seed.
  - Fold seed: `seed × 1000 + index of the evaluation animal in sorted order`; it seeds
    both torch and the sampler's generator.
  - `FoldFit.predict(table)` predicts the table's recording and returns `bin_mean` of its
    per-sample probabilities, one value per row.
  - Artifacts: `training_record`. Params and metrics: data-model "Fold fit".
- `fold_seed(seed, fold) -> int`.
- `compare_per_animal(a, b, metrics) -> pl.DataFrame`: `stage2.paired_test` per metric on
  two per-animal tables matched by animal, plus `max_abs_animal_diff`.

## tracking (additions)

- `find_cv_run(experiment: str, settings_hash: str) -> str | None`: the earliest FINISHED
  `cv_parent` run in `experiment` whose `settings_hash` param matches.
- `load_per_animal(run_id: str) -> pl.DataFrame`: the run's `per_animal_metrics.parquet`.
- `log_table_run(run_name, tables, *, params, metrics, tags) -> str`: one run holding the given tables as
  Parquet artifacts (used for the comparison run).
