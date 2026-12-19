# Data model: U-Net LOAO baseline

## UNetParams (`config.UNET`)

A frozen dataclass. Every value is fixed before any run (FR-002); the stage-1 search
(006) will vary them.

| field | value | meaning |
|---|---|---|
| `widths` | (16, 32, 64, 128) | encoder channel widths; the bottleneck is twice the last |
| `kernel` | 9 | convolution kernel, samples; odd |
| `segment_s` | 20.0 | training segment length (8,000 samples) |
| `positive_fraction` | 0.5 | share of segments drawn to contain an annotated event |
| `batch_size` | 16 | segments per step |
| `steps` | 2500 | training steps per fold; no early stopping (FR-003) |
| `max_lr` | 2e-3 | one-cycle peak learning rate |
| `weight_decay` | 1e-4 | AdamW |
| `bce_weight` | 0.5 | loss = `bce_weight` × BCE + (1 − `bce_weight`) × soft Dice |
| `dice_smooth` | 1.0 | soft-Dice smoothing |
| `piece_n` | 8192 | prediction piece, samples; divisible by 2^len(widths) |
| `margin_n` | 1024 | samples discarded at each side of a piece |
| `predict_batch` | 32 | pieces per forward pass |
| `log_every` | 25 | steps between training-record rows |

Validation: `widths` non-empty, positive and increasing; `kernel` odd;
`0 ≤ positive_fraction ≤ 1`; `0 < bce_weight ≤ 1`; `piece_n`, `margin_n` and the segment's
sample count divisible by `2 ** len(widths)` (so pieces align with the pooling grid);
`0 ≤ 2 × margin_n < piece_n`; counts ≥ 1.

`as_dict()` returns the logged parameters (tuples joined as strings).

## Bin table (one per recording)

The U-Net's per-recording table, passed to `loao.run` in place of a window table.

| column | type | rule |
|---|---|---|
| `recording_id` | String | the recording |
| `animal_id` | String | its animal |
| `start_s` | Float64 | `k × 0.1` for bin `k = 0 … ceil(n_samples / 40) − 1` |
| `label` | Int8 | 1 when more than half of the bin's samples are annotated (more than 20 of 40; the partial last bin, more than half of the samples it has) |

## Trace (logged, one per child run)

The existing trace layout (002 data-model), one row per bin:
`recording_id`, `animal_id`, `start_s`, `probability` (Float32, mean of the bin's
per-sample probabilities; the partial last bin averages the samples it has), `label`.
The width of a row is the parent run's `trace_window_s` param (0.1 for this feature; a
missing param means 2.0, the window width, for older runs).

## Training record (logged, one per child run, `training_record.parquet`)

| column | type | meaning |
|---|---|---|
| `step` | Int64 | 1-based step, every `log_every` steps and the last |
| `loss` | Float64 | mean training loss over the steps since the previous row |
| `lr` | Float64 | learning rate at that step |

## Fold fit (per child run)

- params: `training_recordings` (comma-separated recording IDs the sampler could draw
  from), `fold_seed`, `device`.
- metrics: `final_loss` (last row's loss), `train_seconds`, `predict_seconds`,
  `n_parameters`.

## Comparison row (`comparisons.parquet`, comparison run)

| column | type | meaning |
|---|---|---|
| `comparison` | String | `unet_vs_catboost_untuned`, `unet_vs_catboost_c26`, `seed1_vs_seed0` |
| `metric` | String | one of the nine FR-010 metrics |
| `mean_a`, `mean_b`, `mean_diff` | Float64 | mean over the 8 animals; diff = a − b |
| `n_nonzero` | Int64 | animals with a non-zero difference |
| `statistic`, `p` | Float64 | Wilcoxon signed-rank (`stage2.paired_test`) |
| `run_a`, `run_b` | String | the source parent-run IDs |

For the seed comparison the same table also carries, per metric, the largest per-animal
absolute difference (`max_abs_animal_diff`); it is null for the model comparisons.
