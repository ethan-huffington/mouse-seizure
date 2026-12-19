# Contract: commands

## `experiments/unet_loao.py`

```bash
caffeinate -s uv run python experiments/unet_loao.py [--seed N] [--folds ANIMAL,...] [--compare-to RUN] [--force]
```

- `--seed` (default 0): the run seed. Seed 0 is the U-Net's result; seed 1 measures
  spread (FR-011).
- `--folds`: evaluate only these animals (each still trains on its 7 others). For the
  one-fold reproduction check (SC-003). The other folds predict zeros without training.
  A partial run is printed, not logged.
- `--compare-to`: with `--folds`, compare the trained folds' traces with that parent run's
  and print SC-003 PASS/FAIL (exit 1 on FAIL).
- `--force`: log a new run even if a finished run with the same settings hash exists.

Behaviour:
1. Loads the training-split recordings only.
2. Builds the bin tables, then runs `loao.run(..., window_s=config.TRACE_BIN_S)` with
   `unet.make_fit_fold`.
3. Prints per fold: training time, final loss, AUPRC against prevalence, and the headline
   metrics; then the mean ± SD summary.
4. Logs to experiment `unet-loao` (see [run-record.md](run-record.md)) and prints the
   parent run ID.

Before any training, if a finished parent run with the same settings hash exists, prints
its ID and exits 0 (unless `--force`). Exit 1 on a non-finite loss, naming fold and step.

## `experiments/unet_compare.py`

```bash
uv run python experiments/unet_compare.py [--seed0 RUN] [--seed1 RUN]
```

- Defaults: the earliest finished `unet-loao` parent runs with seed 0 and seed 1.
- Reads per-animal metrics of the two U-Net runs and of CatBoost runs `b2ed33ac…` (002)
  and `5620feb8…` (configuration 26).
- Prints three comparison blocks (FR-010, FR-011), each metric with means, difference
  and p, marking p ≥ 0.05 "inside the noise"; then the U-Net's per-fold AUPRC against
  prevalence (diagnostic, FR-012).
- Logs one comparison run (see [run-record.md](run-record.md)). With seed 1 missing, it
  runs the CatBoost comparisons only and says so.
