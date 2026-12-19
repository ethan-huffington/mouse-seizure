# Quickstart: validate the U-Net LOAO baseline

Interfaces: [contracts/](contracts/). Table layouts: [data-model.md](data-model.md).

## Prerequisites

Feature 001's prepared cache (`data/interim/prepared/`) and the MLflow store with
CatBoost runs `b2ed33ac…` (002) and `5620feb8…` (003, configuration 26).

## 1. Tests and lint

```bash
uv run pytest
ruff check --fix && ruff format
```

Expected: everything passes, including the new `tests/test_unet.py`:

| check | what it asserts |
|---|---|
| shapes | logits have the input's length; odd lengths are refused |
| seams | piecewise prediction equals a single pass to float tolerance |
| binning | bin means and majority labels, including a partial last bin |
| sampler | about half the segments overlap an event; only training recordings are drawn |
| determinism | two CPU trainings with one seed give identical traces |
| leakage | `fit_fold` never draws from the evaluation animal |
| event formation | `window_s = 2` is unchanged; 0.1 s rows map one-to-one onto the grid |

## 2. CatBoost regression (SC-006)

Re-score run `b2ed33ac`'s logged traces with the changed event formation and compare with
its logged events and per-animal metrics. Expected: identical.

## 3. U-Net LOAO, seed 0 (US1)

```bash
caffeinate -s uv run python experiments/unet_loao.py --seed 0
```

Expected: under 90 min (SC-001); every fold's AUPRC above prevalence (SC-004, else a
reported finding); a parent run ID. Rerunning prints that run and exits.

## 4. Seed 1 and comparisons (US2, US3)

```bash
caffeinate -s uv run python experiments/unet_loao.py --seed 1
uv run python experiments/unet_compare.py
```

Expected: three comparison blocks, every row with a p-value (SC-007), and a logged
comparison run.

## 5. One-fold reproduction (SC-003) and leakage (SC-002)

```bash
uv run python experiments/unet_loao.py --seed 0 --folds train_M1
```

Compare its trace with the seed-0 run's `train_M1` trace: identical. The leakage check
reads every child's `training_recordings` param: none belongs to the evaluation animal or
the test split.

## 6. Traces reload (SC-005)

`tracking.load_traces(<seed-0 run>)` returns 40 recordings, each with
`ceil(n_samples / 40)` rows, and the parent run carries `trace_window_s = 0.1`.
