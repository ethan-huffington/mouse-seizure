# Quickstart: validate the end-to-end skeleton

Runnable checks that prove the feature works. Details of interfaces and tables are in
[contracts/](contracts/) and [data-model.md](data-model.md).

## Prerequisites

- The raw dataset is in `data/raw/`: 40 `DayN_Mx.mat` training files and 10
  `20240209_Mx_MAT.mat` test files, about 18 GB.
- `mlflow` has been added as a dependency (`uv add mlflow`), as part of this feature's
  tasks.
- Optional: v1 caches in `data/interim/{features,features_causal,signal}` (7.7 GB) are
  not used. Delete them by hand to free space.

## 1. Tests and lint

```bash
uv run pytest
ruff check --fix && ruff format
```

Expected: all tests pass. Tests that need the cache skip until step 2 has run. The scoring
test asserts the rodent-scale parameters (Principle IV). The LOAO test asserts that
test-split input is rejected (SC-006).

## 2. Prepare the recordings (US1)

```bash
caffeinate -i uv run python experiments/prepare_data.py
```

Expected: exit code 0, and the training totals block reads **40 recordings, 8 animals,
22,570 events, 962.2 h** (SC-001). The test block lists 10 recordings, 10 animals, and the
count of trailing truncated events dropped. No excluded recordings are expected.

Run the command again. Every recording should report `cached`, and it should finish in
seconds (US1 scenario 4). `uv run pytest tests/test_dataset_totals.py` now runs instead of
skipping.

## 3. Run the LOAO skeleton (US2)

```bash
caffeinate -i uv run python experiments/skeleton_loao.py
```

Expected:

- 8 fold lines, one per `train_M*` evaluation animal, then a mean ± SD table over n = 8.
- Wall time under 30 min (SC-002).
- Each fold line shows AUPRC against prevalence. A fold where AUPRC ≤ prevalence is a
  finding to report, not a failure (SC-005).

## 4. Inspect the run record (US3)

```bash
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
```

In experiment `e2e-skeleton`, check:

- 1 parent run with 8 nested children.
- The parent has `*_mean`, `*_sd` and `*_n` metrics, every setting as params,
  `git_commit` and `git_dirty`.
- Each child holds `trace.parquet` and `events.parquet`.

See [contracts/run-record.md](contracts/run-record.md) for the full layout.

## 5. Reproducibility (SC-004) and dirty-tree flag (US3 scenario 3)

- Run step 3 again with no code change. Every metric in the new parent run equals the
  previous one exactly.
- Make a trivial uncommitted edit (e.g. a comment), run step 3, and confirm
  `git_dirty = true` on the parent and children. Revert the edit.
