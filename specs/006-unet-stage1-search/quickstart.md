# Quickstart: validate the U-Net stage-1 search

Interfaces: [contracts/](contracts/). Layouts: [data-model.md](data-model.md).

1. **Tests and lint**: `uv run pytest`; `ruff check --fix && ruff format`. Feature 003's
   search tests pass unchanged; the new tests run a tiny U-Net search on synthetic animals
   (folds never train on held-out animals; deterministic; resumable; pruning).
2. **Feature 005 unchanged**: `uv run python experiments/unet_loao.py --seed 0` prints
   "already done" (the settings hash did not move).
3. **Smoke**: `uv run python experiments/unet_search.py --limit 1` on a scratch copy of the
   stores runs the untuned recipe through the 4 folds (about 30 min).
4. **Search**: `caffeinate -s uv run python experiments/unet_search.py`, repeated until the
   budget is spent (3 chunks expected).
5. **Finals**: `uv run python experiments/unet_finals.py --dry-run`, then without
   `--dry-run`.
6. **Checks**: `experiments/check_unet.py leakage RUN` and `traces RUN` on each final;
   `unet_loao.py`-style one-fold reproduction of one final (SC-005).
