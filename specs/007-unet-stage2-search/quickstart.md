# Quickstart: U-Net stage-2 search

Prerequisites: feature 005's run `ff8b2e54…` and feature 006's finals `eb9be498…`,
`21141b73…` and `8dd383f8…` are in the MLflow store, along with feature 004's summary
`57893aad…`.

```bash
uv run pytest                                              # existing stage-2 tests pass unchanged
uv run python experiments/check_stage2.py catboost         # SC-003: CatBoost reproduces (minutes)
caffeinate -s uv run python experiments/unet_stage2.py     # about 2 h; logs to unet-stage2
uv run python experiments/check_stage2.py nested <SUMMARY> # SC-001
uv run python experiments/unet_stage2.py                   # prints "already done", recomputes nothing
uv run python experiments/make_search_figures.py           # page figures; rerun → page unchanged (SC-010)
```

Expected:

- **During the run.** Every candidate prints "provisional check passed" (SC-002) and its
  trace width (0.1 s).
- **Selection.** The summary names one chosen candidate and its frozen setting (SC-009),
  and prints any edge or cap flags (SC-008).
- **Cross-model table.** It is headed as reporting only. It carries p-values and no
  AUPRC row.
- **Grid.** `grid_hash` and `selection_hash` on the summary equal CatBoost summary
  `57893aad…`'s (FR-004, FR-005).
