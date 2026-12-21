# Quickstart: Final write-up pages

Prerequisites: the MLflow store with runs from features 004–008, and the prepared-data
cache.

1. Generate the blocks: `uv run python experiments/make_writeup.py`. Each page's line
   says it changed the first time.
2. Run it again; every page should report "unchanged" (SC-003).
3. Run the check: `uv run python experiments/make_writeup.py --check`. It should exit 0,
   with 0 unresolved run IDs (SC-002).
4. Run the page tests: `uv run pytest tests/test_writeup.py`. They cover the links,
   stylesheet, navigation, placeholders and forbidden words, and the planted faults
   (SC-004).
5. Open `docs/index.html` in a browser. The headline tiles show U-Net c27 0.958 / 4.4 and
   CatBoost c26 0.906 / 23.9, and the navigation reaches all five pages.
6. Run `git diff docs/metrics.html docs/search-strategy.html`. It should show only the
   navigation bar and the status line (SC-007).
