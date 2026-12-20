# Contract: commands

## `experiments/unet_search.py`

```bash
caffeinate -s uv run python experiments/unet_search.py [--limit N]
```

One chunk: creates the study on first use, resumes afterwards; stops at the 40-configuration
or 14 h cap, or after 6 h in this invocation. Prints one line per configuration (fold
means, score, minutes, best so far) and at the end the budget, the top 3, the untuned
recipe's score and the U-Net hours to date. `--limit N`: at most N configurations this
chunk (smoke runs). Exit codes as feature 003's `catboost_search.py` (0, 1 refused, 2 no
configuration completed, 130 interrupted).

## `experiments/unet_finals.py`

```bash
caffeinate -s uv run python experiments/unet_finals.py [--dry-run]
```

Refuses unless the search budget is spent and a configuration completed. Prints each top
configuration's estimated final cost and the projected U-Net total; refuses (exit 1) if it
exceeds 24 h. `--dry-run` prints the estimate only. Otherwise runs the top 3 (skipping
finished ones), prints per-fold results and a table beside feature 005's untuned run.
