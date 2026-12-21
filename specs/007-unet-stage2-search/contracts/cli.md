# CLI contract: U-Net stage-2 search

## `experiments/unet_stage2.py [--force] [--rescore]`

Runs stage 2 on `config.UNET_CANDIDATES` and logs the results to experiment
`unet-stage2`. It behaves like `catboost_stage2.py`, which is feature 004's CLI contract,
plus the following:

- **Header.** It prints each candidate's trace width.
- **Cross-model section.** After the summary it prints the cross-model table, headed
  "reporting only: does not choose a model family".
- **Exit codes.** 0 means done or already done. 1 means a candidate has no run ID or no
  trace width, its traces are incomplete, or the provisional check failed.

## `experiments/catboost_stage2.py [--force] [--rescore]`

Unchanged behaviour. It is now a wrapper around `stage2_cli.main(catboost_definition())`.

## `experiments/check_stage2.py`

| Subcommand | Checks | Logs |
|---|---|---|
| `catboost` | SC-003: sampled rescoring against the logged score tables, then every downstream artifact of summary `57893aad…` recomputed and compared exactly | nothing |
| `nested SUMMARY_RUN` | SC-001: for each candidate and fold, corrupting the evaluation animal's score rows leaves the fold's choice unchanged | nothing |

Each subcommand prints `SC-00x PASS` or `FAIL` with the mismatches, and exits with code
0 or 1 to match.

## `experiments/make_search_figures.py`

Also regenerates the `unet-stage2-threshold` figure from the latest U-Net stage-2 summary.
If no summary exists yet, it keeps the placeholder.
