"""One 8-fold LOAO run of screening + CatBoost, logged to MLflow (002 US2-US4; contracts/cli.md).

Uses training-split recordings only. A fold whose AUPRC does not beat prevalence, or a
drift probe that reaches the vote threshold, is printed and logged as a finding; neither
fails the run.
"""

import sys
import time

import polars as pl

from mouse_seizure import (
    catboost_model,
    catboost_report,
    features,
    loao,
    prepare,
    tracking,
)

EXPERIMENT = "catboost-features"
FEATURE = "002-catboost-features"


def main() -> int:
    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    recordings = prepare.load_recordings("train", manifest)
    tables = {
        r.recording_id: features.feature_table(r)[0]
        for r in recordings
        if not r.excluded
    }
    print(f"feature tables ready ({time.perf_counter() - t0:.0f} s)", flush=True)
    result = loao.run(recordings, tables, catboost_model.fit_fold)

    catboost_report.print_folds(result)
    stability = catboost_report.selection_stability(result)
    with pl.Config(tbl_rows=-1, float_precision=4):
        print(
            stability.sort(
                "folds_selected", "family", "feature", descending=[True, False, False]
            )
        )
        print(result.summary)
    if result.excluded:
        print(f"excluded (shorter than one window): {', '.join(result.excluded)}")

    artifacts, metrics = catboost_report.log_extras(result, stability)
    tracking.open_experiment(EXPERIMENT)
    run_id = tracking.log_cv(
        result,
        catboost_report.run_settings(manifest, result),
        feature=FEATURE,
        extra_artifacts=artifacts,
        extra_metrics=metrics,
    )
    print(f"\nparent run {run_id}  ({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
