"""One 8-fold LOAO run of the baseline, logged to MLflow (spec US2, US3; contracts/cli.md).

Uses training-split recordings only. A fold whose AUPRC does not beat prevalence is printed
as a finding (SC-005); it does not fail the run.
"""

import sys
import time

import polars as pl

from mouse_seizure import baseline, config, loao, prepare, tracking
from mouse_seizure.windows import window_table


def settings(manifest: dict) -> dict:
    """Every setting that defines the run (contracts/run-record.md, parent params)."""
    totals = prepare.dataset_totals(manifest, "train")
    return {
        "target_fs": config.TARGET_FS,
        "bandpass_low": config.BANDPASS[0],
        "bandpass_high": config.BANDPASS[1],
        "filter_order": config.FILTER_ORDER,
        "notch": "none",
        "window_s": config.WINDOW_S,
        "step_s": config.STEP_S,
        "label_rule": "majority",
        "descriptors": ",".join(config.DESCRIPTORS),
        "classifier": "logistic_regression",
        "scaler": "standard",
        **config.BASELINE,
        "threshold": config.THRESHOLD,
        "merge_gap_s": config.MERGE_GAP_S,
        "min_duration_s": config.MIN_DURATION_S,
        "trace_fs": config.TRACE_FS,
        **{f"scoring.{k}": v for k, v in config.SCORING.as_dict().items()},
        "cache_key": manifest["cache_key"],
        "n_animals": totals["animals"],
        "n_recordings": totals["recordings"],
        "train_hours": round(totals["hours"], 3),
    }


def main() -> int:
    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    recordings = prepare.load_recordings("train", manifest)
    tables = {r.recording_id: window_table(r)[0] for r in recordings if not r.excluded}
    result = loao.run(recordings, tables, baseline.fit_fold)

    print("evaluation_animal  sensitivity  FA/h     AUPRC   prevalence")
    for row in result.per_animal.iter_rows(named=True):
        flag = (
            ""
            if row["auprc_beats_prevalence"]
            else "  <- AUPRC <= prevalence (SC-005 finding)"
        )
        print(
            f"{row['evaluation_animal']:<18} {row['event_sensitivity']:>11.3f}"
            f"  {row['false_alarms_per_hour']:>7.2f}  {row['auprc']:>6.3f}"
            f"  {row['prevalence']:>10.4f}{flag}"
        )
    with pl.Config(tbl_rows=-1, float_precision=4):
        print(result.summary)
    if result.excluded:
        print(f"excluded (shorter than one window): {', '.join(result.excluded)}")

    tracking.open_experiment("e2e-skeleton")
    run_id = tracking.log_cv(result, settings(manifest), feature="001-e2e-skeleton")
    print(f"\nparent run {run_id}  ({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
