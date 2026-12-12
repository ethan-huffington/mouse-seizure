"""One 8-fold LOAO run of screening + CatBoost, logged to MLflow (002 US2-US4; contracts/cli.md).

Uses training-split recordings only. A fold whose AUPRC does not beat prevalence, or a
drift probe that reaches the vote threshold, is printed and logged as a finding; neither
fails the run.
"""

import dataclasses
import os
import sys
import time

import polars as pl

from mouse_seizure import catboost_model, config, features, loao, prepare, tracking

EXPERIMENT = "catboost-features"
FEATURE = "002-catboost-features"


def selection_stability(result: loao.CVResult) -> pl.DataFrame:
    """Folds (0-8) in which each candidate was selected, from the screening tables."""
    screens = pl.concat(a["screening"] for a in result.fold_artifacts.values())
    selected = (
        screens.filter(~pl.col("is_probe"))
        .group_by("evaluation_animal", "feature")
        .agg(pl.col("relevant").sum().alias("votes"))
        .filter(pl.col("votes") >= config.SCREENING.min_votes)
        .group_by("feature")
        .agg(pl.len().cast(pl.Int64).alias("folds_selected"))
    )
    registry = pl.DataFrame(
        {
            "feature": [f.name for f in features.REGISTRY],
            "family": [f.family for f in features.REGISTRY],
        }
    )
    return (
        registry.join(selected, on="feature", how="left")
        .with_columns(pl.col("folds_selected").fill_null(0))
        .select("feature", "family", "folds_selected")
    )


def settings(manifest: dict, result: loao.CVResult) -> dict:
    """Every setting that defines the run (contracts/run-record.md, parent params)."""
    totals = prepare.dataset_totals(manifest, "train")
    trees = sorted({p["tree_count"] for p in result.fold_params.values()})
    screening = config.SCREENING.as_dict()
    return {
        "target_fs": config.TARGET_FS,
        "bandpass_low": config.BANDPASS[0],
        "bandpass_high": config.BANDPASS[1],
        "filter_order": config.FILTER_ORDER,
        "notch": "none",
        "window_s": config.WINDOW_S,
        "step_s": config.STEP_S,
        "label_rule": "majority",
        "model": "catboost",
        "catboost.random_seed": config.CATBOOST["random_seed"],
        # CatBoost resolves -1 to every core; the result is reproducible on this machine.
        "catboost.thread_count": os.cpu_count()
        if config.CATBOOST["thread_count"] == -1
        else config.CATBOOST["thread_count"],
        "catboost.iterations": ",".join(trees),
        "class_weights": "none",
        "features_version": config.FEATURES_VERSION,
        "n_candidate_features": len(features.FEATURE_NAMES),
        "candidate_features": ",".join(features.FEATURE_NAMES),
        **{f"screening.{k}": v for k, v in screening.items()},
        "screening.sample": "local_matched",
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
    tables = {
        r.recording_id: features.feature_table(r)[0]
        for r in recordings
        if not r.excluded
    }
    print(f"feature tables ready ({time.perf_counter() - t0:.0f} s)", flush=True)
    result = loao.run(recordings, tables, catboost_model.fit_fold)

    n_selected = [int(result.fold_params[a]["n_selected"]) for a in result.fold_params]
    probe_failures = [
        result.fold_metrics[a]["probe_failures"] for a in result.fold_metrics
    ]

    print("evaluation_animal  n_sel  probes  sensitivity  FA/h     AUPRC   prevalence")
    for row in result.per_animal.iter_rows(named=True):
        animal = row["evaluation_animal"]
        probes = int(result.fold_metrics[animal]["probe_failures"])
        flags = []
        if not row["auprc_beats_prevalence"]:
            flags.append("AUPRC <= prevalence (SC-005 finding)")
        if probes:
            flags.append(f"{probes} probe(s) passed screening (finding)")
        print(
            f"{animal:<18} {result.fold_params[animal]['n_selected']:>5}  {probes:>6}"
            f"  {row['event_sensitivity']:>11.3f}  {row['false_alarms_per_hour']:>7.2f}"
            f"  {row['auprc']:>6.3f}  {row['prevalence']:>10.4f}"
            + (f"  <- {'; '.join(flags)}" if flags else "")
        )

    stability = selection_stability(result)
    with pl.Config(tbl_rows=-1, float_precision=4):
        print(
            stability.sort(
                "folds_selected", "family", "feature", descending=[True, False, False]
            )
        )
        print(result.summary)
    if result.excluded:
        print(f"excluded (shorter than one window): {', '.join(result.excluded)}")

    tracking.open_experiment(EXPERIMENT)
    run_id = tracking.log_cv(
        result,
        settings(manifest, result),
        feature=FEATURE,
        extra_artifacts={
            "candidate_features": [dataclasses.asdict(f) for f in features.REGISTRY],
            "selection_stability": stability,
        },
        extra_metrics={
            "n_selected_mean": sum(n_selected) / len(n_selected),
            "n_selected_min": min(n_selected),
            "n_selected_max": max(n_selected),
            "probe_failures_total": sum(probe_failures),
        },
    )
    print(f"\nparent run {run_id}  ({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
