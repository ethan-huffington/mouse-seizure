"""Reporting and run settings shared by the feature model's LOAO commands.

Used by ``experiments/catboost_loao.py`` (feature 002, default settings) and
``experiments/catboost_finals.py`` (feature 003, tuned settings), so both print and log a
run the same way.
"""

import dataclasses
import os

import polars as pl

from mouse_seizure import config, features, prepare
from mouse_seizure.loao import CVResult


def selection_stability(result: CVResult) -> pl.DataFrame:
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


def run_settings(manifest: dict, result: CVResult, params: dict | None = None) -> dict:
    """Every setting that defines a run (002 and 003 contracts/run-record.md).

    With ``params=None`` this is exactly feature 002's parent params. Tuned settings are
    added as ``catboost.<setting>``.
    """
    totals = prepare.dataset_totals(manifest, "train")
    trees = sorted({p["tree_count"] for p in result.fold_params.values()})
    screening = config.SCREENING.as_dict()
    out = {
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
    if params:
        for key, value in params.items():
            out[f"catboost.{key}"] = value
        out["class_weights"] = params.get("auto_class_weights") or "none"
    return out


def print_folds(result: CVResult) -> None:
    """One line per fold; SC-005 misses and probe failures are flagged as findings."""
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


def log_extras(result: CVResult, stability: pl.DataFrame) -> tuple[dict, dict]:
    """``(extra_artifacts, extra_metrics)`` for ``tracking.log_cv`` (002 contract)."""
    n_selected = [int(result.fold_params[a]["n_selected"]) for a in result.fold_params]
    probe_failures = [
        result.fold_metrics[a]["probe_failures"] for a in result.fold_metrics
    ]
    artifacts = {
        "candidate_features": [dataclasses.asdict(f) for f in features.REGISTRY],
        "selection_stability": stability,
    }
    metrics = {
        "n_selected_mean": sum(n_selected) / len(n_selected),
        "n_selected_min": min(n_selected),
        "n_selected_max": max(n_selected),
        "probe_failures_total": sum(probe_failures),
    }
    return artifacts, metrics
