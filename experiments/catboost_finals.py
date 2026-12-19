"""Full 8-fold LOAO runs for the stage-1 search's top 3 configurations (003 US2; contracts/cli.md).

Each run uses feature 002's screening, feature 001's event formation and scoring, and
feature 002's run record, with the tuned CatBoost settings. Its numbers are a selected
maximum: the settings were chosen on these same 8 animals (spec FR-014). Choosing among
the three is left to the stage-2 search (FR-015a).

``--configuration N`` (repeatable; 004 FR-001a) runs exactly the named configurations
instead of the top 3, through the same code path, recording their true AUPRC rank and
``role = added``. Run it before any change under ``src/``: afterwards the stage-1
fingerprint no longer matches and the search refuses to open.

Exit codes: 0 = done; 1 = the search budget is not spent, nothing completed, the search
cannot be opened, or a named configuration is not complete.
"""

import argparse
import sys
import time

import optuna
import polars as pl
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mouse_seizure import (
    catboost_model,
    catboost_report,
    config,
    features,
    loao,
    prepare,
    search,
    tracking,
)

BASELINE_RUN = "b2ed33ac18634e498775ec43d2f7f880"
"""Feature 002's untuned run, for the comparison table."""
COMPARED = ("auprc", "event_sensitivity", "false_alarms_per_hour")
ADDED_BY = "004-catboost-stage2-search"
ADDED_REASON = (
    "best unweighted configuration; added for its class weighting (004 FR-001a)"
)


def existing_final(configuration: int, fingerprint: str) -> str | None:
    exp = MlflowClient().get_experiment_by_name(config.STAGE1.experiment)
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.run_kind = 'cv_parent' "
            f"and params.configuration = '{configuration}' "
            f"and params.search_fingerprint = '{fingerprint}'"
        ),
    )
    return runs[0].info.run_id if runs else None


def summary_means(run_id: str) -> dict[str, float]:
    try:
        m = MlflowClient().get_run(run_id).data.metrics
    except MlflowException:
        print(f"note: run {run_id} not found in this MLflow store")
        m = {}
    return {k: m.get(f"{k}_mean", float("nan")) for k in COMPARED}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--configuration",
        type=int,
        action="append",
        metavar="N",
        help="run this configuration instead of the top 3 (repeatable)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    recordings = prepare.load_recordings("train", manifest)
    usable = [r for r in recordings if not r.excluded]
    tables = {r.recording_id: features.feature_table(r)[0] for r in usable}
    animals = sorted({r.animal_id for r in usable})
    group_folds = loao.grouped_folds(animals, config.STAGE1.group_size)

    try:
        study = search.open_search(manifest, group_folds, create=False)
    except (ValueError, FileNotFoundError) as e:
        print(f"refused: {e}")
        return 1
    ready, why = search.finals_ready(study)
    if not ready:
        print(f"refused: {why}")
        return 1

    fingerprint = study.user_attrs["fingerprint"]
    search_run = study.user_attrs.get("mlflow_run_id", "")
    tracking.open_experiment(config.STAGE1.experiment)
    ranked = search.top(study, len(study.trials))
    rank_of = {t.number: i for i, t in enumerate(ranked, 1)}
    if args.configuration:
        by_number = {t.number: t for t in study.get_trials()}
        for n in args.configuration:
            if n not in rank_of:
                state = search.status(by_number[n]) if n in by_number else "absent"
                print(f"refused: configuration {n} is not complete ({state})")
                return 1
        chosen = [by_number[n] for n in dict.fromkeys(args.configuration)]
    else:
        chosen = ranked[: config.STAGE1.n_final]
        if len(chosen) < config.STAGE1.n_final:
            print(f"only {len(chosen)} configurations completed; running all of them")

    finals: list[tuple[int, int, float, str]] = []
    for trial in chosen:
        rank = rank_of[trial.number]
        print(
            f"\n=== rank {rank}: configuration {trial.number} (search score {trial.value:.4f})"
        )
        done = existing_final(trial.number, fingerprint)
        if done:
            print(f"already run: parent run {done}; skipped")
            finals.append((rank, trial.number, trial.value, done))
            continue
        params = search.params_of(trial)
        print(
            "settings: "
            + ", ".join(f"{k}={v}" for k, v in search.settings_used(trial).items())
        )
        t1 = time.perf_counter()
        result = loao.run(recordings, tables, catboost_model.make_fit_fold(params))

        catboost_report.print_folds(result)
        stability = catboost_report.selection_stability(result)
        print("summary (selected maximum: settings chosen on these 8 animals):")
        with pl.Config(tbl_rows=-1, float_precision=4):
            print(result.summary)

        settings = catboost_report.run_settings(manifest, result, params)
        settings.update(
            {
                "configuration": trial.number,
                "auprc_rank": rank,
                "search_score": round(trial.value, 6),
                "search_fingerprint": fingerprint,
                "role": trial.user_attrs.get("role", "search"),
            }
        )
        tags = {"search_run_id": search_run, "selected_maximum": "true"}
        if args.configuration:
            settings.update({"role": "added", "added_reason": ADDED_REASON})
            tags["added_by"] = ADDED_BY
        artifacts, metrics = catboost_report.log_extras(result, stability)
        run_id = tracking.log_cv(
            result,
            settings,
            feature=tracking.SEARCH_FEATURE,
            extra_artifacts=artifacts,
            extra_metrics=metrics,
            tags=tags,
        )
        print(f"parent run {run_id}  ({(time.perf_counter() - t1) / 60:.1f} min)")
        finals.append((rank, trial.number, trial.value, run_id))

    base = summary_means(BASELINE_RUN)
    print(
        "\nrank  config  search   AUPRC   sensitivity  FA/h    parent run (selected maxima)"
    )
    print(
        f"  -   002     -        {base['auprc']:.4f}  {base['event_sensitivity']:.4f}"
        f"       {base['false_alarms_per_hour']:6.2f}  {BASELINE_RUN} (untuned)"
    )
    for rank, number, score, run_id in finals:
        m = summary_means(run_id)
        print(
            f"  {rank}   {number:<6}  {score:.4f}   {m['auprc']:.4f}  {m['event_sensitivity']:.4f}"
            f"       {m['false_alarms_per_hour']:6.2f}  {run_id}"
        )
    print(f"\n({(time.perf_counter() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
