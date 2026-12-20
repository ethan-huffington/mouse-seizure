"""Full 8-fold LOAO runs for the U-Net search's top 3 configurations (006 US2; contracts/cli.md).

    caffeinate -s uv run python experiments/unet_finals.py [--dry-run]

Each run goes through feature 005's path (seed 0, 0.1 s bins, provisional event
formation, unchanged scoring) with the configuration's settings. Its numbers are a
selected maximum (FR-011). Before anything runs, the finals' cost is estimated from the
configurations' search times; if it would take the U-Net total past 24 h, the command
refuses (FR-007a). ``--dry-run`` prints the estimate only.

Exit codes: 0 = done (or dry run); 1 = refused (search not finished, nothing completed,
the study cannot be opened, or over budget).
"""

import argparse
import sys
import time

import optuna
import polars as pl
from mlflow.tracking import MlflowClient
from optuna.trial import FrozenTrial

from mouse_seizure import config, loao, prepare, search, tracking, unet, unet_search

BASELINE_RUN = "ff8b2e5409c64218b0f61e025f4722ef"
"""Feature 005's untuned seed-0 run, for the comparison table."""
COMPARED = (
    "auprc",
    "event_sensitivity",
    "false_alarms_per_hour",
    "event_f1",
    "sample_f1",
)
BUDGET_HOURS = 24.0


def estimate_seconds(t: FrozenTrial) -> float:
    """A final run's cost from its search time: 8 trainings instead of 4, and prediction
    of all 40 recordings either way (research R5)."""
    folds = len(t.user_attrs.get("fold_seconds", []))
    total = float(sum(t.user_attrs.get("fold_seconds", [])))
    train = sum(
        float(t.user_attrs.get(f"train_seconds_{i}", 0.0)) for i in range(folds)
    )
    return 2 * train + (total - train)


def existing_final(configuration: int, fingerprint: str) -> str | None:
    exp = MlflowClient().get_experiment_by_name(config.UNET_STAGE1.experiment)
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.run_kind = 'cv_parent' and attributes.status = 'FINISHED' "
            f"and params.configuration = '{configuration}' "
            f"and params.search_fingerprint = '{fingerprint}'"
        ),
    )
    return runs[0].info.run_id if runs else None


def summary_means(run_id: str) -> dict[str, float]:
    m = MlflowClient().get_run(run_id).data.metrics
    return {k: m.get(f"{k}_mean", float("nan")) for k in COMPARED}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    d = unet_search.definition()
    manifest = prepare.prepare_all()
    recordings = prepare.load_recordings("train", manifest)
    usable = [r for r in recordings if not r.excluded]
    animals = sorted({r.animal_id for r in usable})
    group_folds = loao.grouped_folds(animals, d.budget.group_size)
    try:
        study = search.open_search(manifest, group_folds, create=False, definition=d)
    except (ValueError, FileNotFoundError) as e:
        print(f"refused: {e}")
        return 1
    ready, why = search.finals_ready(study, d)
    if not ready:
        print(f"refused: {why}")
        return 1

    fingerprint = study.user_attrs["fingerprint"]
    search_run = study.user_attrs.get("mlflow_run_id", "")
    tracking.open_experiment(d.budget.experiment)
    ranked = search.top(study, len(study.trials))
    chosen = ranked[: d.budget.n_final]
    if len(chosen) < d.budget.n_final:
        print(f"only {len(chosen)} configurations completed; running all of them")

    used = tracking.unet_hours()
    todo, estimate = [], 0.0
    print("rank  config  search   estimated final")
    for rank, t in enumerate(chosen, 1):
        done = existing_final(t.number, fingerprint)
        e = estimate_seconds(t)
        note = f"done ({done[:8]})" if done else f"{e / 3600:.1f} h"
        print(f"  {rank}   {t.number:<6}  {t.value:.4f}   {note}")
        if not done:
            todo.append((rank, t))
            estimate += e
    projected = used + estimate / 3600
    print(
        f"U-Net hours: {used:.1f} used + {estimate / 3600:.1f} estimated = "
        f"{projected:.1f} of {BUDGET_HOURS:g}"
    )
    if projected > BUDGET_HOURS:
        print("refused: the finals would take the U-Net past its 24 h budget (FR-007a)")
        return 1
    if args.dry_run:
        return 0

    tables = {r.recording_id: unet.bin_table(r) for r in usable}
    device = unet.pick_device()
    for rank, trial in todo:
        params = search.params_of(trial, d)
        print(
            f"\n=== rank {rank}: configuration {trial.number} "
            f"(search score {trial.value:.4f})\nsettings: "
            + ", ".join(f"{k}={v}" for k, v in search.settings_used(trial, d).items())
        )
        t1 = time.perf_counter()
        fit_fold = unet.make_fit_fold(
            usable, seed=unet_search.SEED, params=params, device=device
        )
        result = loao.run(recordings, tables, fit_fold, window_s=config.TRACE_BIN_S)
        unet.print_folds(result)
        print("summary (selected maximum: settings chosen on these 8 animals):")
        with pl.Config(tbl_rows=-1, float_precision=4):
            print(result.summary)
        wall = (time.perf_counter() - t1) / 60
        settings = {
            **unet.run_settings(manifest, unet_search.SEED, params),
            "device": device.type,
            "n_parameters": int(
                next(iter(result.fold_metrics.values()))["n_parameters"]
            ),
            "configuration": trial.number,
            "auprc_rank": rank,
            "search_score": round(trial.value, 6),
            "search_fingerprint": fingerprint,
            "role": trial.user_attrs.get("role", "search"),
        }
        run_id = tracking.log_cv(
            result,
            settings,
            feature=unet_search.FEATURE,
            extra_metrics={"wall_minutes": wall},
            tags={"search_run_id": search_run, "selected_maximum": "true"},
        )
        print(f"parent run {run_id}  ({wall:.1f} min)")

    print(
        "\nrank  config  search   "
        + "  ".join(f"{k[:12]:>12}" for k in COMPARED)
        + "  parent run (selected maxima)"
    )
    base = summary_means(BASELINE_RUN)
    print(
        "  -   005     -        "
        + "  ".join(f"{base[k]:>12.4f}" for k in COMPARED)
        + f"  {BASELINE_RUN} (untuned)"
    )
    for rank, t in enumerate(chosen, 1):
        run_id = existing_final(t.number, fingerprint)
        if run_id is None:
            continue
        m = summary_means(run_id)
        print(
            f"  {rank}   {t.number:<6}  {t.value:.4f}   "
            + "  ".join(f"{m[k]:>12.4f}" for k in COMPARED)
            + f"  {run_id}"
        )
    print(
        f"\nU-Net total {tracking.unet_hours():.1f}/24 h "
        f"({(time.perf_counter() - t0) / 60:.1f} min)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
