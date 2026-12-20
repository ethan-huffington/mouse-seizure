"""One chunk of the U-Net stage-1 search (006 US1, US3; contracts/cli.md).

    caffeinate -s uv run python experiments/unet_search.py [--limit N]

Creates the search on first use and resumes it afterwards. Stops at 40 configurations,
14 h of total search time, or 6 h in this invocation, whichever comes first; run it again
to continue. Reads training-split recordings only.

Exit codes: 0 = chunk ended normally; 1 = the search cannot be resumed (fingerprint);
2 = the budget is spent and no configuration completed; 130 = stopped with Ctrl-C (the
running configuration is marked interrupted and not counted).
"""

import argparse
import sys
import time

import optuna
from mlflow.tracking import MlflowClient
from optuna.trial import FrozenTrial

from mouse_seizure import config, loao, prepare, search, tracking, unet, unet_search


def describe(t: FrozenTrial, best: float | None) -> str:
    means = " ".join(f"{v:.3f}" for _, v in sorted(t.intermediate_values.items()))
    status = search.status(t)
    score = f"{t.value:.4f}" if status == "complete" else "-"
    minutes = sum(t.user_attrs.get("fold_seconds", [])) / 60
    lead = (
        "  best so far"
        if status == "complete" and best is not None and t.value >= best
        else ""
    )
    reason = f"  ({t.user_attrs['fail_reason']})" if status == "failed" else ""
    used = search.settings_used(t, unet_search.definition())
    recipe = (
        f"w={used['widths']} k={used['kernel']} steps={used['steps']} "
        f"lr={used['max_lr']:.2g} bce={used['bce_weight']:.2f} "
        f"pos={used['positive_fraction']:.2f} seg={used['segment_s']:g}"
    )
    return (
        f"{t.number:>3}  {t.user_attrs.get('role', 'search'):<8} {status:<11} "
        f"[{means:<27}]  score {score:<7} {minutes:6.1f} min{lead}{reason}\n"
        f"     {recipe}"
    )


def search_run_params(study: optuna.Study) -> dict:
    """The search run's params (contracts/run-record.md)."""
    a = study.user_attrs
    params = {
        "folds": " ".join("+".join(pair) for pair in a["folds"]),
        "sampler_seed": config.UNET_STAGE1.sampler_seed,
        "fingerprint": a["fingerprint"],
        "batch_signal_s": config.BATCH_SIGNAL_S,
        "run_seed": unet_search.SEED,
        **{f"budget.{k}": v for k, v in a["budget"].items()},
        **{f"pruning.{k}": v for k, v in a["pruning"].items()},
        **{f"base.{k}": v for k, v in config.UNET_SEARCH_BASE.as_dict().items()},
    }
    for name, d in a["space"].items():
        if d["kind"] == "categorical":
            params[f"space.{name}"] = "|".join(map(str, d["choices"]))
        else:
            params[f"space.{name}"] = (
                f"{d['low']}-{d['high']}{' log' if d['log'] else ''}"
            )
    return params


def summarise(study: optuna.Study, run_id: str, d: search.SearchDefinition) -> None:
    tracking.log_search_summary(study, run_id, d)
    MlflowClient().log_metric(run_id, "unet_hours_total", tracking.unet_hours())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="most configurations in this chunk")
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    d = unet_search.definition()
    cap = d.budget
    manifest = prepare.prepare_all()
    by_animal: dict[str, list] = {}
    for r in prepare.load_recordings("train", manifest):
        if not r.excluded:
            by_animal.setdefault(r.animal_id, []).append(r)
    folds = loao.grouped_folds(sorted(by_animal), cap.group_size)
    device = unet.pick_device()
    print(f"device {device.type}; folds: " + "  ".join(f.name for f in folds))

    try:
        study = search.open_search(manifest, folds, definition=d)
    except ValueError as e:
        print(f"refused: {e}")
        return 1

    tracking.open_experiment(cap.experiment)
    run_id = study.user_attrs.get("mlflow_run_id")
    if run_id is None:
        run_id = tracking.create_search_run(
            search_run_params(study), study_name=cap.study_name, definition=d
        )
        study.set_user_attr("mlflow_run_id", run_id)
    print(f"search run {run_id}")

    for t in study.get_trials():
        if search.status(t) == "interrupted":
            print(f"configuration {t.number} was interrupted: not counted, not resumed")
        tracking.log_configuration(t, run_id, d)  # catch up; skips any already logged
    b = search.budget(study, d)
    print(
        f"budget: {b.configurations_used}/{cap.max_configurations} configurations, "
        f"{b.hours_used:.2f}/{cap.max_hours:g} h used; "
        f"U-Net total {tracking.unet_hours():.1f}/24 h"
    )

    def evaluate_fn(params, report):
        return unet_search.evaluate(params, folds, by_animal, report, device=device)

    def on_end(t: FrozenTrial) -> None:
        tracking.log_configuration(t, run_id, d)
        best = search.top(study, 1)
        print(describe(t, best[0].value if best else None), flush=True)

    print(" no  role     status      running mean after each fold   score")
    try:
        result = search.run_chunk(
            study, evaluate_fn, on_end=on_end, limit=args.limit, definition=d
        )
    except KeyboardInterrupt:
        summarise(study, run_id, d)
        print(
            "\ninterrupted: the running configuration is not counted. Rerun to continue."
        )
        return 130

    summarise(study, run_id, d)
    b = search.budget(study, d)
    print(
        f"\nstopped: {result.stopped}. {len(result.ran)} configurations this chunk "
        f"({(time.perf_counter() - t0) / 3600:.2f} h)."
    )
    print(
        f"budget: {b.configurations_used}/{cap.max_configurations} configurations "
        f"({b.n_complete} complete, {b.n_pruned} pruned, {b.n_failed} failed, "
        f"{b.n_interrupted} interrupted), {b.hours_used:.2f}/{cap.max_hours:g} h; "
        f"U-Net total {tracking.unet_hours():.1f}/24 h"
    )
    best = search.top(study, cap.n_final)
    defaults = [
        t
        for t in study.get_trials()
        if t.user_attrs.get("role") == "defaults" and search.status(t) == "complete"
    ]
    if defaults:
        print(
            f"untuned recipe (configuration {defaults[0].number}): {defaults[0].value:.4f}"
        )
    for rank, t in enumerate(best, 1):
        settings = ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in search.settings_used(t, d).items()
        )
        print(f"top {rank}: configuration {t.number}  {t.value:.4f}  {settings}")
    if best and defaults:
        print(f"gain over the untuned recipe: {best[0].value - defaults[0].value:+.4f}")

    if b.may_start:
        print("budget not spent: run this command again to continue.")
        return 0
    if not best:
        print("budget spent and no configuration completed.")
        return 2
    print("budget spent: run experiments/unet_finals.py next.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
