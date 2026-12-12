"""One chunk of the CatBoost stage-1 search (003 US1, US3; contracts/cli.md).

Creates the search on first use and resumes it afterwards. Stops at 40 configurations,
12 h of total search time, or 8 h in this invocation, whichever comes first; run it again
to continue. Reads training-split feature tables only.

Exit codes: 0 = chunk ended normally; 1 = the search cannot be resumed (fingerprint) or
no feature tables; 2 = the budget is spent and no configuration completed; 130 = stopped
with Ctrl-C (the running configuration is marked interrupted and not counted).
"""

import sys
import time

import optuna
from optuna.trial import FrozenTrial

from mouse_seizure import config, features, loao, prepare, search, tracking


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
    return (
        f"{t.number:>3}  {t.user_attrs.get('role', 'search'):<8} {status:<11} "
        f"[{means:<27}]  score {score:<7} {minutes:6.1f} min{lead}{reason}"
    )


def search_run_params(study: optuna.Study) -> dict:
    """The search run's params (contracts/run-record.md)."""
    a = study.user_attrs
    params = {
        "folds": " ".join("+".join(pair) for pair in a["folds"]),
        "sampler_seed": config.STAGE1.sampler_seed,
        "fingerprint": a["fingerprint"],
        **{f"budget.{k}": v for k, v in a["budget"].items()},
        **{f"pruning.{k}": v for k, v in a["pruning"].items()},
        **{f"screening.{k}": v for k, v in config.SCREENING.as_dict().items()},
        **{f"catboost.{k}": v for k, v in config.CATBOOST.items()},
    }
    for name, d in a["space"].items():
        if d["kind"] == "categorical":
            params[f"space.{name}"] = "|".join(d["choices"])
        else:
            params[f"space.{name}"] = (
                f"{d['low']}-{d['high']}{' log' if d['log'] else ''}"
            )
    return params


def main() -> int:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    recordings = [
        r for r in prepare.load_recordings("train", manifest) if not r.excluded
    ]
    if not recordings:
        print("no training recordings found")
        return 1
    tables_by_animal: dict[str, list] = {}
    for r in recordings:
        tables_by_animal.setdefault(r.animal_id, []).append(
            features.feature_table(r)[0]
        )
    folds = loao.grouped_folds(sorted(tables_by_animal), config.STAGE1.group_size)
    print(f"feature tables ready ({time.perf_counter() - t0:.0f} s)")
    print("folds: " + "  ".join(f.name for f in folds))

    try:
        study = search.open_search(manifest, folds)
    except ValueError as e:
        print(f"refused: {e}")
        return 1

    tracking.open_experiment(config.STAGE1.experiment)
    run_id = study.user_attrs.get("mlflow_run_id")
    if run_id is None:
        run_id = tracking.create_search_run(
            search_run_params(study), study_name=config.STAGE1.study_name
        )
        study.set_user_attr("mlflow_run_id", run_id)
    print(f"search run {run_id}")

    for t in study.get_trials():
        if search.status(t) == "interrupted":
            print(f"configuration {t.number} was interrupted: not counted, not resumed")
        tracking.log_configuration(t, run_id)  # catch up; skips any already logged
    b = search.budget(study)
    print(
        f"budget: {b.configurations_used}/{config.STAGE1.max_configurations} configurations, "
        f"{b.hours_used:.2f}/{config.STAGE1.max_hours:g} h used"
    )

    def evaluate_fn(params, report):
        return search.evaluate(params, folds, tables_by_animal, report)

    def on_end(t: FrozenTrial) -> None:
        tracking.log_configuration(t, run_id)
        best = search.top(study, 1)
        print(describe(t, best[0].value if best else None), flush=True)

    print(" no  role     status      running mean after each fold   score")
    try:
        result = search.run_chunk(study, evaluate_fn, on_end=on_end)
    except KeyboardInterrupt:
        tracking.log_search_summary(study, run_id)
        print(
            "\ninterrupted: the running configuration is not counted. Rerun to continue."
        )
        return 130

    tracking.log_search_summary(study, run_id)
    b = search.budget(study)
    print(
        f"\nstopped: {result.stopped}. {len(result.ran)} configurations this chunk "
        f"({(time.perf_counter() - t0) / 3600:.2f} h)."
    )
    print(
        f"budget: {b.configurations_used}/{config.STAGE1.max_configurations} configurations "
        f"({b.n_complete} complete, {b.n_pruned} pruned, {b.n_failed} failed, "
        f"{b.n_interrupted} interrupted), {b.hours_used:.2f}/{config.STAGE1.max_hours:g} h"
    )
    best = search.top(study, config.STAGE1.n_final)
    defaults = [
        t
        for t in study.get_trials()
        if t.user_attrs.get("role") == "defaults" and search.status(t) == "complete"
    ]
    if defaults:
        print(f"defaults (configuration {defaults[0].number}): {defaults[0].value:.4f}")
    for rank, t in enumerate(best, 1):
        settings = ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in search.settings_used(t).items()
        )
        print(f"top {rank}: configuration {t.number}  {t.value:.4f}  {settings}")
    if best and defaults:
        print(f"gain over defaults: {best[0].value - defaults[0].value:+.4f}")

    if b.may_start:
        print("budget not spent: run this command again to continue.")
        return 0
    if not best:
        print("budget spent and no configuration completed.")
        return 2
    print("budget spent: run experiments/catboost_finals.py next.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
