"""MLflow run records (001 research R2, R8; 002 research R8, R9; contracts/run-record.md).

The store is a local SQLite file with the artifact root beside it, both resolved from the
project root (constitution 1.0.1, Tracking). One cross-validation is one parent run with a
nested child run per evaluation animal.
"""

import json
import math
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import polars as pl
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

from mouse_seizure import config
from mouse_seizure.loao import CVResult
from mouse_seizure.scoring import METRIC_JOBS


def open_experiment(name: str) -> str:
    """Point MLflow at the project store, creating store and experiment if missing."""
    config.MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{config.MLFLOW_DIR / 'mlflow.db'}")
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(
            name, artifact_location=str(config.MLFLOW_DIR / "artifacts")
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def code_version() -> dict[str, str]:
    """Git commit and whether the working tree has uncommitted changes."""

    def git(*args: str) -> str:
        out = subprocess.run(
            ["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = "true" if git("status", "--porcelain") else "false"
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": dirty}


def _finite_metrics(values: dict) -> dict[str, float]:
    out = {}
    for k, v in values.items():
        if isinstance(v, bool) or isinstance(v, int | float) and math.isfinite(v):
            out[k] = float(v)
    return out


def _log_table(table: pl.DataFrame, name: str, tmp: Path) -> None:
    path = tmp / name
    table.write_parquet(path)
    mlflow.log_artifact(str(path))


def _log_json(obj: object, name: str, tmp: Path) -> None:
    path = tmp / name
    path.write_text(json.dumps(obj, indent=1) + "\n")
    mlflow.log_artifact(str(path))


def _log_artifact(obj: pl.DataFrame | dict | list, name: str, tmp: Path) -> None:
    """A table as ``<name>.parquet``; anything else as ``<name>.json``."""
    if isinstance(obj, pl.DataFrame):
        _log_table(obj, f"{name}.parquet", tmp)
    else:
        _log_json(obj, f"{name}.json", tmp)


def log_cv(
    result: CVResult,
    settings: dict,
    *,
    feature: str,
    extra_artifacts: dict[str, pl.DataFrame | dict | list] | None = None,
    extra_metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Write the parent run and one nested child per evaluation animal; return parent ID.

    Call ``open_experiment`` first. ``extra_artifacts``, ``extra_metrics`` and ``tags``
    go on the parent; each fold's ``FoldFit`` artifacts, params and metrics go on its
    child.
    """
    version = code_version()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary_metrics = {}
    for row in result.summary.iter_rows(named=True):
        summary_metrics[f"{row['metric']}_n"] = row["n"]
        summary_metrics[f"{row['metric']}_mean"] = row["mean"]
        summary_metrics[f"{row['metric']}_sd"] = row["sd"]
    summary_metrics["sc005_folds_beating_prevalence"] = int(
        result.per_animal["auprc_beats_prevalence"].sum()
    )
    summary_metrics.update(extra_metrics or {})

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with mlflow.start_run(run_name=f"loao-{stamp}") as parent:
            mlflow.set_tags(
                {**version, **(tags or {}), "feature": feature, "run_kind": "cv_parent"}
            )
            mlflow.log_params(settings)
            mlflow.log_metrics(_finite_metrics(summary_metrics))
            _log_table(result.per_animal, "per_animal_metrics.parquet", tmp)
            _log_table(result.summary, "summary.parquet", tmp)
            _log_json(METRIC_JOBS, "metric_jobs.json", tmp)
            _log_json(result.recordings_used, "recordings_used.json", tmp)
            for name, obj in (extra_artifacts or {}).items():
                _log_artifact(obj, name, tmp)

            rows = {
                r["evaluation_animal"]: r
                for r in result.per_animal.iter_rows(named=True)
            }
            for fold in result.folds:
                animal = fold.evaluation_animal
                child_dir = tmp / animal
                child_dir.mkdir()
                with mlflow.start_run(run_name=animal, nested=True):
                    mlflow.set_tags(
                        {**version, "run_kind": "cv_fold", "evaluation_animal": animal}
                    )
                    mlflow.log_params(
                        {
                            "training_animals": ",".join(fold.training_animals),
                            **result.fold_params.get(animal, {}),
                        }
                    )
                    metrics = {
                        k: v
                        for k, v in rows[animal].items()
                        if k != "evaluation_animal"
                    }
                    metrics.update(result.fold_metrics.get(animal, {}))
                    mlflow.log_metrics(_finite_metrics(metrics))
                    if (
                        animal in result.traces
                    ):  # stage 2 keeps traces in the source run
                        _log_table(result.traces[animal], "trace.parquet", child_dir)
                    _log_table(result.events[animal], "events.parquet", child_dir)
                    for name, table in result.fold_artifacts.get(animal, {}).items():
                        _log_table(table, f"{name}.parquet", child_dir)
        return parent.info.run_id


def load_traces(parent_run_id: str) -> pl.DataFrame:
    """Every child run's out-of-fold trace, concatenated (002 SC-006).

    Needs only the parent run ID and the tracking URI set by ``open_experiment``.
    """
    client = MlflowClient()
    parent = client.get_run(parent_run_id)
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
    )
    if not children:
        raise ValueError(f"run {parent_run_id} has no child runs")
    with tempfile.TemporaryDirectory() as tmpdir:
        parts = []
        for child in sorted(children, key=lambda r: r.data.tags["evaluation_animal"]):
            dst = Path(tmpdir) / child.info.run_id
            dst.mkdir()
            path = mlflow.artifacts.download_artifacts(
                run_id=child.info.run_id,
                artifact_path="trace.parquet",
                dst_path=str(dst),
            )
            parts.append(pl.read_parquet(path))
    return pl.concat(parts).sort("recording_id", "start_s")


def download_artifact(run_id: str, path: str) -> Path:
    """One artifact of a run, downloaded to a fresh temporary directory."""
    return Path(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=path, dst_path=tempfile.mkdtemp()
        )
    )


def load_per_animal(run_id: str) -> pl.DataFrame:
    """A cross-validation parent run's ``per_animal_metrics.parquet``."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="per_animal_metrics.parquet", dst_path=tmpdir
        )
        return pl.read_parquet(path)


def find_cv_run(experiment: str, settings_hash: str) -> str | None:
    """The earliest finished parent run in ``experiment`` with these settings (005).

    Call ``open_experiment`` first. Used to skip a rerun of identical settings.
    """
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return None
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.run_kind = 'cv_parent' and attributes.status = 'FINISHED' "
            f"and params.settings_hash = '{settings_hash}'"
        ),
        order_by=["attributes.start_time ASC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def log_table_run(
    run_name: str,
    tables: dict[str, pl.DataFrame],
    *,
    params: dict,
    metrics: dict[str, float],
    tags: dict[str, str],
) -> str:
    """One run in the open experiment holding tables as Parquet artifacts (005)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({**code_version(), **tags})
            mlflow.log_params(params)
            mlflow.log_metrics(_finite_metrics(metrics))
            for name, table in tables.items():
                _log_table(table, f"{name}.parquet", tmp)
        return run.info.run_id


# --- stage-1 search records (003 research R9) ----------------------------------------

SEARCH_FEATURE = "003-catboost-stage1-search"


def _definition(definition):
    from mouse_seizure import search

    return definition or search.catboost_definition()


def _experiment_id(definition=None) -> str:
    name = _definition(definition).budget.experiment
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        return open_experiment(name)
    return exp.experiment_id


def create_search_run(params: dict, *, study_name: str, definition=None) -> str:
    """The search run (``run_kind = search``); its ID is stored with the study.

    ``definition`` (a ``search.SearchDefinition``; CatBoost's when omitted) names the
    experiment and the feature tag.
    """
    d = _definition(definition)
    client = MlflowClient()
    run = client.create_run(
        _experiment_id(d),
        run_name=f"search-{study_name}",
        tags={
            **code_version(),
            "feature": d.feature,
            "run_kind": "search",
            "study_name": study_name,
        },
    )
    client.log_batch(
        run.info.run_id,
        params=[Param(k, str(v)) for k, v in params.items()],
    )
    client.set_terminated(run.info.run_id)
    return run.info.run_id


def _configuration_runs(parent_run_id: str, definition=None) -> dict[str, str]:
    runs = MlflowClient().search_runs(
        [_experiment_id(definition)],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
        max_results=10_000,
    )
    return {r.data.tags.get("configuration"): r.info.run_id for r in runs}


def log_configuration(trial, parent_run_id: str, definition=None) -> None:
    """One nested run per configuration, logged when it ends. Skips one already logged."""
    from mouse_seizure import search

    d = _definition(definition)
    status = search.status(trial)
    if status in ("waiting", "running"):
        return
    if str(trial.number) in _configuration_runs(parent_run_id, d):
        return
    role = trial.user_attrs.get("role", "search")
    params = {k: v for k, v in search.settings_used(trial, d).items() if v is not None}
    rates = trial.user_attrs.get("learning_rate_resolved", [])
    if role == "defaults" and "learning_rate_resolved" in trial.user_attrs:
        params["learning_rate_resolved"] = ",".join(f"{r:g}" for r in rates)
    metrics = {k: v for k, v in trial.user_attrs.items() if k.startswith("auprc_")}
    if status == "complete":
        metrics["score"] = trial.value
    metrics["seconds"] = search._seconds(trial)

    client = MlflowClient()
    run = client.create_run(
        _experiment_id(d),
        run_name=f"configuration-{trial.number}",
        tags={
            **code_version(),
            "mlflow.parentRunId": parent_run_id,
            "run_kind": "search_config",
            "configuration": str(trial.number),
            "role": role,
            "status": status,
        },
    )
    now = int(datetime.now(UTC).timestamp() * 1000)
    client.log_batch(
        run.info.run_id,
        params=[Param(k, str(v)) for k, v in params.items()],
        metrics=[
            Metric(k, float(v), now, 0) for k, v in _finite_metrics(metrics).items()
        ],
    )
    client.set_terminated(
        run.info.run_id, status="FINISHED" if status != "failed" else "FAILED"
    )


def log_search_summary(
    study, run_id: str, definition=None, extra_metrics: dict | None = None
) -> None:
    """Update the search run's summary metrics and artifacts (overwritten each chunk)."""
    from mouse_seizure import search

    d = _definition(definition)
    b = search.budget(study, d)
    best = search.top(study, 1)
    defaults = [
        t
        for t in study.get_trials()
        if t.user_attrs.get("role") == "defaults" and search.status(t) == "complete"
    ]
    metrics = {
        "configurations_used": b.configurations_used,
        "hours_used": b.hours_used,
        "n_complete": b.n_complete,
        "n_pruned": b.n_pruned,
        "n_failed": b.n_failed,
        "n_interrupted": b.n_interrupted,
        "budget_spent": int(not b.may_start),
    }
    if best:
        metrics["best_score"] = best[0].value
        metrics["best_configuration"] = best[0].number
    if defaults:
        metrics["defaults_score"] = defaults[0].value
    if best and defaults:
        metrics["gain_over_defaults"] = best[0].value - defaults[0].value
    metrics.update(extra_metrics or {})

    client = MlflowClient()
    now = int(datetime.now(UTC).timestamp() * 1000)
    client.log_batch(
        run_id,
        metrics=[
            Metric(k, float(v), now, 0) for k, v in _finite_metrics(metrics).items()
        ],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        search.configurations_table(study, d).write_parquet(
            tmp / "configurations.parquet"
        )
        (tmp / "search_space.json").write_text(
            json.dumps(search.space_dict(d), indent=1) + "\n"
        )
        client.log_artifact(run_id, str(tmp / "configurations.parquet"))
        client.log_artifact(run_id, str(tmp / "search_space.json"))


def unet_hours() -> float:
    """U-Net GPU hours to date (006 research R5, SC-009).

    Summed ``wall_minutes`` of finished U-Net cross-validation runs (feature 005's and the
    finals), the U-Net search's ``hours_used`` and ``config.UNET_UNLOGGED_HOURS``.
    """
    client = MlflowClient()
    hours = config.UNET_UNLOGGED_HOURS
    for name in (config.UNET_EXPERIMENT, config.UNET_STAGE1.experiment):
        exp = client.get_experiment_by_name(name)
        if exp is None:
            continue
        for run in client.search_runs(
            [exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            max_results=10_000,
        ):
            kind = run.data.tags.get("run_kind")
            if kind == "cv_parent":
                hours += run.data.metrics.get("wall_minutes", 0.0) / 60
            elif kind == "search":
                hours += run.data.metrics.get("hours_used", 0.0)
    return hours


# --- stage-2 search records (004 research R12) ---------------------------------------

STAGE2_FEATURE = "004-catboost-stage2-search"


def log_stage2_summary(
    selection: dict,
    comparisons: pl.DataFrame,
    two_by_two: pl.DataFrame,
    rankings: pl.DataFrame,
    settings: dict,
    *,
    feature: str = STAGE2_FEATURE,
    extra_tables: dict[str, pl.DataFrame] | None = None,
) -> str:
    """The summary run (``run_kind = stage2_summary``) of a completed stage-2 search.

    Call ``open_experiment`` on the family's stage-2 experiment first. ``settings`` holds
    the rule, alpha, reference, grid hash, bridge cap, selection hash and the
    ``candidate.<name>`` / ``stage2.<name>`` run IDs. ``extra_tables`` are logged as
    ``<name>.parquet`` (007: ``cross_model``).
    """
    means = selection["chosen_means"]
    metrics = {
        "chosen_mean_nested_event_f1": means["event_f1"],
        "chosen_event_sensitivity_mean": means["event_sensitivity"],
        "chosen_false_alarms_per_hour_mean": means["false_alarms_per_hour"],
        "chosen_burden_error_eph_mean": means["burden_error_eph"],
        "chosen_abs_burden_error_eph_mean": means["abs_burden_error_eph"],
        "untuned_qualifies": int(selection["untuned_qualifies"]),
        "n_comparisons": comparisons.height,
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with mlflow.start_run(run_name=f"stage2-summary-{stamp}") as run:
            mlflow.set_tags(
                {
                    **code_version(),
                    "feature": feature,
                    "run_kind": "stage2_summary",
                    "chosen_candidate": selection["chosen"],
                    "chosen_run_id": selection.get("chosen_run_id", ""),
                    "outcome": selection.get("outcome", ""),
                }
            )
            mlflow.log_params(settings)
            mlflow.log_metrics(_finite_metrics(metrics))
            _log_json(selection, "selection.json", tmp)
            _log_table(comparisons, "comparisons.parquet", tmp)
            _log_table(two_by_two, "two_by_two.parquet", tmp)
            _log_table(rankings, "rankings.parquet", tmp)
            for name, table in (extra_tables or {}).items():
                _log_table(table, f"{name}.parquet", tmp)
        return run.info.run_id


def find_stage2_summary(
    selection_hash: str,
    run_ids: dict[str, str],
    experiment: str = config.STAGE2.experiment,
) -> str | None:
    """The latest summary run in ``experiment`` with this grid and bridge cap
    (``selection_hash``) and exactly these candidate source runs."""
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return None
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.run_kind = 'stage2_summary' and "
            f"params.selection_hash = '{selection_hash}'"
        ),
        order_by=["attributes.start_time DESC"],
    )
    for run in runs:
        logged = {
            k.removeprefix("candidate."): v
            for k, v in run.data.params.items()
            if k.startswith("candidate.")
        }
        if logged == dict(run_ids):
            return run.info.run_id
    return None


def find_stage2_score_table(
    source_run_id: str, grid_hash: str, experiment: str = config.STAGE2.experiment
) -> str | None:
    """The earliest finished candidate stage-2 run in ``experiment`` whose score table
    covers this grid for this source run. A score table depends only on the traces and
    the grid, so any such run's table can be reused; superseded runs count."""
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        return None
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.stage = '2' and attributes.status = 'FINISHED' and "
            f"tags.source_run_id = '{source_run_id}' and "
            f"params.grid_hash = '{grid_hash}'"
        ),
        order_by=["attributes.start_time ASC"],
    )
    return runs[0].info.run_id if runs else None
