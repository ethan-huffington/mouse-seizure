"""MLflow run records (spec US3; research R2, R8; contracts/run-record.md).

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

from mouse_seizure import config
from mouse_seizure.loao import CVResult
from mouse_seizure.scoring import METRIC_JOBS

EXPERIMENT = "e2e-skeleton"
FEATURE = "001-e2e-skeleton"


def open_experiment(name: str = EXPERIMENT) -> str:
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


def log_cv(result: CVResult, settings: dict) -> str:
    """Write the parent run and one nested child per evaluation animal; return parent ID."""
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

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with mlflow.start_run(run_name=f"loao-{stamp}") as parent:
            mlflow.set_tags({**version, "feature": FEATURE, "run_kind": "cv_parent"})
            mlflow.log_params(settings)
            mlflow.log_metrics(_finite_metrics(summary_metrics))
            _log_table(result.per_animal, "per_animal_metrics.parquet", tmp)
            _log_table(result.summary, "summary.parquet", tmp)
            _log_json(METRIC_JOBS, "metric_jobs.json", tmp)
            _log_json(result.recordings_used, "recordings_used.json", tmp)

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
                        {"training_animals": ",".join(fold.training_animals)}
                    )
                    metrics = {
                        k: v
                        for k, v in rows[animal].items()
                        if k != "evaluation_animal"
                    }
                    mlflow.log_metrics(_finite_metrics(metrics))
                    _log_table(result.traces[animal], "trace.parquet", child_dir)
                    _log_table(result.events[animal], "events.parquet", child_dir)
        return parent.info.run_id
