import json
import math
import subprocess

import mlflow
import numpy as np
import polars as pl
import pytest
from mlflow.tracking import MlflowClient

from mouse_seizure import loao, tracking
from mouse_seizure.scoring import METRIC_JOBS, summarise

ANIMALS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]


def _result() -> loao.CVResult:
    rng = np.random.default_rng(0)
    rows = []
    for k, a in enumerate(ANIMALS):
        row = {"evaluation_animal": a, **{m: float(rng.random()) for m in METRIC_JOBS}}
        row["auprc_beats_prevalence"] = True
        row["n_recordings"] = 5
        if k == 0:
            row["event_precision"] = math.nan  # undefined for one animal
        rows.append(row)
    per_animal = pl.DataFrame(rows)
    trace = pl.DataFrame(
        {"recording_id": ["r"], "start_s": [0.0], "probability": [0.1], "label": [0]}
    )
    events = pl.DataFrame({"recording_id": ["r"], "onset_s": [1.0], "offset_s": [2.5]})
    return loao.CVResult(
        per_animal=per_animal,
        summary=summarise(per_animal),
        traces={a: trace for a in ANIMALS},
        events={a: events for a in ANIMALS},
        folds=loao.folds(ANIMALS),
        recordings_used=[f"Day1_{a[6:]}" for a in ANIMALS],
        excluded=[],
    )


@pytest.fixture
def store(tmp_dirs, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    tracking.open_experiment()
    yield tmp_dirs["MLFLOW_DIR"]
    mlflow.set_tracking_uri(None)


def test_open_experiment_creates_store_with_pinned_artifacts(store) -> None:
    assert (store / "mlflow.db").is_file()
    exp = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    assert exp.artifact_location.startswith(str(store / "artifacts"))


def test_log_cv_layout(store) -> None:
    result = _result()
    parent_id = tracking.log_cv(
        result, {"threshold": 0.5, "scoring.toleranceStart": 0.5}
    )
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    runs = client.search_runs([exp.experiment_id])
    parent = client.get_run(parent_id)
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent_id]

    assert len(runs) == 9 and len(children) == 8
    assert parent.data.tags["run_kind"] == "cv_parent"
    assert parent.data.tags["feature"] == "001-e2e-skeleton"
    assert {"git_commit", "git_dirty"} <= set(parent.data.tags)
    assert parent.data.params["threshold"] == "0.5"
    assert parent.data.metrics["sc005_folds_beating_prevalence"] == 8

    # Summary metrics recompute exactly from the per-animal rows.
    sens = result.per_animal["event_sensitivity"].to_numpy()
    assert parent.data.metrics["event_sensitivity_mean"] == pytest.approx(sens.mean())
    assert parent.data.metrics["event_sensitivity_sd"] == pytest.approx(
        sens.std(ddof=1)
    )
    assert parent.data.metrics["event_precision_n"] == 7

    parent_files = {f.path for f in client.list_artifacts(parent_id)}
    assert {
        "per_animal_metrics.parquet",
        "summary.parquet",
        "metric_jobs.json",
        "recordings_used.json",
    } <= parent_files
    jobs = json.loads(mlflow.artifacts.load_text(f"runs:/{parent_id}/metric_jobs.json"))
    assert jobs["auprc"] == "diagnostic only"

    by_animal = {c.data.tags["evaluation_animal"]: c for c in children}
    assert set(by_animal) == set(ANIMALS)
    first = by_animal["train_M1"]
    assert first.data.tags["run_kind"] == "cv_fold"
    assert "event_precision" not in first.data.metrics  # NaN is not logged
    assert "event_precision" in by_animal["train_M2"].data.metrics
    assert len(first.data.params["training_animals"].split(",")) == 7
    assert {f.path for f in client.list_artifacts(first.info.run_id)} == {
        "events.parquet",
        "trace.parquet",
    }


def test_code_version_in_git_repo(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "f.txt").write_text("a")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    monkeypatch.setattr(tracking.config, "ROOT", repo)
    clean = tracking.code_version()
    assert len(clean["git_commit"]) == 40 and clean["git_dirty"] == "false"
    (repo / "f.txt").write_text("b")
    assert tracking.code_version()["git_dirty"] == "true"


def test_code_version_without_git(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tracking.config, "ROOT", tmp_path)
    monkeypatch.setenv("PATH", "")
    assert tracking.code_version() == {"git_commit": "unknown", "git_dirty": "unknown"}
