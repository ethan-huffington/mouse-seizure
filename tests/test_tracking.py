import dataclasses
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
EXPERIMENT = "e2e-skeleton"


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
    traces = {
        a: pl.DataFrame(
            {
                "recording_id": [f"Day1_{a[6:]}", f"Day1_{a[6:]}"],
                "animal_id": [a, a],
                "start_s": [0.0, 0.5],
                "probability": [0.1, 0.2],
                "label": [0, 1],
            }
        )
        for a in ANIMALS
    }
    events = pl.DataFrame({"recording_id": ["r"], "onset_s": [1.0], "offset_s": [2.5]})
    return loao.CVResult(
        per_animal=per_animal,
        summary=summarise(per_animal),
        traces=traces,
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
    tracking.open_experiment(EXPERIMENT)
    yield tmp_dirs["MLFLOW_DIR"]
    mlflow.set_tracking_uri(None)


def test_open_experiment_creates_store_with_pinned_artifacts(store) -> None:
    assert (store / "mlflow.db").is_file()
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    assert exp.artifact_location.startswith(str(store / "artifacts"))


def test_log_cv_layout(store) -> None:
    result = _result()
    parent_id = tracking.log_cv(
        result,
        {"threshold": 0.5, "scoring.toleranceStart": 0.5},
        feature="001-e2e-skeleton",
    )
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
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


def _children(client: MlflowClient, parent_id: str) -> dict:
    exp_id = client.get_run(parent_id).info.experiment_id
    runs = client.search_runs([exp_id])
    return {
        r.data.tags["evaluation_animal"]: r
        for r in runs
        if r.data.tags.get("mlflow.parentRunId") == parent_id
    }


def test_log_cv_fold_extras_and_parent_extras(store) -> None:
    tracking.open_experiment("catboost-features")
    base = _result()
    result = dataclasses.replace(
        base,
        fold_artifacts={
            a: {
                "screening": pl.DataFrame({"feature": ["x"], "relevant": [True]}),
                "importances": pl.DataFrame({"feature": ["x"], "importance": [100.0]}),
            }
            for a in ANIMALS
        },
        fold_params={a: {"n_selected": "1", "selected_features": "x"} for a in ANIMALS},
        fold_metrics={a: {"probe_failures": 0.0} for a in ANIMALS},
    )
    stability = pl.DataFrame({"feature": ["x"], "family": ["f"], "folds_selected": [8]})
    parent_id = tracking.log_cv(
        result,
        {"model": "catboost"},
        feature="002-catboost-features",
        extra_artifacts={
            "candidate_features": [{"name": "x", "family": "f", "definition": "d"}],
            "selection_stability": stability,
        },
        extra_metrics={"n_selected_mean": 1.0, "probe_failures_total": 0.0},
    )
    client = MlflowClient()
    parent = client.get_run(parent_id)
    assert parent.data.tags["feature"] == "002-catboost-features"
    assert parent.data.metrics["n_selected_mean"] == 1.0
    assert parent.data.metrics["probe_failures_total"] == 0.0
    files = {f.path for f in client.list_artifacts(parent_id)}
    assert {"candidate_features.json", "selection_stability.parquet"} <= files
    logged = pl.read_parquet(
        mlflow.artifacts.download_artifacts(
            run_id=parent_id, artifact_path="selection_stability.parquet"
        )
    )
    assert logged.equals(stability)

    child = _children(client, parent_id)["train_M4"]
    assert child.data.params["n_selected"] == "1"
    assert child.data.params["selected_features"] == "x"
    assert child.data.metrics["probe_failures"] == 0.0
    assert {f.path for f in client.list_artifacts(child.info.run_id)} == {
        "events.parquet",
        "trace.parquet",
        "screening.parquet",
        "importances.parquet",
    }


def test_load_traces_from_parent_id(store) -> None:
    result = _result()
    parent_id = tracking.log_cv(result, {"threshold": 0.5}, feature="001-e2e-skeleton")
    traces = tracking.load_traces(parent_id)
    expected = pl.concat(result.traces.values()).sort("recording_id", "start_s")
    assert traces.equals(expected)
    assert traces["animal_id"].n_unique() == 8
    assert traces["recording_id"].n_unique() == 8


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


# --- stage-1 search records (003 US3) ---------------------------------------------


def _search_study():
    from optuna.trial import TrialState
    from test_search import FOLDS, TRAIN_IDS, _frozen, _memory_study

    auprc = {f"auprc_{a}": 0.6 for a in TRAIN_IDS}
    study = _memory_study(
        [
            _frozen(
                0,
                TrialState.COMPLETE,
                1.0,
                0.70,
                role="defaults",
                learning_rate_resolved=[0.1, 0.12, 0.11, 0.1],
                **auprc,
            ),
            _frozen(1, TrialState.COMPLETE, 1.0, 0.75, **auprc),
            _frozen(2, TrialState.PRUNED, 0.5, **dict(list(auprc.items())[:4])),
        ]
    )
    study.set_user_attr("folds", [list(f.held_out) for f in FOLDS])
    return study


def test_log_configuration_runs(store) -> None:
    tracking.open_experiment("catboost-stage1")
    study = _search_study()
    parent = tracking.create_search_run(
        {"fingerprint": "abc"}, study_name="catboost-stage1"
    )
    for t in study.get_trials():
        tracking.log_configuration(t, parent)
    tracking.log_configuration(study.get_trials()[1], parent)  # idempotent
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name("catboost-stage1")
    runs = client.search_runs([exp.experiment_id])
    kids = {
        r.data.tags["configuration"]: r
        for r in runs
        if r.data.tags.get("mlflow.parentRunId") == parent
    }
    assert sorted(kids) == ["0", "1", "2"]
    d = kids["0"]
    assert d.data.tags["run_kind"] == "search_config"
    assert d.data.tags["role"] == "defaults" and d.data.tags["status"] == "complete"
    assert d.data.params["learning_rate_resolved"] == "0.1,0.12,0.11,0.1"
    assert d.data.params["depth"] == "6"
    assert d.data.metrics["score"] == pytest.approx(0.70)
    assert d.data.metrics["auprc_train_M5"] == pytest.approx(0.6)
    p = kids["2"]
    assert p.data.tags["status"] == "pruned"
    assert "score" not in p.data.metrics
    assert sum(k.startswith("auprc_") for k in p.data.metrics) == 4
    assert {"git_commit", "git_dirty"} <= set(d.data.tags)


def test_log_search_summary(store) -> None:
    tracking.open_experiment("catboost-stage1")
    study = _search_study()
    run_id = tracking.create_search_run(
        {"fingerprint": "abc"}, study_name="catboost-stage1"
    )
    tracking.log_search_summary(study, run_id)
    tracking.log_search_summary(study, run_id)
    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.data.tags["run_kind"] == "search"
    assert run.data.params["fingerprint"] == "abc"
    m = run.data.metrics
    for key in (
        "configurations_used",
        "hours_used",
        "n_complete",
        "n_pruned",
        "n_failed",
        "n_interrupted",
        "best_score",
        "best_configuration",
        "defaults_score",
        "gain_over_defaults",
        "budget_spent",
    ):
        assert key in m
    assert m["best_configuration"] == 1
    assert m["gain_over_defaults"] == pytest.approx(0.05)
    files = [f.path for f in client.list_artifacts(run_id)]
    assert sorted(files) == ["configurations.parquet", "search_space.json"]


def test_log_cv_extra_tags(store) -> None:
    parent_id = tracking.log_cv(
        _result(),
        {"threshold": 0.5},
        feature="003-catboost-stage1-search",
        tags={"search_run_id": "xyz", "selected_maximum": "true"},
    )
    tags = MlflowClient().get_run(parent_id).data.tags
    assert tags["search_run_id"] == "xyz" and tags["selected_maximum"] == "true"
    assert tags["run_kind"] == "cv_parent"


# --- stage-2 records (004) -------------------------------------------------------


def test_log_cv_without_traces_logs_no_trace_file(store) -> None:
    result = dataclasses.replace(_result(), traces={})
    parent_id = tracking.log_cv(result, {"threshold": 0.5}, feature="x")
    client = MlflowClient()
    for child in _children(client, parent_id).values():
        assert {f.path for f in client.list_artifacts(child.info.run_id)} == {
            "events.parquet"
        }
    assert client.get_run(parent_id).data.metrics["event_f1_mean"] > 0


@pytest.fixture(scope="module")
def stage2_parts():
    from test_stage2 import SMALL, _synthetic

    from mouse_seizure import stage2

    traces, recs = _synthetic()
    definition = stage2.grid_definition(SMALL)
    grid = stage2.setting_grid(definition)
    table = stage2.score_table(traces, recs, grid)
    choices = stage2.fold_choices(table, grid)
    result = stage2.nested_result(traces, recs, choices, grid)
    frozen = stage2.frozen_choice(table, grid)
    return definition, grid, table, choices, result, frozen


def _log_candidate(stage2_parts, candidate) -> str:
    from mouse_seizure import config, stage2

    definition, _grid, table, choices, result, frozen = stage2_parts
    settings, tags, artifacts, metrics = stage2.candidate_record(
        candidate,
        table,
        choices,
        frozen,
        definition,
        seconds=12.5,
        source_experiment="catboost-stage1",
    )
    tracking.open_experiment(config.STAGE2.experiment)
    return tracking.log_cv(
        result,
        settings,
        feature=tracking.STAGE2_FEATURE,
        extra_artifacts=artifacts,
        extra_metrics=metrics,
        tags=tags,
    )


def test_stage2_candidate_run_layout(store, stage2_parts) -> None:
    from mouse_seizure import config, stage2

    candidate = config.CANDIDATES[0]
    run_id = _log_candidate(stage2_parts, candidate)
    client = MlflowClient()
    run = client.get_run(run_id)
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics

    assert tags["feature"] == "004-catboost-stage2-search"
    assert tags["run_kind"] == "cv_parent" and tags["stage"] == "2"
    assert tags["candidate"] == candidate.name
    assert tags["source_run_id"] == candidate.run_id
    assert tags["source_experiment"] == "catboost-stage1"
    assert tags["selected_maximum"] == "true"
    assert tags["score_table_run_id"] == "computed"
    assert {"git_commit", "git_dirty"} <= set(tags)

    assert params["candidate"] == candidate.name
    assert params["configuration"] == str(candidate.configuration)
    assert params["class_weights"] == candidate.class_weights
    assert params["auprc_rank"] == str(candidate.auprc_rank)
    assert params["grid_size"] == "64"
    assert params["grid_hash"] == stage2.grid_hash(stage2_parts[0])
    assert params["tie_break"] == "lowest setting index"
    assert params["bridge_cap_s"] == str(config.STAGE2.bridge_cap_s)
    assert params["selection_hash"] == stage2.selection_hash(stage2_parts[0])
    assert int(params["n_selectable"]) <= 64
    for f in ("setting_id", *stage2.FIELDS):
        assert f"frozen.{f}" in params

    for key in (
        "event_f1_mean",
        "event_sensitivity_mean",
        "false_alarms_per_hour_mean",
        "provisional_event_f1_mean",
        "provisional_event_sensitivity_mean",
        "provisional_false_alarms_per_hour_mean",
        "frozen_mean_event_f1",
        "frozen_mean_event_sensitivity",
        "frozen_mean_false_alarms_per_hour",
        "provisional_burden_error_eph_mean",
        "provisional_abs_burden_error_eph_mean",
        "n_edge_folds",
        "n_bound_folds",
        "seconds",
    ):
        assert key in metrics, key
    assert metrics["seconds"] == 12.5

    files = {f.path for f in client.list_artifacts(run_id)}
    assert {
        "per_animal_metrics.parquet",
        "summary.parquet",
        "metric_jobs.json",
        "recordings_used.json",
        "score_table.parquet",
        "fold_choices.parquet",
        "frozen_setting.json",
        "setting_grid.json",
    } <= files
    logged = pl.read_parquet(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="score_table.parquet"
        )
    )
    assert logged.equals(stage2_parts[2])
    grid_json = json.loads(
        mlflow.artifacts.load_text(f"runs:/{run_id}/setting_grid.json")
    )
    assert stage2.setting_grid(grid_json) == stage2_parts[1]

    kids = _children(client, run_id)
    assert len(kids) == 8
    child = kids["train_M1"]
    for p in (
        "training_animals",
        "pp.setting_id",
        "pp.onset",
        "pp.continuation",
        "pp.smooth_s",
        "pp.merge_gap_s",
        "pp.min_duration_s",
        "edge_flags",
        "bound_flags",
    ):
        assert p in child.data.params, p
    assert {"inner_mean_event_f1", "n_tied", "event_f1"} <= set(child.data.metrics)
    assert {f.path for f in client.list_artifacts(child.info.run_id)} == {
        "events.parquet"
    }


def test_find_stage2_score_table(store, stage2_parts) -> None:
    from mouse_seizure import config, stage2

    tracking.open_experiment(config.STAGE2.experiment)
    candidate = config.CANDIDATES[0]
    ghash = stage2.grid_hash(stage2_parts[0])
    assert tracking.find_stage2_score_table(candidate.run_id, ghash) is None
    first = _log_candidate(stage2_parts, candidate)
    _log_candidate(stage2_parts, candidate)
    assert tracking.find_stage2_score_table(candidate.run_id, ghash) == first
    assert tracking.find_stage2_score_table(candidate.run_id, "other") is None
    assert tracking.find_stage2_score_table("other-run", ghash) is None


def _summary_inputs(run_ids: dict[str, str]):
    from mouse_seizure import config, stage2

    selection = {
        "rule": stage2.RULE,
        "reference": "c26",
        "alpha": 0.05,
        "candidates": [
            {"name": n, "mean_nested_event_f1": 0.8, "p_vs_reference": None}
            | {"qualifies": False}
            for n in run_ids
        ],
        "chosen": "c26",
        "chosen_run_id": "stage2-c26",
        "frozen_setting": {"setting_id": 3, "onset": 0.9},
        "chosen_means": {
            "event_f1": 0.81,
            "event_sensitivity": 0.9,
            "false_alarms_per_hour": 4.0,
            "burden_error_eph": -0.2,
            "abs_burden_error_eph": 5.0,
        },
        "untuned_qualifies": False,
        "outcome": "orders_agree",
    }
    comparisons = pl.DataFrame({"comparison": ["class_weights"], "p": [0.3]})
    two = pl.DataFrame({"model": ["c26"], "postprocessing": ["nested"]})
    rankings = pl.DataFrame({"candidate": ["c26"], "auprc_rank": [1]})
    settings = {
        "rule": stage2.RULE,
        "alpha": config.STAGE2.alpha,
        "reference": config.STAGE2.reference,
        "grid_hash": "g1",
        "bridge_cap_s": 2.0,
        "selection_hash": "h1",
        **{f"candidate.{n}": r for n, r in run_ids.items()},
        **{f"stage2.{n}": f"s-{n}" for n in run_ids},
    }
    return selection, comparisons, two, rankings, settings


def test_stage2_summary_run_and_lookup(store) -> None:
    from mouse_seizure import config

    tracking.open_experiment(config.STAGE2.experiment)
    run_ids = {"c26": "r26", "untuned": "rU"}
    assert tracking.find_stage2_summary("h1", run_ids) is None
    run_id = tracking.log_stage2_summary(*_summary_inputs(run_ids))
    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.data.tags["run_kind"] == "stage2_summary"
    assert run.data.tags["feature"] == "004-catboost-stage2-search"
    assert run.data.tags["chosen_candidate"] == "c26"
    assert run.data.tags["chosen_run_id"] == "stage2-c26"
    assert run.data.tags["outcome"] == "orders_agree"
    assert "verdict" not in run.data.tags
    assert run.data.params["candidate.c26"] == "r26"
    assert run.data.metrics["chosen_mean_nested_event_f1"] == pytest.approx(0.81)
    assert run.data.metrics["chosen_false_alarms_per_hour_mean"] == pytest.approx(4.0)
    assert run.data.metrics["chosen_burden_error_eph_mean"] == pytest.approx(-0.2)
    assert run.data.metrics["chosen_abs_burden_error_eph_mean"] == pytest.approx(5.0)
    assert run.data.metrics["untuned_qualifies"] == 0
    assert run.data.metrics["n_comparisons"] == 1
    files = {f.path for f in client.list_artifacts(run_id)}
    assert files == {
        "selection.json",
        "comparisons.parquet",
        "two_by_two.parquet",
        "rankings.parquet",
    }
    sel = json.loads(mlflow.artifacts.load_text(f"runs:/{run_id}/selection.json"))
    assert sel["frozen_setting"]["setting_id"] == 3

    assert tracking.find_stage2_summary("h1", run_ids) == run_id
    assert tracking.find_stage2_summary("h2", run_ids) is None
    assert tracking.find_stage2_summary("h1", {**run_ids, "c26": "other"}) is None
    assert tracking.find_stage2_summary("h1", {"c26": "r26"}) is None


def test_stage2_lookups_are_per_experiment(store) -> None:
    """007: a U-Net summary lives in its own experiment, with extra tables and its
    feature tag; CatBoost's lookup does not see it."""
    from mouse_seizure import config

    tracking.open_experiment(config.UNET_STAGE2.experiment)
    run_ids = {"c27": "r27", "untuned": "rU"}
    cross = pl.DataFrame({"metric": ["event_f1"], "p": [0.4], "reporting_only": [True]})
    run_id = tracking.log_stage2_summary(
        *_summary_inputs(run_ids),
        feature="007-unet-stage2-search",
        extra_tables={"cross_model": cross},
    )
    run = MlflowClient().get_run(run_id)
    assert run.data.tags["feature"] == "007-unet-stage2-search"
    files = {f.path for f in MlflowClient().list_artifacts(run_id)}
    assert "cross_model.parquet" in files
    assert tracking.download_artifact(run_id, "cross_model.parquet").exists()
    assert (
        tracking.find_stage2_summary("h1", run_ids, config.UNET_STAGE2.experiment)
        == run_id
    )
    assert tracking.find_stage2_summary("h1", run_ids) is None
    assert (
        tracking.find_stage2_score_table("r27", "g1", config.UNET_STAGE2.experiment)
        is None
    )


def test_load_per_animal_and_find_cv_run(store) -> None:
    result = _result()
    assert tracking.find_cv_run(EXPERIMENT, "abc") is None
    assert tracking.find_cv_run("no-such-experiment", "abc") is None
    first = tracking.log_cv(result, {"settings_hash": "abc"}, feature="005")
    tracking.log_cv(result, {"settings_hash": "abc"}, feature="005")
    tracking.log_cv(result, {"settings_hash": "xyz"}, feature="005")
    assert tracking.find_cv_run(EXPERIMENT, "abc") == first
    assert tracking.load_per_animal(first).equals(result.per_animal)


def test_log_table_run(store) -> None:
    table = pl.DataFrame({"metric": ["event_f1"], "p": [0.5]})
    run_id = tracking.log_table_run(
        "compare",
        {"comparisons": table},
        params={"a": "1"},
        metrics={"x": 0.25, "y": math.nan},
        tags={"run_kind": "comparison"},
    )
    run = MlflowClient().get_run(run_id)
    assert run.data.tags["run_kind"] == "comparison"
    assert run.data.params == {"a": "1"}
    assert run.data.metrics == {"x": 0.25}
    path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="comparisons.parquet"
    )
    assert pl.read_parquet(path).equals(table)
