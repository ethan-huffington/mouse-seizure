"""Test-split evaluation (008): seed rule, scoring path, pre-registration, run-once,
comparisons, seed spread and the evaluation core, on synthetic data only."""

import dataclasses
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest

from mouse_seizure import config, final, tracking, unet
from mouse_seizure.events import PROVISIONAL, form_events
from mouse_seizure.loao import FoldFit, folds
from mouse_seizure.scoring import animal_metrics, score_recording

TRAIN = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]
TEST = [f"test_M{i}" for i in (1, 2, 3, 4)]


@dataclass(frozen=True)
class Rec:
    recording_id: str
    animal_id: str
    duration_s: float
    events: np.ndarray
    split: str
    excluded: bool = False


def _recs(animals: list[str], split: str, seed: int = 0) -> list[Rec]:
    rng = np.random.default_rng(seed)
    out = []
    for animal in animals:
        on = np.sort(rng.choice(np.arange(10, 200, 15), size=5, replace=False))
        events = np.column_stack([on, on + rng.uniform(2.0, 8.0, size=5)])
        out.append(Rec(f"{split}_{animal}", animal, 240.0, events, split))
    return out


def _table(rec: Rec) -> pl.DataFrame:
    start = np.arange(0, rec.duration_s - config.WINDOW_S + 1e-9, config.STEP_S)
    mid = start + config.WINDOW_S / 2
    label = np.zeros(len(start), dtype=np.int8)
    for on, off in rec.events:
        label[(mid >= on) & (mid < off)] = 1
    return pl.DataFrame(
        {
            "recording_id": [rec.recording_id] * len(start),
            "animal_id": [rec.animal_id] * len(start),
            "start_s": start,
            "label": label,
        }
    )


def _tables(recs: list, family: str) -> dict:
    return {r.recording_id: _table(r) for r in recs}


RECIPES = (
    config.FinalRecipe("cb", "catboost", "s1", "t1", True, (0, 1, 2)),
    config.FinalRecipe("cbu", "catboost", "s2", "t2", False, (0,)),
    config.FinalRecipe("un", "unet", "s3", "t3", True, (0, 1, 2)),
    config.FinalRecipe("unu", "unet", "s4", "t4", False, (0,)),
)
FROZEN = {
    "onset": 0.5,
    "continuation": 0.3,
    "smooth_s": 1.0,
    "merge_gap_s": 1.0,
    "min_duration_s": 1.0,
}


def _defn() -> dict:
    return json.loads(
        json.dumps(
            {
                "recipes": [
                    {
                        "name": r.name,
                        "family": r.family,
                        "seeds": list(r.seeds),
                        "window_s": config.WINDOW_S,
                        "frozen_setting": FROZEN,
                        "params": {},
                        "stage2_run_id": r.stage2_run_id,
                    }
                    for r in RECIPES
                ],
                "pipelines": final.pipeline_specs(RECIPES),
                "comparisons": final.comparison_specs(RECIPES),
                "provisional_setting": dataclasses.asdict(PROVISIONAL),
                "alpha": 0.05,
            }
        )
    )


class StubModel:
    def save_model(self, path: str) -> None:
        Path(path).write_text("stub")


def _stub_refit(recipe, seed, recordings, tables, fold) -> FoldFit:
    assert fold.held_out == () and fold.name == "final"
    assert set(fold.training_animals) == set(TRAIN)
    rng = np.random.default_rng(seed + 10 * len(recipe["name"]))

    def predict(table: pl.DataFrame) -> np.ndarray:
        y = table["label"].to_numpy().astype(np.float64)
        return np.clip(0.75 * y + rng.uniform(0, 0.4, len(y)), 0, 1)

    return FoldFit(predict=predict, metrics={"train_seconds": 1.0}, model=StubModel())


# --- seed rule and the scoring path -------------------------------------------------


def test_fold_seed_for_final_fold_and_development_unchanged() -> None:
    for f in folds(TRAIN):
        assert unet.fold_seed(2, f) == 2000 + sorted(TRAIN).index(f.evaluation_animal)
    ff = final.FinalFold(tuple(TRAIN))
    assert ff.held_out == () and ff.name == "final"
    assert unet.fold_seed(0, ff) == 8 and unet.fold_seed(2, ff) == 2008
    assert final.final_seed({"family": "unet"}, 1) == 1008
    assert final.final_seed({"family": "catboost"}, 1) == 1


def test_catboost_params_set_seed_and_types() -> None:
    p = final.catboost_params(
        {"depth": "8", "learning_rate": "0.05", "auto_class_weights": "None"}, 2
    )
    assert p == {
        "depth": 8,
        "learning_rate": 0.05,
        "auto_class_weights": None,
        "random_seed": 2,
    }
    assert final.catboost_params({}, 0) == {"random_seed": 0}


def test_unet_params_round_trip() -> None:
    logged = {
        f: (",".join(map(str, v)) if isinstance(v, tuple) else str(v))
        for f, v in config.UNET.as_dict().items()
    }
    assert final.unet_params(logged) == config.UNET


def test_score_equals_animal_metrics() -> None:
    recs = _recs(TEST, "test")
    fit = _stub_refit({"name": "x"}, 0, recs, {}, final.FinalFold(tuple(TRAIN)))
    tables = _tables(recs, "catboost")
    traces = final.predict(fit, recs, tables)
    per, events = final.score(traces, recs, PROVISIONAL, config.WINDOW_S)
    assert per["evaluation_animal"].to_list() == sorted(TEST)
    for rec in recs:
        t = traces[rec.recording_id]
        p = t["probability"].to_numpy()
        pred = form_events(t["start_s"].to_numpy(), p, rec.duration_s)
        want = animal_metrics(
            [score_recording(rec.events, pred, rec.duration_s)],
            t["label"].to_numpy(),
            p,
        )
        got = per.filter(pl.col("evaluation_animal") == rec.animal_id).row(
            0, named=True
        )
        for k, v in want.items():
            assert got[k] == v or (math.isnan(got[k]) and math.isnan(v))
    assert events.columns == ["recording_id", "onset_s", "offset_s"]


def test_test_metrics_has_no_burden() -> None:
    per = pl.DataFrame(
        {
            "evaluation_animal": ["test_M1"],
            "event_f1": [0.8],
            "burden_error_eph": [1.0],
            "abs_burden_error_eph": [1.0],
        }
    )
    out = final.test_metrics(per)
    assert not set(final.BURDEN_COLUMNS) & set(out.columns)
    assert "event_f1" in out.columns


# --- pre-registration ---------------------------------------------------------------


def _git(tracked: bool = True, changed: bool = False):
    def git(*args: str) -> subprocess.CompletedProcess:
        code = 0
        if args[0] == "ls-files":
            code = 0 if tracked else 1
        elif args[0] == "diff":
            code = 1 if changed else 0
        return subprocess.CompletedProcess(args, code)

    return git


LIVE = {
    "recipes": [{"name": "cb", "seeds": [0, 1, 2], "frozen_setting": FROZEN}],
    "scoring": config.SCORING.as_dict(),
    "cache_key": "abc",
    "test_recordings": ["20240209_M1_MAT"],
    "code_hash": "c0de",
}


@pytest.fixture
def prereg(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    path = tmp_path / "preregistration.json"
    final.write_preregistration(path, json.loads(json.dumps(LIVE)))
    return path


def test_hash_round_trip_and_tamper(prereg) -> None:
    doc = json.loads(prereg.read_text())
    assert final.verify_hash(doc)
    doc["cache_key"] = "xyz"
    assert not final.verify_hash(doc)


def test_matching_preregistration_passes(prereg) -> None:
    assert final.check_preregistration(prereg, LIVE, git=_git()) == []


def test_untracked_or_modified_file_refused(prereg) -> None:
    assert (
        "not committed"
        in final.check_preregistration(prereg, LIVE, git=_git(tracked=False))[0]
    )
    assert (
        "changed since"
        in final.check_preregistration(prereg, LIVE, git=_git(changed=True))[0]
    )


def test_missing_file_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "ROOT", tmp_path)
    out = final.check_preregistration(tmp_path / "nope.json", LIVE, git=_git())
    assert "does not exist" in out[0]


def test_broken_hash_refused(prereg) -> None:
    doc = json.loads(prereg.read_text())
    doc["hash"] = "0" * 64
    prereg.write_text(json.dumps(doc))
    assert any(
        "hash" in p for p in final.check_preregistration(prereg, LIVE, git=_git())
    )


@pytest.mark.parametrize(
    ("change", "where"),
    [
        (lambda d: d["recipes"][0]["frozen_setting"].update(onset=0.6), "onset"),
        (lambda d: d["recipes"][0]["seeds"].append(3), "seeds"),
        (lambda d: d["scoring"].update(toleranceStart=30.0), "toleranceStart"),
        (lambda d: d.update(cache_key="other"), "cache_key"),
        (lambda d: d["test_recordings"].append("x"), "test_recordings"),
        (lambda d: d.update(code_hash="changed"), "code_hash"),
    ],
)
def test_any_changed_value_is_refused(prereg, change, where) -> None:
    live = json.loads(json.dumps(LIVE))
    change(live)
    problems = final.check_preregistration(prereg, live, git=_git())
    assert len(problems) == 1 and where in problems[0]


# --- run once -----------------------------------------------------------------------


@pytest.fixture
def store(tmp_dirs):
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    yield
    mlflow.set_tracking_uri(None)


def test_completed_run_found_and_incomplete_ignored(store) -> None:
    assert final.completed_run() is None
    with mlflow.start_run():
        mlflow.set_tags({"run_kind": "test_attempt"})
    assert final.completed_run() is None and len(final.attempts()) == 1
    with mlflow.start_run() as run:
        mlflow.set_tags({"run_kind": "test_attempt", "complete": "true"})
    assert final.completed_run() == run.info.run_id


# --- comparisons and spread ---------------------------------------------------------


def _per(values: list[float], metric: str = "event_f1") -> pl.DataFrame:
    return pl.DataFrame({"evaluation_animal": TEST, metric: values})


def test_compare_drops_undefined_and_labels_reporting_only() -> None:
    out = final.compare(
        "x",
        "a",
        _per([0.9, 0.8, math.nan, 0.7]),
        "b",
        _per([0.5, 0.6, 0.7, 0.4]),
        ["event_f1"],
    ).row(0, named=True)
    assert out["n"] == 3 and out["dropped"] == "test_M3"
    assert out["reporting_only"] and out["computable"]
    assert out["mean_diff"] == pytest.approx((0.4 + 0.2 + 0.3) / 3)


def test_compare_not_computable_and_all_zero() -> None:
    nan = math.nan
    out = final.compare(
        "x", "a", _per([0.9, nan, nan, nan]), "b", _per([0.5] * 4), ["event_f1"]
    ).row(0, named=True)
    assert not out["computable"] and out["noise"] and out["n"] == 1
    same = final.compare("x", "a", _per([0.5] * 4), "b", _per([0.5] * 4), ["event_f1"])
    assert same["p"][0] == 1.0 and same["n_nonzero"][0] == 0


def test_comparison_specs_leave_out_auprc_across_families() -> None:
    specs = {c["comparison"]: c for c in final.comparison_specs(RECIPES)}
    assert set(specs) == {
        "family",
        "model:catboost",
        "model:unet",
        "postprocessing:catboost",
        "postprocessing:unet",
    }
    assert specs["family"]["a"] == "un/frozen/seed0"
    assert specs["family"]["b"] == "cb/frozen/seed0"
    for name in ("family", "postprocessing:catboost", "postprocessing:unet"):
        assert "auprc" not in specs[name]["metrics"]
    assert "auprc" in specs["model:unet"]["metrics"]


def test_pipeline_specs() -> None:
    names = [p["name"] for p in final.pipeline_specs(RECIPES)]
    assert len(names) == 10
    assert names[:5] == [
        "cb/frozen/seed0",
        "cb/provisional/seed0",
        "cb/frozen/seed1",
        "cb/frozen/seed2",
        "cbu/frozen/seed0",
    ]
    roles = {p["name"]: p["role"] for p in final.pipeline_specs(RECIPES)}
    assert roles["un/frozen/seed0"] == "primary"
    assert roles["unu/frozen/seed0"] == "untuned"
    assert roles["un/frozen/seed2"] == "seed_spread"


def test_seed_spread() -> None:
    by_seed = {
        0: _per([0.8, 0.8, 0.8, 0.8]),
        1: _per([0.7, 0.8, 0.9, 0.8]),
        2: _per([0.9, 0.8, 0.7, 0.8]),
    }
    out = final.seed_spread(by_seed, metrics=("event_f1",))
    m1 = out.filter(pl.col("evaluation_animal") == "test_M1").row(0, named=True)
    assert m1["range"] == pytest.approx(0.2) and m1["sd"] == pytest.approx(0.1)
    overall = out.filter(pl.col("evaluation_animal") == "all").row(0, named=True)
    assert overall["sd"] == pytest.approx(0.0, abs=1e-12)


# --- the evaluation core ------------------------------------------------------------


def test_evaluate_end_to_end() -> None:
    train, test = _recs(TRAIN, "train", 1), _recs(TEST, "test", 2)
    defn = _defn()
    res = final.evaluate(
        defn, train, test, _tables, _stub_refit, progress=lambda s: None
    )
    assert len(res.refits) == 8
    assert set(res.per_animal) == {p["name"] for p in defn["pipelines"]}
    for per in res.per_animal.values():
        assert per["evaluation_animal"].to_list() == sorted(TEST)
        assert not set(final.BURDEN_COLUMNS) & set(per.columns)
    assert res.comparisons["reporting_only"].all()
    assert set(res.comparisons["comparison"]) == {
        c["comparison"] for c in defn["comparisons"]
    }
    assert set(res.seed_spread) == {"cb", "un"}
    for r in res.refits:
        assert set(r.traces) == {t.recording_id for t in test}


def test_evaluate_refuses_mixed_splits() -> None:
    train = _recs(TRAIN, "train")
    with pytest.raises(ValueError, match="mixed"):
        final.evaluate(_defn(), train, train[:2], _tables, _stub_refit)


def test_rehearsal_refuses_test_recordings() -> None:
    with pytest.raises(ValueError, match="training recordings only"):
        final.rehearse({"family": "catboost"}, _recs(TEST, "test"))


def test_logged_runs_hold_no_burden(store, tmp_path) -> None:
    train, test = _recs(TRAIN, "train", 1), _recs(TEST, "test", 2)
    defn = _defn()
    res = final.evaluate(
        defn, train, test, _tables, _stub_refit, progress=lambda s: None
    )
    recipe = defn["recipes"][0]
    with mlflow.start_run():
        refit_run = final.log_refit(res.refits[0], recipe, 0, tmp_path)
        spec = defn["pipelines"][0]
        run = final.log_pipeline(
            spec,
            recipe,
            refit_run,
            res.per_animal[spec["name"]],
            res.events[spec["name"]],
            FROZEN,
            tmp_path,
        )
    logged = mlflow.get_run(run)
    assert not any("burden" in k for k in logged.data.metrics)
    assert logged.data.tags["refit_run_id"] == refit_run
    assert "event_sensitivity_mean" in logged.data.metrics
    names = {a.path for a in mlflow.MlflowClient().list_artifacts(refit_run)}
    assert {"model.cbm", "trace.parquet"} <= names
