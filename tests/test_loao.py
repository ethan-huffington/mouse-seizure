import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import synthetic_recording

from mouse_seizure import baseline, catboost_model, config, features, loao, prepare
from mouse_seizure.windows import window_table

TRAIN_IDS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]


def test_folds_hold_out_each_animal_once() -> None:
    folds = loao.folds(TRAIN_IDS)
    assert len(folds) == 8
    assert sorted(f.evaluation_animal for f in folds) == sorted(TRAIN_IDS)
    for f in folds:
        assert f.evaluation_animal not in f.training_animals
        assert set(f.training_animals) | {f.evaluation_animal} == set(TRAIN_IDS)
        assert len(f.training_animals) == 7


def test_folds_reject_test_animals() -> None:
    with pytest.raises(ValueError, match="test_M3"):
        loao.folds([*TRAIN_IDS[:7], "test_M3"])


def test_run_rejects_test_split_before_any_work() -> None:
    recs = [
        SimpleNamespace(
            recording_id=f"Day1_M{i}", split="train", animal_id=f"train_M{i}"
        )
        for i in range(1, 8)
    ]
    recs.append(
        SimpleNamespace(
            recording_id="20240209_M3_MAT", split="test", animal_id="test_M3"
        )
    )

    def must_not_fit(*_):
        raise AssertionError("fit_fold called before the split check")

    with pytest.raises(ValueError, match="20240209_M3_MAT"):
        loao.run(recs, {}, must_not_fit)


def _window_tables(recordings) -> dict:
    return {r.recording_id: window_table(r)[0] for r in recordings}


@pytest.fixture
def synthetic_cv(tmp_dirs, write_mat):
    """Eight synthetic training animals, prepared through the real cache."""
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        events = [(20.0 + 40 * j, 26.0 + 40 * j) for j in range(5)]
        x, m = synthetic_recording(240, 1000, events, seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    recs = prepare.load_recordings("train")
    return loao.run(recs, _window_tables(recs), baseline.fit_fold)


def test_run_end_to_end_on_synthetic_animals(synthetic_cv) -> None:
    result = synthetic_cv
    assert result.per_animal.height == 8
    assert sorted(result.per_animal["evaluation_animal"]) == sorted(TRAIN_IDS)
    assert all(r.startswith("Day") for r in result.recordings_used)
    # A loud 6 Hz burst is easy: every animal's events are mostly found.
    assert min(result.per_animal["event_sensitivity"]) >= 0.8
    assert set(result.traces) == set(result.events) == set(TRAIN_IDS)
    ev = result.events["train_M1"]
    assert ev.columns == ["recording_id", "onset_s", "offset_s"]
    assert (ev["offset_s"] - ev["onset_s"]).min() >= 1.0
    summary = result.summary.filter(pl.col("metric") == "event_sensitivity")
    assert summary.height == 1
    assert summary["n"][0] == 8
    assert not math.isnan(summary["mean"][0])


def test_run_is_reproducible(synthetic_cv) -> None:
    recs = prepare.load_recordings("train")
    again = loao.run(recs, _window_tables(recs), baseline.fit_fold)
    assert again.per_animal.equals(synthetic_cv.per_animal, null_equal=True)
    np.testing.assert_array_equal(
        again.traces["train_M2"]["probability"].to_numpy(),
        synthetic_cv.traces["train_M2"]["probability"].to_numpy(),
    )


def test_traces_carry_animal_id(synthetic_cv) -> None:
    trace = synthetic_cv.traces["train_M3"]
    assert trace.columns == [
        "recording_id",
        "animal_id",
        "start_s",
        "probability",
        "label",
    ]
    assert trace["animal_id"].unique().to_list() == ["train_M3"]


def test_fit_fold_never_sees_evaluation_animal(tmp_dirs, write_mat) -> None:
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        x, m = synthetic_recording(60, 1000, [(20.0, 26.0)], seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    recs = prepare.load_recordings("train")
    seen = []

    def spy(fold, training_tables):
        assert fold.evaluation_animal not in training_tables
        assert set(training_tables) == set(fold.training_animals)
        for tables in training_tables.values():
            for t in tables:
                assert fold.evaluation_animal not in t["animal_id"].unique().to_list()
        seen.append(fold.evaluation_animal)
        return loao.FoldFit(predict=lambda table: np.zeros(table.height))

    result = loao.run(recs, _window_tables(recs), spy)
    assert sorted(seen) == sorted(TRAIN_IDS)
    assert result.fold_artifacts["train_M1"] == {}


def _catboost_cv() -> loao.CVResult:
    recs = prepare.load_recordings("train")
    tables = {r.recording_id: features.feature_table(r)[0] for r in recs}
    return loao.run(recs, tables, catboost_model.fit_fold)


def test_catboost_end_to_end_on_synthetic_animals(
    tmp_dirs, write_mat, monkeypatch
) -> None:
    """Screening + CatBoost through the LOAO loop (US3).

    12 bursts per animal, so each training animal has enough matched pairs for the
    FDR-controlled screen to select features.
    """
    monkeypatch.setattr(config, "CATBOOST", {**config.CATBOOST, "iterations": 100})
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        events = [(20.0 + 40 * j, 26.0 + 40 * j) for j in range(12)]
        x, m = synthetic_recording(500, 1000, events, seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()

    result = _catboost_cv()
    assert result.per_animal.height == 8
    assert min(result.per_animal["event_sensitivity"]) >= 0.8
    # Each recording has exactly one trace, from the fold that held out its animal.
    for animal, trace in result.traces.items():
        assert trace["animal_id"].unique().to_list() == [animal]
    all_ids = (
        pl.concat(result.traces.values())["recording_id"].unique().sort().to_list()
    )
    assert all_ids == sorted(result.recordings_used)
    for animal in TRAIN_IDS:
        assert set(result.fold_artifacts[animal]) == {"screening", "importances"}
        assert int(result.fold_params[animal]["n_selected"]) >= 1

    again = _catboost_cv()
    assert again.per_animal.equals(result.per_animal, null_equal=True)


def test_grouped_folds_hold_out_sorted_pairs() -> None:
    folds = loao.grouped_folds(list(reversed(TRAIN_IDS)), 2)
    assert [f.held_out for f in folds] == [
        ("train_M1", "train_M2"),
        ("train_M3", "train_M4"),
        ("train_M5", "train_M6"),
        ("train_M8", "train_M9"),
    ]
    assert folds[0].name == "train_M1+train_M2"
    held = [a for f in folds for a in f.held_out]
    assert sorted(held) == sorted(TRAIN_IDS)
    for f in folds:
        assert not set(f.held_out) & set(f.training_animals)
        assert len(f.training_animals) == 6


def test_grouped_folds_reject_test_animals_and_bad_sizes() -> None:
    with pytest.raises(ValueError, match="training animals"):
        loao.grouped_folds([*TRAIN_IDS[:7], "test_M3"], 2)
    with pytest.raises(ValueError, match="divisible"):
        loao.grouped_folds(TRAIN_IDS[:7], 2)


def test_fold_held_out_and_name() -> None:
    f = loao.folds(TRAIN_IDS)[2]
    assert f.held_out == (f.evaluation_animal,)
    assert f.name == f.evaluation_animal


def test_tuned_final_run_on_synthetic_animals(tmp_dirs, write_mat, monkeypatch) -> None:
    """A tuned configuration through the 8-fold loop: one trace per recording, repeatable."""
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        events = [(20.0 + 40 * j, 26.0 + 40 * j) for j in range(12)]
        x, m = synthetic_recording(500, 1000, events, seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    recs = prepare.load_recordings("train")
    tables = {r.recording_id: features.feature_table(r)[0] for r in recs}
    params = {"iterations": 50, "depth": 4, "auto_class_weights": "SqrtBalanced"}

    result = loao.run(recs, tables, catboost_model.make_fit_fold(params))
    assert result.per_animal.height == 8
    traced = pl.concat(result.traces.values())["recording_id"].unique().sort().to_list()
    assert traced == sorted(result.recordings_used)
    assert all(p["tree_count"] == "50" for p in result.fold_params.values())

    again = loao.run(recs, tables, catboost_model.make_fit_fold(params))
    assert again.per_animal.equals(result.per_animal, null_equal=True)
    for animal in result.traces:
        np.testing.assert_array_equal(
            again.traces[animal]["probability"].to_numpy(),
            result.traces[animal]["probability"].to_numpy(),
        )


def test_run_passes_row_width_to_event_formation(tmp_dirs, write_mat) -> None:
    # 0.1 s rows with window_s = 0.1: events follow the predicted bins exactly.
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        x, m = synthetic_recording(60, 1000, [(20.0, 26.0)], seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    recs = prepare.load_recordings("train")
    tables = {
        r.recording_id: pl.DataFrame(
            {
                "recording_id": r.recording_id,
                "animal_id": r.animal_id,
                "start_s": np.arange(600) * 0.1,
                "label": np.zeros(600, dtype=np.int8),
            }
        )
        for r in recs
    }

    def fit(fold, training_tables):
        def predict(table):
            p = np.zeros(table.height)
            p[100:117] = 0.9
            return p

        return loao.FoldFit(predict=predict)

    result = loao.run(recs, tables, fit, window_s=0.1)
    ev = result.events["train_M1"]
    assert ev["onset_s"].to_list() == pytest.approx([10.0])
    assert ev["offset_s"].to_list() == pytest.approx([11.7])
