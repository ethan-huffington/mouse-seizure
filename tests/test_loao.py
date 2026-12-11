import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import synthetic_recording

from mouse_seizure import loao, prepare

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
    with pytest.raises(ValueError, match="20240209_M3_MAT"):
        loao.run(recs)


@pytest.fixture
def synthetic_cv(tmp_dirs, write_mat):
    """Eight synthetic training animals, prepared through the real cache."""
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        events = [(20.0 + 40 * j, 26.0 + 40 * j) for j in range(5)]
        x, m = synthetic_recording(240, 1000, events, seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    return loao.run(prepare.load_recordings("train"))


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
    again = loao.run(prepare.load_recordings("train"))
    assert again.per_animal.equals(synthetic_cv.per_animal, null_equal=True)
    np.testing.assert_array_equal(
        again.traces["train_M2"]["probability"].to_numpy(),
        synthetic_cv.traces["train_M2"]["probability"].to_numpy(),
    )
