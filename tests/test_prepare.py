import json

import numpy as np
import pytest
from conftest import synthetic_recording

from mouse_seizure import config, prepare

MANIFEST_FIELDS = {
    "recording_id",
    "split",
    "animal_id",
    "source_file",
    "source_size",
    "source_mtime",
    "fs_native",
    "mid_field",
    "n_samples",
    "duration_s",
    "n_events",
    "n_truncated_dropped",
    "excluded",
    "key",
}


@pytest.fixture
def raw(tmp_dirs, write_mat):
    x, m = synthetic_recording(30, 1000, [(0.0, 2.0), (10.0, 14.0)])
    write_mat(tmp_dirs["RAW_DIR"] / "Day1_M1.mat", x, m, 1000.0)
    x, m = synthetic_recording(20, 400, [(5.0, 8.0), (18.0, 20.0)], seed=1)
    write_mat(tmp_dirs["RAW_DIR"] / "20240209_M1_MAT.mat", x, m, 400.0, column=True)
    return tmp_dirs


def _snapshot(directory):
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def test_prepare_writes_cache_and_manifest(raw) -> None:
    manifest = prepare.prepare_all()
    assert manifest["format_version"] == config.CACHE_FORMAT_VERSION
    assert len(manifest["cache_key"]) == 64
    by_id = {r["recording_id"]: r for r in manifest["recordings"]}
    assert set(by_id) == {"Day1_M1", "20240209_M1_MAT"}
    for rec in by_id.values():
        assert MANIFEST_FIELDS <= set(rec)

    train, test = by_id["Day1_M1"], by_id["20240209_M1_MAT"]
    assert (train["split"], train["animal_id"]) == ("train", "train_M1")
    assert (test["split"], test["animal_id"]) == ("test", "test_M1")
    assert train["n_samples"] == 12_000
    assert train["duration_s"] == pytest.approx(30.0)
    # Train keeps the edge event at t=0; test drops its trailing truncated event.
    assert (train["n_events"], train["n_truncated_dropped"]) == (2, 0)
    assert (test["n_events"], test["n_truncated_dropped"]) == (1, 1)

    sig = np.load(raw["PREPARED_DIR"] / "Day1_M1.signal.npy")
    mask = np.load(raw["PREPARED_DIR"] / "Day1_M1.mask.npy")
    assert sig.dtype == np.float32 and mask.dtype == np.uint8
    assert abs(sig.mean()) < 1e-3 and abs(sig.std() - 1) < 1e-3
    assert len(sig) == len(mask) == 12_000


def test_rerun_reuses_cache_byte_identical(raw, capsys) -> None:
    prepare.prepare_all()
    before = _snapshot(raw["PREPARED_DIR"])
    statuses = prepare.prepare_all(report=True)
    assert set(statuses["_status"].values()) == {"cached"}
    assert _snapshot(raw["PREPARED_DIR"]) == before


def test_settings_change_invalidates(raw, monkeypatch) -> None:
    first = prepare.prepare_all()
    monkeypatch.setattr(config, "FILTER_ORDER", 2)
    second = prepare.prepare_all(report=True)
    assert second["cache_key"] != first["cache_key"]
    assert set(second["_status"].values()) == {"built"}


def test_load_recordings_by_split(raw) -> None:
    prepare.prepare_all()
    train = prepare.load_recordings("train")
    assert [r.recording_id for r in train] == ["Day1_M1"]
    rec = train[0]
    assert rec.events.shape == (2, 2)
    assert rec.events[0, 0] == 0.0
    test = prepare.load_recordings("test")
    assert test[0].events.shape == (1, 2)
    assert test[0].n_truncated_dropped == 1


def test_dataset_totals(raw) -> None:
    manifest = prepare.prepare_all()
    totals = prepare.dataset_totals(manifest, "train")
    assert totals == {
        "recordings": 1,
        "animals": 1,
        "hours": pytest.approx(30 / 3600),
        "events": 2,
        "truncated_dropped": 0,
        "excluded": 0,
    }


def test_manifest_is_deterministic_json(raw) -> None:
    prepare.prepare_all()
    text = (raw["PREPARED_DIR"] / "manifest.json").read_text()
    assert json.loads(text)["cache_key"]


def test_unparseable_name_fails(tmp_dirs, write_mat) -> None:
    write_mat(tmp_dirs["RAW_DIR"] / "junk.mat", np.zeros(10), np.zeros(10), 400.0)
    with pytest.raises(ValueError, match="junk"):
        prepare.prepare_all()
