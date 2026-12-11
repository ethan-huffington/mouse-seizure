import numpy as np
import polars as pl

from mouse_seizure import config
from mouse_seizure.windows import build_window_table, window_labels


def _table(n: int, mask: np.ndarray | None = None) -> pl.DataFrame:
    x = np.random.default_rng(0).normal(size=n).astype(np.float32)
    m = np.zeros(n, dtype=np.uint8) if mask is None else mask
    return build_window_table(x, m, recording_id="Day1_M1", animal_id="train_M1")


def test_row_count_and_starts() -> None:
    n = 400 * 60 + 123
    table = _table(n)
    assert table.height == (n - 800) // 200 + 1
    np.testing.assert_allclose(np.diff(table["start_s"].to_numpy()), 0.5)
    assert table["start_s"][0] == 0.0


def test_schema() -> None:
    table = _table(4000)
    assert table.columns == [
        "recording_id",
        "animal_id",
        "start_s",
        "label",
        *config.DESCRIPTORS,
    ]
    assert table.schema["label"] == pl.Int8
    for name in config.DESCRIPTORS:
        assert table.schema[name] == pl.Float32
        assert np.isfinite(table[name].to_numpy()).all()


def test_majority_label_is_strict() -> None:
    mask = np.zeros(800 * 3, dtype=np.uint8)
    labels_400 = mask.copy()
    labels_400[:400] = 1
    assert window_labels(labels_400)[0] == 0
    labels_401 = mask.copy()
    labels_401[:401] = 1
    assert window_labels(labels_401)[0] == 1


def test_flat_signal_gives_finite_descriptors() -> None:
    x = np.zeros(4000, dtype=np.float32)
    table = build_window_table(x, np.zeros(4000, np.uint8), "Day1_M1", "train_M1")
    for name in config.DESCRIPTORS:
        assert np.isfinite(table[name].to_numpy()).all()


def test_short_recording_yields_no_windows() -> None:
    assert _table(799).height == 0


def test_rhythm_raises_band_power() -> None:
    fs = 400
    t = np.arange(800) / fs
    noise = np.random.default_rng(0).normal(size=800)
    swd = noise + 5 * np.sin(2 * np.pi * 6 * t)
    x = np.concatenate([noise, swd]).astype(np.float32)
    table = build_window_table(x, np.zeros(1600, np.uint8), "Day1_M1", "train_M1")
    power = table["rel_power_4_10"].to_numpy()
    assert power[-1] > power[0]
