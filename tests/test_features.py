import numpy as np
import polars as pl
import pytest

from mouse_seizure import config
from mouse_seizure.features import FEATURE_NAMES, REGISTRY, build_feature_table, compute
from mouse_seizure.windows import build_window_table, n_windows

FAMILIES = {"morphology", "rhythmicity", "spectral", "wavelet", "complexity"}
FS = config.TARGET_FS


def _t(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * FS)) / FS


def test_registry() -> None:
    assert len(REGISTRY) == 29  # capped at about 30 (owner decision)
    assert len(set(FEATURE_NAMES)) == 29
    assert {f.family for f in REGISTRY} == FAMILIES
    assert all(f.definition and "\n" not in f.definition for f in REGISTRY)
    assert FEATURE_NAMES == tuple(f.name for f in REGISTRY)


def _check(out: dict[str, np.ndarray], n: int) -> None:
    assert tuple(out) == FEATURE_NAMES
    for name, v in out.items():
        assert v.dtype == np.float32, name
        assert v.shape == (n,), name
        assert np.isfinite(v).all(), name


def test_noise_finite() -> None:
    x = np.random.default_rng(0).normal(size=FS * 30)
    _check(compute(x), n_windows(len(x)))


@pytest.mark.parametrize(
    "signal",
    [
        np.zeros(FS * 10),
        np.clip(np.random.default_rng(1).normal(size=FS * 10) * 5, -1, 1),  # saturated
        np.r_[np.zeros(FS * 5), np.random.default_rng(2).normal(size=FS * 5)],
    ],
    ids=["flat", "saturated", "half-flat"],
)
def test_degenerate_signals_finite(signal: np.ndarray) -> None:
    _check(compute(signal), n_windows(len(signal)))


def test_short_signal_has_no_windows() -> None:
    _check(compute(np.zeros(799)), 0)


def test_spike_wave_burst_moves_expected_features() -> None:
    rng = np.random.default_rng(3)
    t = _t(20)
    noise = rng.normal(size=len(t))
    burst = noise + 6 * np.sin(2 * np.pi * 6 * t)
    out_noise, out_burst = compute(noise), compute(burst)
    for name in ("autocorr_peak", "rel_fundamental", "log_teager_energy"):
        assert out_burst[name].mean() > out_noise[name].mean(), name
    assert np.median(out_burst["autocorr_freq"]) == pytest.approx(6.0, abs=0.3)


def test_spectral_peak_of_sine() -> None:
    out = compute(np.sin(2 * np.pi * 6 * _t(10)))
    np.testing.assert_allclose(out["spectral_peak_freq"], 6.0, atol=0.5)


def test_hjorth_mobility_of_sine() -> None:
    f = 6.0
    out = compute(np.sin(2 * np.pi * f * _t(10)))
    np.testing.assert_allclose(out["hjorth_mobility"], 2 * np.pi * f / FS, rtol=0.01)


def test_feature_table_aligns_with_window_table() -> None:
    x = np.random.default_rng(4).normal(size=FS * 30).astype(np.float32)
    mask = np.zeros(len(x), dtype=np.uint8)
    mask[FS * 10 : FS * 16] = 1
    windows = build_window_table(x, mask, "Day1_M1", "train_M1")
    table = build_feature_table(windows, x)
    base = ["recording_id", "animal_id", "start_s", "label"]
    assert table.columns == [*base, *FEATURE_NAMES]
    assert table.select(base).equals(windows.select(base))
    for name in FEATURE_NAMES:
        assert table.schema[name] == pl.Float32
