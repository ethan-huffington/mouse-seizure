import numpy as np
from scipy import signal as sps

from mouse_seizure.preprocess import (
    bandpass,
    drop_trailing_truncated,
    mask_to_events,
    resample_mask,
    resample_signal,
    zscore,
)


def test_resample_identity_at_target() -> None:
    x = np.random.default_rng(0).normal(size=4000)
    np.testing.assert_array_equal(resample_signal(x, 400.0), x)


def test_resample_from_1000_lengths_agree() -> None:
    for n in (10_000, 10_001, 10_003):
        x = np.random.default_rng(0).normal(size=n)
        m = np.zeros(n, dtype=np.uint8)
        assert len(resample_signal(x, 1000.0)) == len(resample_mask(m, 1000.0))
        assert len(resample_mask(m, 1000.0)) == -(-n * 2 // 5)


def test_resample_mask_binary_and_aligned() -> None:
    mask = np.zeros(10_000, dtype=np.uint8)
    mask[1234:5678] = 1
    out = resample_mask(mask, 1000.0)
    assert len(out) == 4000
    assert set(np.unique(out)) <= {0, 1}
    on = np.flatnonzero(np.diff(out.astype(int)) == 1)[0] + 1
    off = np.flatnonzero(np.diff(out.astype(int)) == -1)[0] + 1
    assert abs(on - 1234 * 0.4) <= 1
    assert abs(off - 5678 * 0.4) <= 1


def _gain(x_out: np.ndarray, x_in: np.ndarray) -> float:
    core = slice(len(x_in) // 4, 3 * len(x_in) // 4)
    return float(np.std(x_out[core]) / np.std(x_in[core]))


def test_bandpass_zero_phase_and_band() -> None:
    fs = 400
    t = np.arange(40 * fs) / fs
    ten = np.sin(2 * np.pi * 10 * t)
    out = bandpass(ten)
    lag = np.argmax(sps.correlate(out, ten, mode="full")) - (len(t) - 1)
    assert lag == 0
    assert _gain(out, ten) > 0.99
    sixty = np.sin(2 * np.pi * 60 * t)
    assert _gain(bandpass(sixty), sixty) > 0.95  # no notch
    for f in (0.2, 150.0):
        s = np.sin(2 * np.pi * f * t)
        assert _gain(bandpass(s), s) < 0.1


def test_zscore() -> None:
    x = np.random.default_rng(1).normal(5, 3, size=10_000)
    z = zscore(x)
    assert abs(z.mean()) < 1e-12
    assert abs(z.std() - 1) < 1e-12


def test_mask_to_events_keeps_edge_events() -> None:
    mask = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
    events = mask_to_events(mask, fs=10.0)
    np.testing.assert_allclose(events, [[0.0, 0.2], [0.4, 0.7], [0.8, 1.0]])


def test_mask_to_events_empty() -> None:
    assert mask_to_events(np.zeros(5, dtype=np.uint8), fs=1.0).shape == (0, 2)


def test_drop_trailing_truncated() -> None:
    mask = np.array([0, 1, 1, 0, 0, 1, 1], dtype=np.uint8)
    events = mask_to_events(mask, fs=1.0)
    kept, dropped = drop_trailing_truncated(events, mask)
    assert dropped == 1
    np.testing.assert_allclose(kept, [[1.0, 3.0]])


def test_drop_trailing_keeps_complete_last_event() -> None:
    mask = np.array([0, 1, 1, 0], dtype=np.uint8)
    events = mask_to_events(mask, fs=1.0)
    kept, dropped = drop_trailing_truncated(events, mask)
    assert dropped == 0
    np.testing.assert_allclose(kept, events)
