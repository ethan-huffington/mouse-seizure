"""The fixed signal chain (constitution, Principle VI) and mask-to-event conversion."""

from fractions import Fraction

import numpy as np
from scipy import signal as sps

from mouse_seizure import config


def _ratio(fs_in: float) -> Fraction:
    return Fraction(config.TARGET_FS / fs_in).limit_denominator(1000)


def resampled_length(n: int, fs_in: float) -> int:
    """Output length of ``resample_signal``: ``ceil(n * up / down)``, as resample_poly."""
    r = _ratio(fs_in)
    return -(-n * r.numerator // r.denominator)


def resample_signal(x: np.ndarray, fs_in: float) -> np.ndarray:
    """Polyphase resample to ``TARGET_FS``; identity when already there."""
    if fs_in == config.TARGET_FS:
        return x
    r = _ratio(fs_in)
    return sps.resample_poly(x, r.numerator, r.denominator)


def resample_mask(mask: np.ndarray, fs_in: float) -> np.ndarray:
    """Map a 0/1 mask to ``TARGET_FS`` by nearest index. Never filtered, so stays binary."""
    if fs_in == config.TARGET_FS:
        return mask
    n_out = resampled_length(len(mask), fs_in)
    idx = np.round(np.arange(n_out) * (fs_in / config.TARGET_FS)).astype(np.int64)
    return mask[np.clip(idx, 0, len(mask) - 1)]


def bandpass(x: np.ndarray) -> np.ndarray:
    """Zero-phase Butterworth band-pass at ``BANDPASS``. No notch filter."""
    sos = sps.butter(
        config.FILTER_ORDER,
        config.BANDPASS,
        btype="bandpass",
        fs=config.TARGET_FS,
        output="sos",
    )
    return sps.sosfiltfilt(sos, x)


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardise one recording to zero mean, unit variance."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x - x.mean()


def mask_to_events(mask: np.ndarray, fs: float) -> np.ndarray:
    """``(k, 2)`` onsets and offsets in seconds. Zero-padded, so edge events are kept."""
    padded = np.concatenate(([0], np.asarray(mask, dtype=np.int8), [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return np.column_stack([starts, ends]).astype(np.float64) / fs


def drop_trailing_truncated(
    events: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, int]:
    """Drop the last event if the recording ends inside it (test split only)."""
    if len(events) and mask[-1]:
        return events[:-1], 1
    return events, 0
