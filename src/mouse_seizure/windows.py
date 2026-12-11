"""Cut a prepared recording into windows and compute the baseline descriptors.

Windows are 2 s long and start every 0.5 s. They come from numpy's ``sliding_window_view``
(constitution 1.0.1, Principle VII), which is a zero-copy view processed in chunks. A
window's label is 1 when more than half its samples are seizure. The four descriptors are
scaffolding for the baseline only (research R4).
"""

import hashlib
import json
import warnings
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from mouse_seizure import config

if TYPE_CHECKING:
    from mouse_seizure.prepare import Recording

CHUNK = 20_000
"""Windows per chunk: about 128 MB of float64 at 800 samples."""
EPS = 1e-12


def n_windows(n_samples: int) -> int:
    if n_samples < config.WINDOW_N:
        return 0
    return (n_samples - config.WINDOW_N) // config.STEP_N + 1


def window_labels(mask: np.ndarray) -> np.ndarray:
    """1 where more than half a window's samples are seizure (strict majority)."""
    nw = n_windows(len(mask))
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    starts = np.arange(nw) * config.STEP_N
    counts = cs[starts + config.WINDOW_N] - cs[starts]
    return (2 * counts > config.WINDOW_N).astype(np.int8)


def _band(freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    return (freqs >= band[0]) & (freqs < band[1])


def descriptors(signal: np.ndarray) -> dict[str, np.ndarray]:
    """The ``DESCRIPTORS`` for every window, float32 and finite."""
    nw = n_windows(len(signal))
    out = {name: np.empty(nw, dtype=np.float32) for name in config.DESCRIPTORS}
    if nw == 0:
        return out
    view = sliding_window_view(signal, config.WINDOW_N)[:: config.STEP_N]
    freqs = np.fft.rfftfreq(config.WINDOW_N, d=1 / config.TARGET_FS)
    num, den = _band(freqs, config.REL_POWER_BAND), _band(freqs, config.REL_POWER_TOTAL)
    taper = np.hanning(config.WINDOW_N)

    for lo in range(0, nw, CHUNK):
        hi = min(lo + CHUNK, nw)
        w = np.asarray(view[lo:hi], dtype=np.float64)
        out["log_var"][lo:hi] = np.log(w.var(axis=1) + EPS)
        out["log_line_length"][lo:hi] = np.log(
            np.abs(np.diff(w, axis=1)).mean(axis=1) + EPS
        )
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            kurt = stats.kurtosis(w, axis=1)
        out["kurtosis"][lo:hi] = np.nan_to_num(kurt, nan=0.0)
        power = np.abs(np.fft.rfft(w * taper, axis=1)) ** 2
        out["rel_power_4_10"][lo:hi] = power[:, num].sum(axis=1) / (
            power[:, den].sum(axis=1) + EPS
        )
    return out


def build_window_table(
    signal: np.ndarray, mask: np.ndarray, recording_id: str, animal_id: str
) -> pl.DataFrame:
    """One row per window, in time order (data-model.md, Window table)."""
    nw = n_windows(len(signal))
    return pl.DataFrame(
        {
            "recording_id": pl.Series([recording_id] * nw, dtype=pl.String),
            "animal_id": pl.Series([animal_id] * nw, dtype=pl.String),
            "start_s": pl.Series(np.arange(nw) * config.STEP_S, dtype=pl.Float64),
            "label": pl.Series(window_labels(mask), dtype=pl.Int8),
            **{
                k: pl.Series(v, dtype=pl.Float32)
                for k, v in descriptors(signal).items()
            },
        }
    )


def _table_key(recording_key: str) -> str:
    payload = {
        "format_version": config.CACHE_FORMAT_VERSION,
        "recording_key": recording_key,
        "settings": config.window_settings(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def window_table(rec: "Recording") -> tuple[pl.DataFrame, str]:
    """The cached window table for a recording, building it if missing or stale.

    Returns the table and ``"built"`` or ``"cached"``.
    """
    config.WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.WINDOWS_DIR / f"{rec.recording_id}.parquet"
    key_path = path.with_suffix(".key")
    key = _table_key(rec.key)
    if path.is_file() and key_path.is_file() and key_path.read_text() == key:
        return pl.read_parquet(path), "cached"
    table = build_window_table(
        np.asarray(rec.signal), np.asarray(rec.mask), rec.recording_id, rec.animal_id
    )
    table.write_parquet(path)
    key_path.write_text(key)
    return table, "built"
