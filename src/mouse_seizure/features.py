"""Candidate features for the feature model (002 research R1).

29 features in five families, chosen from v1's measured ablations:
- morphology and rhythmicity are expanded, because they were v1's strong groups;
- spectral and wavelet are compact, because v1 found them redundant with each other;
- a small complexity family is added.
Artifact indicators are excluded: v1 measured them as dead weight.

Each feature is computed per 2 s window of the z-scored signal, vectorised over chunks of
a zero-copy ``sliding_window_view``. Every value is finite: undefined cases (flat windows,
zero denominators) take documented fallbacks, so no window is ever lost (Principle VI).
"""

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pywt
from numpy.lib.stride_tricks import sliding_window_view

from mouse_seizure import config
from mouse_seizure.windows import n_windows, window_table

if TYPE_CHECKING:
    from mouse_seizure.prepare import Recording

EPS = 1e-12
CHUNK = 10_000
"""Windows per chunk. Keeps the peak (autocorrelation FFT) near 1 GB."""


@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    definition: str


REGISTRY: tuple[Feature, ...] = (
    # Morphology: v1's strongest group (removing it cost 0.033 event F1).
    Feature("log_var", "morphology", "log of the window variance"),
    Feature(
        "log_line_length", "morphology", "log of the mean absolute first difference"
    ),
    Feature("kurtosis", "morphology", "excess kurtosis; 0 on a flat window"),
    Feature(
        "skewness", "morphology", "skewness (spike-wave asymmetry); 0 on a flat window"
    ),
    Feature(
        "hjorth_mobility",
        "morphology",
        "SD of the first difference over SD of the signal",
    ),
    Feature(
        "hjorth_complexity",
        "morphology",
        "mobility of the first difference over mobility",
    ),
    Feature("log_peak_to_peak", "morphology", "log of max minus min"),
    Feature(
        "log_max_slope", "morphology", "log of the largest absolute slope, per second"
    ),
    Feature("spike_count", "morphology", "upward crossings of |x| above 3 (z units)"),
    Feature(
        "zero_crossing_rate",
        "morphology",
        "sign changes of the centred window per second",
    ),
    # Rhythmicity: v1's second-strongest group (removing it cost 0.018).
    Feature("autocorr_peak", "rhythmicity", "highest autocorrelation at 3-12 Hz lags"),
    Feature(
        "autocorr_freq", "rhythmicity", "frequency of that autocorrelation peak, Hz"
    ),
    Feature("autocorr_second_peak", "rhythmicity", "autocorrelation at twice that lag"),
    Feature(
        "spectral_peak_freq", "rhythmicity", "frequency of maximum power in 1-40 Hz"
    ),
    Feature(
        "log_peak_prominence", "rhythmicity", "log of peak over median power in 1-40 Hz"
    ),
    # Spectral: compact (redundant with wavelet in v1).
    Feature("rel_delta", "spectral", "relative power in 1-4 Hz"),
    Feature(
        "rel_fundamental", "spectral", "relative power in 4-9 Hz (SWD fundamental)"
    ),
    Feature("rel_beta", "spectral", "relative power in 9-14 Hz"),
    Feature("rel_harmonic", "spectral", "relative power in 14-30 Hz (SWD harmonics)"),
    Feature("rel_high", "spectral", "relative power in 30-100 Hz"),
    Feature("harmonic_ratio", "spectral", "rel_harmonic over rel_fundamental"),
    Feature(
        "spectral_entropy", "spectral", "normalised entropy of the 1-100 Hz spectrum"
    ),
    Feature(
        "spectral_edge_95",
        "spectral",
        "frequency below which 95% of 1-100 Hz power lies",
    ),
    # Wavelet: db4, 5 levels; only the levels covering SWD content.
    Feature(
        "wavelet_rel_l3", "wavelet", "relative db4 detail energy at level 3 (25-50 Hz)"
    ),
    Feature(
        "wavelet_rel_l4",
        "wavelet",
        "relative db4 detail energy at level 4 (12.5-25 Hz)",
    ),
    Feature(
        "wavelet_rel_l5", "wavelet", "relative db4 detail energy at level 5 (6-12.5 Hz)"
    ),
    Feature(
        "wavelet_entropy", "wavelet", "normalised entropy across the 5 detail levels"
    ),
    # Complexity: new in v2.
    Feature(
        "permutation_entropy",
        "complexity",
        "normalised permutation entropy, order 3, delay 2",
    ),
    Feature("log_teager_energy", "complexity", "log of the mean Teager-Kaiser energy"),
)
FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in REGISTRY)

BANDS = {
    "rel_delta": (1.0, 4.0),
    "rel_fundamental": (4.0, 9.0),
    "rel_beta": (9.0, 14.0),
    "rel_harmonic": (14.0, 30.0),
    "rel_high": (30.0, 100.0),
}
"""v1's bands, Hz."""
SPIKE_Z = 3.0
AUTOCORR_HZ = (3.0, 12.0)
PEAK_BAND = (1.0, 40.0)
SPECTRUM_BAND = (1.0, 100.0)
WAVELET, WAVELET_LEVEL = "db4", 5
PE_ORDER, PE_DELAY = 3, 2


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0)


def _entropy(p: np.ndarray) -> np.ndarray:
    """Normalised Shannon entropy along axis 1; rows of p sum to 1 or are all 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
    return h / np.log(p.shape[1])


def _morphology(w: np.ndarray, c: np.ndarray, out: dict) -> None:
    fs = config.TARGET_FS
    m2 = (c**2).mean(axis=1)
    d = np.diff(w, axis=1)
    dd = np.diff(d, axis=1)
    var_d, var_dd = d.var(axis=1), dd.var(axis=1)
    mobility = np.sqrt(_safe_div(var_d, m2))
    mobility_d = np.sqrt(_safe_div(var_dd, var_d))

    out["log_var"] = np.log(m2 + EPS)
    out["log_line_length"] = np.log(np.abs(d).mean(axis=1) + EPS)
    out["kurtosis"] = np.where(m2 > 0, _safe_div((c**4).mean(axis=1), m2**2) - 3.0, 0.0)
    out["skewness"] = _safe_div((c**3).mean(axis=1), m2**1.5)
    out["hjorth_mobility"] = mobility
    out["hjorth_complexity"] = _safe_div(mobility_d, mobility)
    out["log_peak_to_peak"] = np.log(w.max(axis=1) - w.min(axis=1) + EPS)
    out["log_max_slope"] = np.log(np.abs(d).max(axis=1) * fs + EPS)
    above = np.abs(w) > SPIKE_Z
    out["spike_count"] = above[:, 0] + (above[:, 1:] & ~above[:, :-1]).sum(axis=1)
    sign = np.signbit(c)
    out["zero_crossing_rate"] = (sign[:, 1:] != sign[:, :-1]).sum(
        axis=1
    ) / config.WINDOW_S


def _autocorrelation(c: np.ndarray, out: dict) -> None:
    fs, n = config.TARGET_FS, c.shape[1]
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    spec = np.fft.rfft(c, size, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), size, axis=1)[:, :n]
    ac = _safe_div(ac, np.broadcast_to(ac[:, :1], ac.shape))
    lo, hi = int(fs / AUTOCORR_HZ[1]), int(fs / AUTOCORR_HZ[0])
    idx = np.argmax(ac[:, lo:hi], axis=1)
    rows = np.arange(len(c))
    lag = idx + lo
    out["autocorr_peak"] = ac[rows, lag]
    out["autocorr_freq"] = fs / lag
    out["autocorr_second_peak"] = ac[rows, np.minimum(2 * lag, n - 1)]


def _band(freqs: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    return (freqs >= band[0]) & (freqs < band[1])


def _spectral(c: np.ndarray, out: dict) -> None:
    n = c.shape[1]
    freqs = np.fft.rfftfreq(n, d=1 / config.TARGET_FS)
    power = np.abs(np.fft.rfft(c * np.hanning(n), axis=1)) ** 2

    bands = {k: power[:, _band(freqs, b)].sum(axis=1) for k, b in BANDS.items()}
    total = sum(bands.values())
    for k, v in bands.items():
        out[k] = _safe_div(v, total)
    out["harmonic_ratio"] = out["rel_harmonic"] / (out["rel_fundamental"] + EPS)

    pk = _band(freqs, PEAK_BAND)
    p_pk = power[:, pk]
    out["spectral_peak_freq"] = freqs[pk][np.argmax(p_pk, axis=1)]
    out["log_peak_prominence"] = np.log(
        p_pk.max(axis=1) / (np.median(p_pk, axis=1) + EPS) + EPS
    )

    sp = _band(freqs, SPECTRUM_BAND)
    p_sp = power[:, sp]
    p_norm = _safe_div(
        p_sp, np.broadcast_to(p_sp.sum(axis=1, keepdims=True), p_sp.shape)
    )
    out["spectral_entropy"] = _entropy(p_norm)
    cum = np.cumsum(p_norm, axis=1)
    edge = np.argmax(cum >= 0.95, axis=1)
    out["spectral_edge_95"] = np.where(p_sp.sum(axis=1) > 0, freqs[sp][edge], 0.0)


def _wavelet(c: np.ndarray, out: dict) -> None:
    coeffs = pywt.wavedec(c, WAVELET, level=WAVELET_LEVEL, axis=1)
    # coeffs = [A5, D5, D4, D3, D2, D1]
    energy = {
        lvl: (coeffs[WAVELET_LEVEL + 1 - lvl] ** 2).sum(axis=1) for lvl in range(1, 6)
    }
    total = sum(energy.values())
    rel = {lvl: _safe_div(e, total) for lvl, e in energy.items()}
    out["wavelet_rel_l3"], out["wavelet_rel_l4"], out["wavelet_rel_l5"] = (
        rel[3],
        rel[4],
        rel[5],
    )
    out["wavelet_entropy"] = _entropy(
        np.column_stack([rel[lvl] for lvl in range(1, 6)])
    )


def _complexity(c: np.ndarray, out: dict) -> None:
    span = (PE_ORDER - 1) * PE_DELAY
    a, b, z = c[:, :-span], c[:, PE_DELAY:-PE_DELAY], c[:, span:]
    code = (a < b).astype(np.int8) + 2 * (b < z) + 4 * (a < z)
    counts = np.stack([(code == k).sum(axis=1) for k in range(8)], axis=1)
    out["permutation_entropy"] = (
        _entropy(counts / code.shape[1]) * np.log(8) / np.log(6)
    )
    teager = (c[:, 1:-1] ** 2 - c[:, :-2] * c[:, 2:]).mean(axis=1)
    out["log_teager_energy"] = np.log(np.maximum(teager, 0.0) + EPS)


def compute(signal: np.ndarray) -> dict[str, np.ndarray]:
    """Every candidate feature for every window: float32, finite, in registry order."""
    nw = n_windows(len(signal))
    result = {name: np.empty(nw, dtype=np.float32) for name in FEATURE_NAMES}
    if nw == 0:
        return result
    view = sliding_window_view(signal, config.WINDOW_N)[:: config.STEP_N]
    for lo in range(0, nw, CHUNK):
        hi = min(lo + CHUNK, nw)
        w = np.asarray(view[lo:hi], dtype=np.float64)
        c = w - w.mean(axis=1, keepdims=True)
        out: dict[str, np.ndarray] = {}
        _morphology(w, c, out)
        _autocorrelation(c, out)
        _spectral(c, out)
        _wavelet(c, out)
        _complexity(c, out)
        for name in FEATURE_NAMES:
            result[name][lo:hi] = out[name]
    return result


def build_feature_table(window_table: pl.DataFrame, signal: np.ndarray) -> pl.DataFrame:
    """The window table's base columns followed by every candidate feature."""
    values = compute(signal)
    if window_table.height != len(values[FEATURE_NAMES[0]]):
        raise ValueError("feature rows do not match the window table")
    base = window_table.select("recording_id", "animal_id", "start_s", "label")
    return base.with_columns(
        pl.Series(name, values[name], dtype=pl.Float32) for name in FEATURE_NAMES
    )


def _table_key(recording_key: str) -> str:
    payload = {
        "format_version": config.CACHE_FORMAT_VERSION,
        "recording_key": recording_key,
        "settings": config.features_settings(),
        "names": list(FEATURE_NAMES),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def feature_table(rec: "Recording") -> tuple[pl.DataFrame, str]:
    """The cached feature table for a training recording; ``"built"`` or ``"cached"``."""
    if rec.split != "train":
        raise ValueError(f"{rec.recording_id}: feature tables are training-split only")
    config.FEATURE_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FEATURE_TABLES_DIR / f"{rec.recording_id}.parquet"
    key_path = path.with_suffix(".key")
    key = _table_key(rec.key)
    if path.is_file() and key_path.is_file() and key_path.read_text() == key:
        return pl.read_parquet(path), "cached"
    table = build_feature_table(window_table(rec)[0], np.asarray(rec.signal))
    table.write_parquet(path)
    key_path.write_text(key)
    return table, "built"
