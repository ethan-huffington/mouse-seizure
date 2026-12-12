from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest


def _write_mat(
    path: Path,
    ecog: np.ndarray,
    labels: np.ndarray,
    fs: float,
    *,
    column: bool = False,
    mid: float = 1.0,
) -> Path:
    """Write a minimal MATLAB v7.3-style file: one ``rec`` group, as in the dataset."""
    shape = (-1, 1) if column else (1, -1)
    with h5py.File(path, "w") as f:
        rec = f.create_group("rec")
        rec["ecog"] = np.asarray(ecog, dtype=np.float64).reshape(shape)
        rec["SWDlabel"] = np.asarray(labels, dtype=np.uint8).reshape(shape)
        rec["fs"] = np.array([[fs]])
        rec["mID"] = np.array([[mid]])
    return path


@pytest.fixture
def write_mat() -> Callable[..., Path]:
    return _write_mat


def synthetic_recording(
    seconds: float, fs: float, events_s: list[tuple[float, float]], seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Noise with a 6 Hz high-amplitude burst inside each event, and the matching mask."""
    rng = np.random.default_rng(seed)
    n = round(seconds * fs)
    t = np.arange(n) / fs
    x = rng.normal(size=n)
    mask = np.zeros(n, dtype=np.uint8)
    for on, off in events_s:
        sl = slice(round(on * fs), round(off * fs))
        mask[sl] = 1
        x[sl] += 6 * np.sin(2 * np.pi * 6 * t[sl])
    return x, mask


@pytest.fixture
def tmp_dirs(tmp_path, monkeypatch) -> dict[str, Path]:
    """Point every config path at a temporary tree."""
    from mouse_seizure import config

    dirs = {
        "RAW_DIR": tmp_path / "raw",
        "PREPARED_DIR": tmp_path / "prepared",
        "WINDOWS_DIR": tmp_path / "windows",
        "FEATURE_TABLES_DIR": tmp_path / "feature_tables",
        "OPTUNA_DIR": tmp_path / "optuna",
        "MLFLOW_DIR": tmp_path / "mlflow",
    }
    for name, path in dirs.items():
        monkeypatch.setattr(config, name, path)
    dirs["RAW_DIR"].mkdir()
    return dirs
