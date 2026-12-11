"""Read recordings from the Zenodo C3H/HeJ mouse EEG dataset.

Files are MATLAB v7.3 (HDF5), read with ``h5py``. Each holds one struct ``rec`` with fields
``ecog``, ``SWDlabel``, ``fs`` and ``mID``. Array orientation varies between files, so every
array is raveled. The animal comes from the file name, never from ``mID``, which collides.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

TRAIN_RE = re.compile(r"^Day(?P<day>\d+)_M(?P<mouse>\d+)$")
TEST_RE = re.compile(r"^(?P<date>\d{8})_M(?P<mouse>\d+)_MAT$")


@dataclass(frozen=True)
class RawRecording:
    """One file as stored: native rate, raveled signal and mask, and the ``mID`` field."""

    fs: float
    ecog: np.ndarray
    labels: np.ndarray
    mid_field: float


def parse_name(stem: str) -> tuple[str, str]:
    """``(split, animal_id)`` from a file stem; the animal ID carries the split prefix."""
    if m := TRAIN_RE.match(stem):
        return "train", f"train_M{m['mouse']}"
    if m := TEST_RE.match(stem):
        return "test", f"test_M{m['mouse']}"
    raise ValueError(f"unrecognised recording file name: {stem!r}")


def read_mat(path: Path) -> RawRecording:
    """Read one ``.mat`` file. Errors name the file."""
    path = Path(path)
    try:
        with h5py.File(path, "r") as f:
            rec = f["rec"]
            fs = float(np.asarray(rec["fs"]).ravel()[0])
            ecog = np.asarray(rec["ecog"], dtype=np.float64).ravel()
            labels = np.asarray(rec["SWDlabel"]).ravel().astype(np.uint8)
            mid = float(np.asarray(rec["mID"]).ravel()[0])
    except (OSError, KeyError) as exc:
        raise OSError(f"{path.name}: cannot read recording ({exc})") from exc
    if len(ecog) != len(labels):
        raise ValueError(
            f"{path.name}: {len(ecog)} signal samples vs {len(labels)} labels"
        )
    return RawRecording(fs=fs, ecog=ecog, labels=labels, mid_field=mid)
