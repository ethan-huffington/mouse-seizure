"""Prepare every recording once and cache it (spec US1; research R7).

Each recording is read, put through the fixed signal chain and saved as float32 signal and
uint8 mask ``.npy`` files beside one ``manifest.json``. A recording is rebuilt only when
its cache key changes. The key covers the format version, the signal settings and the
source file's name, size and mtime.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mouse_seizure import config
from mouse_seizure.io import parse_name, read_mat
from mouse_seizure.preprocess import (
    bandpass,
    drop_trailing_truncated,
    mask_to_events,
    resample_mask,
    resample_signal,
    zscore,
)

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class Recording:
    """One prepared recording. ``signal`` and ``mask`` are memory-mapped from the cache."""

    recording_id: str
    split: str
    animal_id: str
    n_samples: int
    duration_s: float
    signal: np.ndarray
    mask: np.ndarray
    events: np.ndarray
    n_truncated_dropped: int
    excluded: bool
    key: str


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _paths(recording_id: str) -> tuple[Path, Path]:
    d = config.PREPARED_DIR
    return d / f"{recording_id}.signal.npy", d / f"{recording_id}.mask.npy"


def _recording_key(path: Path) -> str:
    st = path.stat()
    return _sha(
        {
            "format_version": config.CACHE_FORMAT_VERSION,
            "settings": config.signal_settings(),
            "source_file": path.name,
            "source_size": st.st_size,
            "source_mtime_ns": st.st_mtime_ns,
        }
    )


def _annotated_events(mask: np.ndarray, split: str) -> tuple[np.ndarray, int]:
    events = mask_to_events(mask, config.TARGET_FS)
    if split == "test":
        return drop_trailing_truncated(events, mask)
    return events, 0


def _build(path: Path, split: str, animal_id: str, key: str) -> dict:
    raw = read_mat(path)
    signal = zscore(bandpass(resample_signal(raw.ecog, raw.fs))).astype(np.float32)
    mask = resample_mask(raw.labels, raw.fs).astype(np.uint8)
    if len(signal) != len(mask):
        raise ValueError(f"{path.name}: resampled lengths differ")
    events, dropped = _annotated_events(mask, split)

    sig_path, mask_path = _paths(path.stem)
    np.save(sig_path, signal)
    np.save(mask_path, mask)
    st = path.stat()
    return {
        "recording_id": path.stem,
        "split": split,
        "animal_id": animal_id,
        "source_file": path.name,
        "source_size": st.st_size,
        "source_mtime": st.st_mtime_ns,
        "fs_native": raw.fs,
        "mid_field": raw.mid_field,
        "n_samples": len(signal),
        "duration_s": len(signal) / config.TARGET_FS,
        "n_events": len(events),
        "n_truncated_dropped": dropped,
        "excluded": len(signal) < config.WINDOW_N,
        "key": key,
    }


def read_manifest() -> dict | None:
    path = config.PREPARED_DIR / MANIFEST_NAME
    return json.loads(path.read_text()) if path.is_file() else None


def prepare_all(
    *, report: bool = False, log: Callable[[str], None] | None = None
) -> dict:
    """Build or reuse the cache for every ``.mat`` file in ``RAW_DIR``; return the manifest.

    With ``report=True`` the returned dict also carries ``_status``
    (recording ID -> ``built`` or ``cached``). That entry is never written to disk.
    """
    files = sorted(config.RAW_DIR.glob("*.mat"))
    if not files:
        raise FileNotFoundError(f"no .mat files in {config.RAW_DIR}")
    names = {p: parse_name(p.stem) for p in files}  # fail early on a bad name

    config.PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    previous = {
        r["recording_id"]: r for r in (read_manifest() or {}).get("recordings", [])
    }

    entries, status = [], {}
    for path in files:
        split, animal_id = names[path]
        key = _recording_key(path)
        old = previous.get(path.stem)
        if old and old["key"] == key and all(p.is_file() for p in _paths(path.stem)):
            entries.append(old)
            status[path.stem] = "cached"
        else:
            entries.append(_build(path, split, animal_id, key))
            status[path.stem] = "built"
        if log:
            log(f"{status[path.stem]:>6}  {path.stem}")

    entries.sort(key=lambda r: r["recording_id"])
    manifest = {
        "format_version": config.CACHE_FORMAT_VERSION,
        "cache_key": _sha([r["key"] for r in entries]),
        "settings": config.signal_settings(),
        "recordings": entries,
    }
    (config.PREPARED_DIR / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    )
    return {**manifest, "_status": status} if report else manifest


def load_recordings(split: str, manifest: dict | None = None) -> list[Recording]:
    """Prepared recordings of one split, in recording-ID order."""
    manifest = manifest or read_manifest()
    if manifest is None:
        raise FileNotFoundError("no prepared cache: run experiments/prepare_data.py")
    out = []
    for r in manifest["recordings"]:
        if r["split"] != split:
            continue
        sig_path, mask_path = _paths(r["recording_id"])
        signal = np.load(sig_path, mmap_mode="r")
        mask = np.load(mask_path, mmap_mode="r")
        events, dropped = _annotated_events(np.asarray(mask), split)
        out.append(
            Recording(
                recording_id=r["recording_id"],
                split=r["split"],
                animal_id=r["animal_id"],
                n_samples=r["n_samples"],
                duration_s=r["duration_s"],
                signal=signal,
                mask=mask,
                events=events,
                n_truncated_dropped=dropped,
                excluded=r["excluded"],
                key=r["key"],
            )
        )
    return out


def dataset_totals(manifest: dict, split: str) -> dict:
    """Counts for one split, from the manifest alone (no signals loaded)."""
    recs = [r for r in manifest["recordings"] if r["split"] == split]
    return {
        "recordings": len(recs),
        "animals": len({r["animal_id"] for r in recs}),
        "hours": sum(r["duration_s"] for r in recs) / 3600,
        "events": sum(r["n_events"] for r in recs),
        "truncated_dropped": sum(r["n_truncated_dropped"] for r in recs),
        "excluded": sum(bool(r["excluded"]) for r in recs),
    }
