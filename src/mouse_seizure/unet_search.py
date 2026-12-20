"""The U-Net's stage-1 search: its definition and evaluation (feature 006).

The generic machinery is ``search``'s (006 research R1). This module supplies what is
U-Net-specific: the budget and space from ``config``, how a configuration's settings
become ``UNetParams``, and how one configuration is scored over feature 003's 4 fixed pairs
of held-out animals: mean per-animal AUPRC on 0.1 s bins (research R2).
"""

import dataclasses
import math
import time
from collections.abc import Callable

import numpy as np
import optuna
import torch
from optuna.trial import FrozenTrial
from sklearn.metrics import average_precision_score

from mouse_seizure import config, unet
from mouse_seizure.config import UNetParams
from mouse_seizure.loao import GroupFold
from mouse_seizure.search import SearchDefinition

FEATURE = "006-unet-stage1-search"
SCRIPT = "experiments/unet_search.py"
SEED = 0
"""Run seed for every configuration's training (fold seeds follow ``unet.fold_seed``)."""


def batch_size(segment_s: float) -> int:
    """Segments per batch so each batch holds ``BATCH_SIGNAL_S`` of signal (research R3)."""
    return round(config.BATCH_SIGNAL_S / segment_s)


def to_params(settings: dict | None) -> UNetParams:
    """A configuration's ``UNetParams``: ``None`` is the untuned recipe (FR-006)."""
    base = config.UNET_SEARCH_BASE
    if settings is None:
        return base
    s = dict(settings)
    segment_s = float(s.pop("segment_s"))
    return dataclasses.replace(
        base,
        widths=tuple(int(w) for w in str(s.pop("widths")).split(",")),
        kernel=int(s.pop("kernel")),
        segment_s=segment_s,
        batch_size=batch_size(segment_s),
        **s,
    )


def _defaults_used(_trial: FrozenTrial) -> dict:
    base = config.UNET_SEARCH_BASE
    return {
        "widths": ",".join(map(str, base.widths)),
        "kernel": base.kernel,
        "steps": base.steps,
        "max_lr": base.max_lr,
        "bce_weight": base.bce_weight,
        "positive_fraction": base.positive_fraction,
        "segment_s": base.segment_s,
    }


def settings() -> dict:
    """Fingerprint items besides code and data."""
    return {
        "stage1": config.UNET_STAGE1.as_dict(),
        "space": [d.as_dict() for d in config.UNET_SPACE],
        "base": config.UNET_SEARCH_BASE.as_dict(),
        "batch_signal_s": config.BATCH_SIGNAL_S,
        "seed": SEED,
        "trace_bin_s": config.TRACE_BIN_S,
    }


def definition() -> SearchDefinition:
    return SearchDefinition(
        budget=config.UNET_STAGE1,
        space=config.UNET_SPACE,
        script=SCRIPT,
        settings=settings,
        to_model=to_params,
        defaults_used=_defaults_used,
        feature=FEATURE,
        extra_columns={"batch_size": lambda used: batch_size(used["segment_s"])},
    )


def _labels(rec) -> np.ndarray:
    return (unet.bin_mean(np.asarray(rec.mask), config.TRACE_BIN_N) > 0.5).astype(
        np.int8
    )


def evaluate(
    params: UNetParams,
    folds: list[GroupFold],
    recordings_by_animal: dict[str, list],
    report: Callable[..., bool],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Per-animal out-of-fold AUPRC on 0.1 s bins over the grouped folds.

    Each fold trains one U-Net on its training animals' recordings only and scores each
    held-out animal on its concatenated bins. After each fold ``report`` receives the
    scores so far, the fold's training recordings (``training_recordings_<i>``, the
    record the leakage check reads) and its training time (``train_seconds_<i>``, for the
    finals' cost estimate); if it returns true the configuration is pruned.
    """
    auprc: dict[str, float] = {}
    for i, fold in enumerate(folds):
        t0 = time.monotonic()
        training = sorted(
            (r for a in fold.training_animals for r in recordings_by_animal[a]),
            key=lambda r: r.recording_id,
        )
        s = unet.fold_seed(SEED, fold)
        torch.manual_seed(s)
        model = unet.UNet1D(params.widths, params.kernel).to(device)
        sampler = unet.SegmentSampler(
            training,
            params.segment_n,
            params.positive_fraction,
            np.random.default_rng(s),
        )
        unet.train(model, sampler, params, device)
        train_seconds = time.monotonic() - t0
        for animal in fold.held_out:
            recs = sorted(recordings_by_animal[animal], key=lambda r: r.recording_id)
            y = np.concatenate([_labels(r) for r in recs])
            p = np.concatenate(
                [
                    unet.bin_mean(
                        unet.predict_samples(
                            model, np.asarray(r.signal), params, device
                        ),
                        config.TRACE_BIN_N,
                    )
                    for r in recs
                ]
            )
            value = float(average_precision_score(y, p)) if y.any() else math.nan
            if not math.isfinite(value):
                raise ValueError(f"{animal}: AUPRC undefined (no seizure bins)")
            auprc[animal] = value
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        extra = {
            f"training_recordings_{i}": ",".join(sampler.recording_ids),
            f"train_seconds_{i}": train_seconds,
        }
        if report(i, dict(auprc), time.monotonic() - t0, None, extra):
            raise optuna.TrialPruned()
    return auprc
