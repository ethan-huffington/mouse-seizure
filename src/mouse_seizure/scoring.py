"""Scoring with ``timescoring`` at rodent scale, pooled per animal (research R6).

Scoring parameters come only from ``config.SCORING``. No function here accepts them, so
the human-scale defaults cannot be reached by accident (Principle IV).

Event-level counts are summed across an animal's recordings, not concatenated, because
concatenation could merge events across a recording boundary. Sample-level metrics are
additive, so the animal's 10 Hz masks are concatenated.
"""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, cohen_kappa_score
from timescoring import scoring as ts
from timescoring.annotations import Annotation

from mouse_seizure import config

METRIC_JOBS = {
    "event_sensitivity": "headline: did it find the seizures",
    "false_alarms_per_hour": "headline: what does that cost",
    "event_f1": "stage-2 search objective (ranking only)",
    "sample_f1": "comparison with the published benchmark",
    "sample_precision": "comparison with the published benchmark",
    "sample_recall": "comparison with the published benchmark",
    "burden_error_eph": "lab deliverable: seizure-burden error (events/hour)",
    "abs_burden_error_eph": "lab deliverable: seizure-burden error (events/hour)",
    "cohen_kappa": "agreement with the single annotator (no human-human ceiling)",
    "auprc": "diagnostic only",
    "event_precision": "diagnostic only",
}
"""Each metric's one job (constitution, Principle V)."""


@dataclass(frozen=True)
class RecordingCounts:
    """Scoring outcome for one recording."""

    tp: int
    fp: int
    ref_true: int
    n_ref_annotated: int
    n_pred: int
    hours: float
    ref_mask: np.ndarray
    hyp_mask: np.ndarray


def active_parameters() -> dict[str, float]:
    """The parameters every score uses."""
    return config.SCORING.as_dict()


def _parameters() -> ts.EventScoring.Parameters:
    return ts.EventScoring.Parameters(**config.SCORING.as_dict())


def _annotation(events: np.ndarray, n: int) -> Annotation:
    pairs = [(float(a), float(b)) for a, b in np.asarray(events).reshape(-1, 2)]
    return Annotation(pairs, config.TRACE_FS, n)


def score_recording(
    ref_events: np.ndarray, pred_events: np.ndarray, duration_s: float
) -> RecordingCounts:
    """Event-level counts and 10 Hz masks for one recording."""
    n = round(duration_s * config.TRACE_FS)
    ref, hyp = _annotation(ref_events, n), _annotation(pred_events, n)
    ev = ts.EventScoring(ref, hyp, _parameters())
    return RecordingCounts(
        tp=int(ev.tp),
        fp=int(ev.fp),
        ref_true=int(ev.refTrue),
        n_ref_annotated=len(ref.events),
        n_pred=len(hyp.events),
        hours=duration_s / 3600,
        ref_mask=ref.mask,
        hyp_mask=hyp.mask,
    )


def false_alarm_events(
    ref_events: np.ndarray, pred_events: np.ndarray, duration_s: float
) -> np.ndarray:
    """``(k, 2)`` predicted events that timescoring counts as false alarms (009 R4).

    They are the scorer's own post-processed predicted events whose span holds no
    true-positive mask, so ``len`` of the result equals ``score_recording(...).fp``.
    """
    n = round(duration_s * config.TRACE_FS)
    ev = ts.EventScoring(
        _annotation(ref_events, n), _annotation(pred_events, n), _parameters()
    )
    fs = ev.fs
    out = [
        (float(a), float(b))
        for a, b in ev.hyp.events
        if np.all(~ev.tpMask[round(a * fs) : round(b * fs)])
    ]
    return np.array(out, dtype=float).reshape(-1, 2)


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else math.nan


def animal_metrics(
    counts: list[RecordingCounts], labels: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    """Every per-animal metric (data-model.md). Undefined values are NaN, never 0."""
    tp = sum(c.tp for c in counts)
    fp = sum(c.fp for c in counts)
    ref = sum(c.ref_true for c in counts)
    hours = sum(c.hours for c in counts)
    n_ref = sum(c.n_ref_annotated for c in counts)
    n_pred = sum(c.n_pred for c in counts)

    ref_mask = np.concatenate([c.ref_mask for c in counts])
    hyp_mask = np.concatenate([c.hyp_mask for c in counts])
    sample = ts.SampleScoring(
        Annotation(ref_mask, config.TRACE_FS),
        Annotation(hyp_mask, config.TRACE_FS),
        config.TRACE_FS,
    )
    if ref_mask.any() or hyp_mask.any():
        kappa = float(cohen_kappa_score(ref_mask, hyp_mask))
    else:
        kappa = math.nan

    labels = np.asarray(labels)
    prevalence = float(labels.mean()) if len(labels) else math.nan
    auprc = (
        float(average_precision_score(labels, probabilities))
        if labels.any()
        else math.nan
    )
    burden_error = _ratio(n_pred, hours) - _ratio(n_ref, hours)

    return {
        "event_sensitivity": _ratio(tp, ref),
        "false_alarms_per_hour": _ratio(fp, hours),
        "event_f1": _ratio(2 * tp, 2 * tp + fp + (ref - tp)),
        "sample_f1": float(sample.f1),
        "sample_precision": float(sample.precision),
        "sample_recall": float(sample.sensitivity),
        "burden_error_eph": burden_error,
        "abs_burden_error_eph": abs(burden_error),
        "cohen_kappa": kappa,
        "auprc": auprc,
        "event_precision": _ratio(tp, tp + fp),
        "prevalence": prevalence,
        "auprc_beats_prevalence": bool(auprc > prevalence),
        "n_ref_events_annotated": n_ref,
        "n_ref_events_scored": ref,
        "n_pred_events": n_pred,
        "hours": hours,
        "n_recordings": len(counts),
    }


def summarise(per_animal: pl.DataFrame) -> pl.DataFrame:
    """Mean, sample SD (ddof = 1) and n (animals with a defined value) per metric."""
    rows = []
    for name, dtype in per_animal.schema.items():
        if not dtype.is_numeric() and dtype != pl.Boolean:
            continue
        values = per_animal[name].cast(pl.Float64).to_numpy()
        defined = values[~np.isnan(values)]
        rows.append(
            {
                "metric": name,
                "mean": float(defined.mean()) if len(defined) else math.nan,
                "sd": float(defined.std(ddof=1)) if len(defined) > 1 else math.nan,
                "n": len(defined),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "metric": pl.String,
            "mean": pl.Float64,
            "sd": pl.Float64,
            "n": pl.Int64,
        },
    )
