"""Leave-one-animal-out cross-validation over the training animals.

The loop is model-agnostic (002 research R6). Each fold, ``fit_fold`` receives only the
training animals' per-window tables and returns a ``FoldFit``. Every model therefore goes
through the same event formation and scoring.

``run`` refuses any recording outside the training split before doing any work. It does
not touch MLflow; ``tracking.log_cv`` records the result.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from mouse_seizure import config
from mouse_seizure.events import form_events
from mouse_seizure.scoring import animal_metrics, score_recording, summarise


@dataclass(frozen=True)
class Fold:
    evaluation_animal: str
    training_animals: tuple[str, ...]

    @property
    def held_out(self) -> tuple[str, ...]:
        return (self.evaluation_animal,)

    @property
    def name(self) -> str:
        return self.evaluation_animal


@dataclass(frozen=True)
class GroupFold:
    """A fold holding out several animals together (003: search folds of 2 animals)."""

    held_out: tuple[str, ...]
    training_animals: tuple[str, ...]

    @property
    def name(self) -> str:
        return "+".join(self.held_out)


@dataclass(frozen=True)
class FoldFit:
    """A model trained for one fold."""

    predict: Callable[[pl.DataFrame], np.ndarray]
    """Seizure probability per window of a table."""
    artifacts: dict[str, pl.DataFrame] = field(default_factory=dict)
    """Per-fold tables, logged to the child run as ``<name>.parquet``."""
    params: dict[str, str] = field(default_factory=dict)
    """Per-fold params, logged to the child run."""
    metrics: dict[str, float] = field(default_factory=dict)
    """Per-fold metrics from fitting (not scoring), logged to the child run."""
    model: object = None
    """The fitted model, so a refit can be saved (008 FR-021); not logged by LOAO."""


FitFold = Callable[[Fold, dict[str, list[pl.DataFrame]]], FoldFit]


@dataclass(frozen=True)
class CVResult:
    per_animal: pl.DataFrame
    summary: pl.DataFrame
    traces: dict[str, pl.DataFrame]
    events: dict[str, pl.DataFrame]
    folds: list[Fold]
    recordings_used: list[str]
    excluded: list[str]
    fold_artifacts: dict[str, dict[str, pl.DataFrame]] = field(default_factory=dict)
    fold_params: dict[str, dict[str, str]] = field(default_factory=dict)
    fold_metrics: dict[str, dict[str, float]] = field(default_factory=dict)


def training_frame(training_tables: dict[str, list[pl.DataFrame]]) -> pl.DataFrame:
    """All training tables in one frame, in recording-ID order.

    A canonical row order keeps model fits bit-identical regardless of how the tables
    were grouped.
    """
    tables = [t for group in training_tables.values() for t in group if t.height]
    tables.sort(key=lambda t: t["recording_id"][0])
    return pl.concat(tables)


def folds(animal_ids: list[str]) -> list[Fold]:
    """One fold per animal, in sorted order. Training-split animals only."""
    bad = [a for a in animal_ids if not a.startswith("train_")]
    if bad:
        raise ValueError(f"LOAO accepts training animals only, got: {', '.join(bad)}")
    animals = sorted(set(animal_ids))
    return [Fold(a, tuple(b for b in animals if b != a)) for a in animals]


def grouped_folds(animal_ids: list[str], size: int) -> list[GroupFold]:
    """Sorted animals cut into consecutive groups of ``size``; one fold per group."""
    bad = [a for a in animal_ids if not a.startswith("train_")]
    if bad:
        raise ValueError(
            f"grouped folds accept training animals only, got: {', '.join(bad)}"
        )
    animals = sorted(set(animal_ids))
    if len(animals) % size:
        raise ValueError(
            f"{len(animals)} animals are not divisible into groups of {size}"
        )
    groups = [tuple(animals[i : i + size]) for i in range(0, len(animals), size)]
    return [GroupFold(g, tuple(a for a in animals if a not in g)) for g in groups]


def _check_training_only(recordings: list) -> None:
    bad = [r.recording_id for r in recordings if r.split != "train"]
    if bad:
        raise ValueError(f"test-split recordings must not enter LOAO: {', '.join(bad)}")


def _trace(table: pl.DataFrame, p: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "recording_id": table["recording_id"],
            "animal_id": table["animal_id"],
            "start_s": table["start_s"],
            "probability": pl.Series(p, dtype=pl.Float32),
            "label": table["label"],
        }
    )


def _events(recording_id: str, pred: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "recording_id": [recording_id] * len(pred),
            "onset_s": pred[:, 0],
            "offset_s": pred[:, 1],
        },
        schema={
            "recording_id": pl.String,
            "onset_s": pl.Float64,
            "offset_s": pl.Float64,
        },
    )


def run(
    recordings: list,
    tables: dict[str, pl.DataFrame],
    fit_fold: FitFold,
    window_s: float = config.WINDOW_S,
) -> CVResult:
    """Fit on 7 animals, predict the 8th, form events, score; once per animal.

    ``tables`` maps recording ID to its per-row table, in row order. It holds the window
    table for the baseline, the feature table for the feature model and the 0.1 s bin
    table for the U-Net. ``window_s`` is the width of one row (005 research R1).
    """
    _check_training_only(recordings)
    fold_list = folds([r.animal_id for r in recordings])

    excluded = [r.recording_id for r in recordings if r.excluded]
    usable = [r for r in recordings if not r.excluded]

    rows, traces, events, artifacts, params, fit_metrics = [], {}, {}, {}, {}, {}
    for fold in fold_list:
        training = {
            animal: [tables[r.recording_id] for r in usable if r.animal_id == animal]
            for animal in fold.training_animals
        }
        fit = fit_fold(fold, training)

        counts, labels, probs, trace_parts, event_parts = [], [], [], [], []
        for rec in (r for r in usable if r.animal_id == fold.evaluation_animal):
            table = tables[rec.recording_id]
            p = fit.predict(table)
            pred = form_events(
                table["start_s"].to_numpy(), p, rec.duration_s, window_s=window_s
            )
            counts.append(score_recording(rec.events, pred, rec.duration_s))
            labels.append(table["label"].to_numpy())
            probs.append(p)
            trace_parts.append(_trace(table, p))
            event_parts.append(_events(rec.recording_id, pred))

        metrics = animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))
        rows.append({"evaluation_animal": fold.evaluation_animal, **metrics})
        traces[fold.evaluation_animal] = pl.concat(trace_parts)
        events[fold.evaluation_animal] = pl.concat(event_parts)
        artifacts[fold.evaluation_animal] = fit.artifacts
        params[fold.evaluation_animal] = fit.params
        fit_metrics[fold.evaluation_animal] = fit.metrics

    per_animal = pl.DataFrame(rows)
    return CVResult(
        per_animal=per_animal,
        summary=summarise(per_animal),
        traces=traces,
        events=events,
        folds=fold_list,
        recordings_used=sorted(r.recording_id for r in recordings),
        excluded=excluded,
        fold_artifacts=artifacts,
        fold_params=params,
        fold_metrics=fit_metrics,
    )
