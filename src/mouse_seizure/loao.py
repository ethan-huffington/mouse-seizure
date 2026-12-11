"""Leave-one-animal-out cross-validation over the training animals (spec US2).

``run`` refuses any recording outside the training split before doing any work (SC-006).
It does not touch MLflow; ``tracking.log_cv`` records its result.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from mouse_seizure import baseline, config
from mouse_seizure.events import form_events
from mouse_seizure.scoring import animal_metrics, score_recording, summarise
from mouse_seizure.windows import window_table


@dataclass(frozen=True)
class Fold:
    evaluation_animal: str
    training_animals: tuple[str, ...]


@dataclass(frozen=True)
class CVResult:
    per_animal: pl.DataFrame
    summary: pl.DataFrame
    traces: dict[str, pl.DataFrame]
    events: dict[str, pl.DataFrame]
    folds: list[Fold]
    recordings_used: list[str]
    excluded: list[str]


def folds(animal_ids: list[str]) -> list[Fold]:
    """One fold per animal, in sorted order. Training-split animals only."""
    bad = [a for a in animal_ids if not a.startswith("train_")]
    if bad:
        raise ValueError(f"LOAO accepts training animals only, got: {', '.join(bad)}")
    animals = sorted(set(animal_ids))
    return [Fold(a, tuple(b for b in animals if b != a)) for a in animals]


def _check_training_only(recordings: list) -> None:
    bad = [r.recording_id for r in recordings if r.split != "train"]
    if bad:
        raise ValueError(f"test-split recordings must not enter LOAO: {', '.join(bad)}")


def _xy(table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return table.select(config.DESCRIPTORS).to_numpy(), table["label"].to_numpy()


def run(recordings: list) -> CVResult:
    """Train on 7 animals, predict the 8th, form events, score; once per animal."""
    _check_training_only(recordings)
    fold_list = folds([r.animal_id for r in recordings])

    excluded = [r.recording_id for r in recordings if r.excluded]
    usable = [r for r in recordings if not r.excluded]
    tables = {r.recording_id: window_table(r)[0] for r in usable}

    rows, traces, events = [], {}, {}
    for fold in fold_list:
        train = pl.concat(
            [
                tables[r.recording_id]
                for r in usable
                if r.animal_id in fold.training_animals
            ]
        )
        model = baseline.fit(*_xy(train))

        counts, labels, probs, trace_parts, event_parts = [], [], [], [], []
        for rec in (r for r in usable if r.animal_id == fold.evaluation_animal):
            table = tables[rec.recording_id]
            X, y = _xy(table)
            p = baseline.predict_proba(model, X)
            start = table["start_s"].to_numpy()
            pred = form_events(start, p, rec.duration_s)
            counts.append(score_recording(rec.events, pred, rec.duration_s))
            labels.append(y)
            probs.append(p)
            trace_parts.append(
                pl.DataFrame(
                    {
                        "recording_id": table["recording_id"],
                        "start_s": start,
                        "probability": pl.Series(p, dtype=pl.Float32),
                        "label": table["label"],
                    }
                )
            )
            event_parts.append(
                pl.DataFrame(
                    {
                        "recording_id": [rec.recording_id] * len(pred),
                        "onset_s": pred[:, 0],
                        "offset_s": pred[:, 1],
                    },
                    schema={
                        "recording_id": pl.String,
                        "onset_s": pl.Float64,
                        "offset_s": pl.Float64,
                    },
                )
            )

        metrics = animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))
        rows.append({"evaluation_animal": fold.evaluation_animal, **metrics})
        traces[fold.evaluation_animal] = pl.concat(trace_parts)
        events[fold.evaluation_animal] = pl.concat(event_parts)

    per_animal = pl.DataFrame(rows)
    return CVResult(
        per_animal=per_animal,
        summary=summarise(per_animal),
        traces=traces,
        events=events,
        folds=fold_list,
        recordings_used=sorted(r.recording_id for r in recordings),
        excluded=excluded,
    )
