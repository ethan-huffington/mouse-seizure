"""Check that sample-level metrics on the 10 Hz scoring grid match a finer 40 Hz grid.

Uses one evaluation animal's predicted events from the latest logged LOAO run and the
annotated events from the prepared cache (research R6; tasks T033). Prints the metrics on
both grids and their differences.

    uv run python experiments/check_scoring_grid.py [train_M1]
"""

import sys

import mlflow
import numpy as np
import polars as pl
from sklearn.metrics import cohen_kappa_score
from timescoring import scoring as ts
from timescoring.annotations import Annotation

from mouse_seizure import prepare, tracking

GRIDS = (10, 40)


def latest_events(animal: str) -> pl.DataFrame:
    exp_id = tracking.open_experiment("e2e-skeleton")
    parents = mlflow.search_runs(
        [exp_id],
        filter_string="tags.run_kind = 'cv_parent'",
        order_by=["start_time DESC"],
    )
    parent_id = parents.iloc[0]["run_id"]
    child = mlflow.search_runs(
        [exp_id],
        filter_string=(
            f"tags.mlflow.parentRunId = '{parent_id}' and tags.evaluation_animal = '{animal}'"
        ),
    ).iloc[0]["run_id"]
    print(f"parent run {parent_id}, child {child} ({animal})")
    return pl.read_parquet(
        mlflow.artifacts.download_artifacts(
            run_id=child, artifact_path="events.parquet"
        )
    )


def masks(events: np.ndarray, duration_s: float, fs: int) -> np.ndarray:
    n = round(duration_s * fs)
    return Annotation([tuple(map(float, e)) for e in events], fs, n).mask


def main(animal: str = "train_M1") -> int:
    predicted = latest_events(animal)
    recordings = [r for r in prepare.load_recordings("train") if r.animal_id == animal]
    results = {}
    for fs in GRIDS:
        ref, hyp = [], []
        for rec in recordings:
            pred = predicted.filter(pl.col("recording_id") == rec.recording_id)
            ref.append(masks(rec.events, rec.duration_s, fs))
            hyp.append(
                masks(pred.select("onset_s", "offset_s").to_numpy(), rec.duration_s, fs)
            )
        r, h = np.concatenate(ref), np.concatenate(hyp)
        s = ts.SampleScoring(Annotation(r, fs), Annotation(h, fs), fs)
        results[fs] = {
            "sample_f1": float(s.f1),
            "sample_precision": float(s.precision),
            "sample_recall": float(s.sensitivity),
            "cohen_kappa": float(cohen_kappa_score(r, h)),
        }
    lo, hi = GRIDS
    print(f"{'metric':<18}{lo:>4} Hz{hi:>9} Hz{'diff':>12}")
    for name in results[lo]:
        a, b = results[lo][name], results[hi][name]
        print(f"{name:<18}{a:>8.5f}{b:>12.5f}{a - b:>12.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
