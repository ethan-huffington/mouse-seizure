"""Feature 005's checks on logged runs (quickstart steps 2, 5 and 6).

    uv run python experiments/check_unet.py catboost [RUN]   # SC-006, default run b2ed33ac
    uv run python experiments/check_unet.py leakage RUN      # SC-002
    uv run python experiments/check_unet.py traces RUN       # SC-005
    uv run python experiments/check_unet.py search           # 006 SC-006: every configuration
    uv run python experiments/check_unet.py reproduce RUN ANIMAL  # retrain one fold, compare

Each prints PASS or FAIL per check and exits 1 if any check fails.
"""

import math
import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow import MlflowClient

from mouse_seizure import config, prepare, tracking
from mouse_seizure.events import form_events
from mouse_seizure.scoring import animal_metrics, score_recording

CATBOOST_UNTUNED = "b2ed33ac18634e498775ec43d2f7f880"


def _children(parent_run_id: str) -> list:
    client = MlflowClient()
    parent = client.get_run(parent_run_id)
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
    )
    return sorted(children, key=lambda r: r.data.tags["evaluation_animal"])


def _download(run_id: str, path: str, tmp: str) -> Path:
    dst = Path(tmp) / run_id
    dst.mkdir(exist_ok=True)
    return Path(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=path, dst_path=str(dst)
        )
    )


AUPRC_TOL = 1e-6
"""AUPRC is recomputed from the stored float32 trace, the logged value came from float64
probabilities; the difference is rounding (about 2e-9). AUPRC does not pass through event
formation, so it cannot reveal a change there."""


def _same(name: str, a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= AUPRC_TOL if name == "auprc" else a == b


def check_catboost(run_id: str) -> bool:
    """SC-006: the run's traces re-scored with today's event formation match its log."""
    recordings = prepare.load_recordings("train", prepare.prepare_all())
    by_id = {r.recording_id: r for r in recordings if not r.excluded}
    traces = tracking.load_traces(run_id)
    parts = {
        k[0]: t for k, t in traces.partition_by("recording_id", as_dict=True).items()
    }
    logged = tracking.load_per_animal(run_id)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for child in _children(run_id):
            animal = child.data.tags["evaluation_animal"]
            logged_events = pl.read_parquet(
                _download(child.info.run_id, "events.parquet", tmp)
            )
            counts, labels, probs, events_ok = [], [], [], True
            for rec in sorted(
                (r for r in by_id.values() if r.animal_id == animal),
                key=lambda r: r.recording_id,
            ):
                t = parts[rec.recording_id].sort("start_s")
                p = t["probability"].to_numpy()
                pred = form_events(t["start_s"].to_numpy(), p, rec.duration_s)
                old = logged_events.filter(pl.col("recording_id") == rec.recording_id)
                events_ok &= np.array_equal(
                    pred, old.select("onset_s", "offset_s").to_numpy().reshape(-1, 2)
                )
                counts.append(score_recording(rec.events, pred, rec.duration_s))
                labels.append(t["label"].to_numpy())
                probs.append(p)
            m = animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))
            row = logged.filter(pl.col("evaluation_animal") == animal).row(
                0, named=True
            )
            diffs = [k for k, v in m.items() if not _same(k, float(v), float(row[k]))]
            good = events_ok and not diffs
            ok &= good
            print(
                f"  {animal}: events {'identical' if events_ok else 'DIFFER'}, "
                f"metrics {'identical' if not diffs else 'DIFFER: ' + ', '.join(diffs)}"
            )
    print(
        f"SC-006 {'PASS' if ok else 'FAIL'}: run {run_id[:8]} re-scored "
        f"(events and event metrics exact; AUPRC within {AUPRC_TOL:g}, float32 traces)"
    )
    return ok


def check_leakage(run_id: str) -> bool:
    """SC-002: no fold's sampler could draw from its evaluation animal or the test split."""
    manifest = prepare.prepare_all()
    animal_of = {
        r.recording_id: r.animal_id
        for split in ("train", "test")
        for r in prepare.load_recordings(split, manifest)
    }
    ok = True
    children = _children(run_id)
    for child in children:
        animal = child.data.tags["evaluation_animal"]
        drawn = child.data.params["training_recordings"].split(",")
        owners = {animal_of.get(rid, "unknown") for rid in drawn}
        bad = animal in owners or any(not o.startswith("train_") for o in owners)
        expected = set(child.data.params["training_animals"].split(","))
        bad |= owners != expected
        ok &= not bad
        print(
            f"  {animal}: {len(drawn)} recordings from {len(owners)} animals"
            f"{'  <-- LEAK' if bad else ''}"
        )
    ok &= len(children) == 8
    print(f"SC-002 {'PASS' if ok else 'FAIL'}: {len(children)} folds checked")
    return ok


def check_traces(run_id: str) -> bool:
    """SC-005: 40 traces reload by parent ID, cover every recording, carry their width."""
    recordings = prepare.load_recordings("train", prepare.prepare_all())
    width = MlflowClient().get_run(run_id).data.params.get("trace_window_s")
    traces = tracking.load_traces(run_id)
    counts = dict(traces.group_by("recording_id").len().iter_rows())
    bad = [
        r.recording_id
        for r in recordings
        if counts.get(r.recording_id) != -(-r.n_samples // config.TRACE_BIN_N)
    ]
    ok = width == str(config.TRACE_BIN_S) and len(counts) == 40 and not bad
    print(
        f"SC-005 {'PASS' if ok else 'FAIL'}: {len(counts)} recordings, "
        f"{traces.height:,} rows, trace_window_s = {width}"
        + (f", wrong row counts: {', '.join(bad)}" if bad else "")
    )
    return ok


def check_search() -> bool:
    """006 SC-006: no configuration's fold trained on its held-out animals or the test split."""
    from mouse_seizure import loao, search, unet_search

    d = unet_search.definition()
    manifest = prepare.prepare_all()
    animal_of = {
        r.recording_id: r.animal_id
        for split in ("train", "test")
        for r in prepare.load_recordings(split, manifest)
    }
    animals = sorted({a for a in animal_of.values() if a.startswith("train_")})
    folds = loao.grouped_folds(animals, d.budget.group_size)
    study = search.open_search(manifest, folds, create=False, definition=d)
    ok, checked = True, 0
    for t in study.get_trials():
        for i, fold in enumerate(folds):
            drawn = t.user_attrs.get(f"training_recordings_{i}")
            if drawn is None:
                continue
            owners = {animal_of.get(r, "unknown") for r in drawn.split(",")}
            bad = owners != set(fold.training_animals)
            ok &= not bad
            checked += 1
            if bad:
                print(f"  configuration {t.number}, fold {fold.name}: LEAK {owners}")
    print(
        f"006 SC-006 {'PASS' if ok else 'FAIL'}: {checked} configuration folds checked"
    )
    return ok


def _params_from_run(run_id: str) -> tuple[config.UNetParams, int]:
    import dataclasses

    p = MlflowClient().get_run(run_id).data.params
    kwargs = {}
    for f in dataclasses.fields(config.UNetParams):
        raw = p[f"unet_{f.name}"]
        if f.name == "widths":
            kwargs[f.name] = tuple(int(w) for w in raw.split(","))
        elif isinstance(f.default, int):
            kwargs[f.name] = int(raw)
        else:
            kwargs[f.name] = float(raw)
    return config.UNetParams(**kwargs), int(p["seed"])


def check_reproduce(run_id: str, animal: str) -> bool:
    """Retrain one fold of a logged U-Net run from its own params; compare its trace."""
    from mouse_seizure import loao, unet

    params, seed = _params_from_run(run_id)
    recordings = [
        r
        for r in prepare.load_recordings("train", prepare.prepare_all())
        if not r.excluded
    ]
    fold = next(
        f for f in loao.folds([r.animal_id for r in recordings]) if f.name == animal
    )
    tables = {r.recording_id: unet.bin_table(r) for r in recordings}
    fit = unet.make_fit_fold(recordings, seed=seed, params=params)(
        fold,
        {
            a: [tables[r.recording_id] for r in recordings if r.animal_id == a]
            for a in fold.training_animals
        },
    )
    logged = tracking.load_traces(run_id).filter(pl.col("animal_id") == animal)
    ok = True
    for rec in sorted(
        (r for r in recordings if r.animal_id == animal), key=lambda r: r.recording_id
    ):
        p = fit.predict(tables[rec.recording_id]).astype(np.float32)
        old = logged.filter(pl.col("recording_id") == rec.recording_id)
        same = np.array_equal(p, old["probability"].to_numpy())
        ok &= same
        print(f"  {rec.recording_id}: {'identical' if same else 'DIFFERS'}")
    print(f"SC-005 {'PASS' if ok else 'FAIL'}: {animal} of run {run_id[:8]} retrained")
    return ok


def main() -> int:
    commands = {"catboost", "leakage", "traces", "search", "reproduce"}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print(__doc__)
        return 2
    command = sys.argv[1]
    run_id = sys.argv[2] if len(sys.argv) > 2 else None
    if command == "catboost":
        tracking.open_experiment("catboost-features")
        return 0 if check_catboost(run_id or CATBOOST_UNTUNED) else 1
    if command == "search":
        return 0 if check_search() else 1
    if command == "reproduce":
        if run_id is None or len(sys.argv) < 4:
            print("reproduce needs a run ID and an animal")
            return 2
        tracking.open_experiment(config.UNET_EXPERIMENT)
        return 0 if check_reproduce(run_id, sys.argv[3]) else 1
    if run_id is None:
        print(f"{command} needs a run ID")
        return 2
    tracking.open_experiment(config.UNET_EXPERIMENT)  # sets the store; IDs are global
    check = check_leakage if command == "leakage" else check_traces
    return 0 if check(run_id) else 1


if __name__ == "__main__":
    sys.exit(main())
