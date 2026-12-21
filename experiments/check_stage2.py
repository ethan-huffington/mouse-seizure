"""Read-only checks for stage 2 after it learned trace widths (007 research R6).

``catboost``: SC-003. Feature 004's CatBoost stage 2 still reproduces. For every candidate,
13 sampled hysteresis groups (seed 0, plus the provisional group) are rescored at the
candidate's resolved width and compared with the logged score table row for row. Then
every fold choice, frozen setting, nested per-animal table, the selection, comparisons,
2 × 2 table and rankings are recomputed from the logged score tables and the traces, and
compared exactly with summary run ``config.CATBOOST_STAGE2_SUMMARY``.

``nested SUMMARY_RUN``: SC-001. For each candidate run of the summary and each fold,
setting the evaluation animal's event F1 to 1 for every setting in the logged score
table leaves the fold's choice unchanged: no fold read its own animal's scores.

Nothing is logged. Exit codes: 0 = PASS, 1 = FAIL.
"""

import argparse
import json
import random
import sys

import numpy as np
import polars as pl
from mlflow.tracking import MlflowClient

from mouse_seizure import config, prepare, stage2, tracking
from mouse_seizure.events import PROVISIONAL

N_GROUPS = 13


def _frames_equal(a: pl.DataFrame, b: pl.DataFrame) -> list[str]:
    """Columns that differ; floats compared exactly, NaN equal to NaN."""
    if a.columns != b.columns or a.height != b.height:
        return [f"shape/columns {a.shape} {a.columns} vs {b.shape} {b.columns}"]
    bad = []
    for col in a.columns:
        x, y = a[col], b[col]
        if x.dtype.is_float() and y.dtype.is_float():
            if not np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True):
                bad.append(col)
        elif x.to_list() != y.to_list():
            bad.append(col)
    return bad


def _jsonable(obj):
    return json.loads(json.dumps(obj))


def _sample(grid) -> list[int]:
    groups = sorted({(g.smooth_s, g.onset, g.continuation) for g in grid})
    rng = random.Random(0)
    pick = set(rng.sample(groups, N_GROUPS - 1)) | {
        (PROVISIONAL.smooth_s, PROVISIONAL.onset, PROVISIONAL.continuation)
    }
    return [
        sid
        for sid, g in enumerate(grid)
        if (g.smooth_s, g.onset, g.continuation) in pick
    ]


def check_catboost() -> int:
    d = stage2.catboost_definition()
    p = d.params
    tracking.open_experiment(p.experiment)
    summary = config.CATBOOST_STAGE2_SUMMARY
    run = MlflowClient().get_run(summary)
    definition = stage2.grid_definition(p)
    grid = stage2.setting_grid(definition)
    problems: list[str] = []
    if run.data.params["selection_hash"] != stage2.selection_hash(definition, p):
        problems.append("selection hash differs from the summary's")
    sample = _sample(grid)
    sub = [grid[i] for i in sample]
    print(f"summary {summary}; {len(sample)} sampled settings per candidate")

    recordings = prepare.load_recordings("train", prepare.prepare_all())
    nested, provisional, frozen = {}, {}, {}
    pid = grid.index(PROVISIONAL)
    for c in d.candidates:
        sid = run.data.params[f"stage2.{c.name}"]
        width = stage2.candidate_window_s(c)
        traces = stage2.load_candidate(c, recordings)
        logged = pl.read_parquet(tracking.download_artifact(sid, "score_table.parquet"))
        fresh = stage2.score_table(traces, recordings, sub, window_s=width)
        fresh = fresh.with_columns(
            pl.col("setting_id").replace_strict(dict(enumerate(sample)))
        ).sort("setting_id", "animal_id")
        old = logged.filter(pl.col("setting_id").is_in(sample)).sort(
            "setting_id", "animal_id"
        )
        bad = _frames_equal(fresh, old)
        problems += [f"{c.name}: rescored {col} differs" for col in bad]

        choices = stage2.fold_choices(logged, grid, p)
        logged_choices = pl.read_parquet(
            tracking.download_artifact(sid, "fold_choices.parquet")
        )
        problems += [
            f"{c.name}: fold choice {col} differs"
            for col in _frames_equal(choices, logged_choices)
        ]
        frozen[c.name] = stage2.frozen_choice(logged, grid, p)
        logged_frozen = json.loads(
            tracking.download_artifact(sid, "frozen_setting.json").read_text()
        )
        if _jsonable(frozen[c.name]) != logged_frozen:
            problems.append(f"{c.name}: frozen setting differs")
        result = stage2.nested_result(traces, recordings, choices, grid, window_s=width)
        logged_nested = pl.read_parquet(
            tracking.download_artifact(sid, "per_animal_metrics.parquet")
        )
        problems += [
            f"{c.name}: nested {col} differs"
            for col in _frames_equal(result.per_animal, logged_nested)
        ]
        nested[c.name] = result.per_animal
        provisional[c.name] = stage2.per_animal_at(logged, pid)
        print(f"  {c.name}: width {width:g} s, {len(bad)} rescoring mismatches")
        del traces

    selection = stage2.select_pipeline(nested, frozen, d.candidates, p)
    stage2_ids = {c.name: run.data.params[f"stage2.{c.name}"] for c in d.candidates}
    selection["chosen_run_id"] = stage2_ids[selection["chosen"]]
    selection["outcome"] = stage2.top3_outcome(nested, selection, d.candidates)
    logged_sel = json.loads(
        tracking.download_artifact(summary, "selection.json").read_text()
    )
    if _jsonable(selection) != logged_sel:
        problems.append("selection differs")
    tables = {
        "comparisons": stage2.comparisons(
            provisional, nested, selection, d.candidates, d.contrasts
        ),
        "two_by_two": stage2.two_by_two(provisional, nested, selection, d.candidates),
        "rankings": stage2.rankings_table(nested, d.candidates),
    }
    for name, table in tables.items():
        logged_t = pl.read_parquet(
            tracking.download_artifact(summary, f"{name}.parquet")
        )
        problems += [f"{name}: {col} differs" for col in _frames_equal(table, logged_t)]
    if run.data.params["rule"] != selection["rule"]:
        problems.append("rule text differs")

    if problems:
        print("SC-003 FAIL:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(
        f"SC-003 PASS: {len(d.candidates)} candidates; sampled rescoring, fold choices, "
        "frozen settings, nested results, selection, comparisons, 2 x 2 and rankings "
        "all identical"
    )
    return 0


def check_nested(summary: str) -> int:
    tracking.open_experiment(config.STAGE2.experiment)  # points MLflow at the store
    run = MlflowClient().get_run(summary)
    experiment = MlflowClient().get_experiment(run.info.experiment_id).name
    params = (
        config.UNET_STAGE2
        if experiment == config.UNET_STAGE2.experiment
        else config.STAGE2
    )
    grid = stage2.setting_grid(stage2.grid_definition(params))
    allowed = stage2.selectable_ids(grid, params)
    problems, n = [], 0
    for key, sid in sorted(run.data.params.items()):
        if not key.startswith("stage2."):
            continue
        table = pl.read_parquet(tracking.download_artifact(sid, "score_table.parquet"))
        choices = pl.read_parquet(
            tracking.download_artifact(sid, "fold_choices.parquet")
        )
        animals = sorted(table["animal_id"].unique().to_list())
        for row in choices.iter_rows(named=True):
            animal = row["evaluation_animal"]
            corrupt = table.with_columns(
                pl.when(pl.col("animal_id") == animal)
                .then(1.0)
                .otherwise(pl.col("event_f1"))
                .alias("event_f1")
            )
            training = [a for a in animals if a != animal]
            got, _, _ = stage2.choose(corrupt, training, allowed)
            n += 1
            if got != row["setting_id"]:
                problems.append(f"{key} {animal}: {got} vs logged {row['setting_id']}")
            if row["training_animals"] != ",".join(training):
                problems.append(
                    f"{key} {animal}: training animals {row['training_animals']}"
                )
    if problems or n == 0:
        print("SC-001 FAIL:", *problems, sep="\n  ")
        return 1
    print(f"SC-001 PASS: {n} folds; no fold's choice depends on its evaluation animal")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("catboost", help="SC-003: CatBoost stage 2 reproduces")
    nested = sub.add_parser("nested", help="SC-001: no fold used its evaluation animal")
    nested.add_argument("summary")
    args = parser.parse_args(argv)
    if args.command == "catboost":
        return check_catboost()
    return check_nested(args.summary)


if __name__ == "__main__":
    sys.exit(main())
