"""The CatBoost stage-2 search: post-processing chosen inside LOAO (004; contracts/cli.md).

For each candidate in ``config.CANDIDATES``: load its out-of-fold traces, score every
setting of the fixed grid on every animal, check the provisional setting reproduces the
source run (SC-002), choose each fold's setting from its 7 training animals among the
settings within the bridge cap (FR-004b), and score the evaluation animal under that
choice. Then apply the selection rule (FR-013), compute the comparisons and the 2 × 2
table, and log everything to experiment ``catboost-stage2``.

A score table depends only on the traces and the grid, so when an earlier stage-2 run
scored the same grid for the same source run, its table is reused (and still checked);
``--rescore`` scores again. Nothing is logged until every candidate has passed the
provisional check. If a summary run with the same grid, bridge cap and candidate runs
exists, its results are printed and nothing is recomputed; ``--force`` recomputes.

Development numbers are selected maxima: the candidates were chosen on these 8 animals.

Exit codes: 0 = done or already done; 1 = a candidate has no run ID, its traces are
incomplete, or the provisional check failed.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import polars as pl
from mlflow.tracking import MlflowClient

from mouse_seizure import config, prepare, stage2, tracking
from mouse_seizure.events import PROVISIONAL

SHOWN = stage2.REPORTED


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force", action="store_true", help="recompute even if already done"
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="score every setting again instead of reusing a logged score table",
    )
    return parser.parse_args(argv)


def _download(run_id: str, path: str) -> Path:
    tmp = tempfile.mkdtemp()
    return Path(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=path, dst_path=tmp
        )
    )


def source_per_animal(run_id: str) -> pl.DataFrame:
    return pl.read_parquet(_download(run_id, "per_animal_metrics.parquet"))


def source_experiment(run_id: str) -> str:
    client = MlflowClient()
    return client.get_experiment(client.get_run(run_id).info.experiment_id).name


def _means(df: pl.DataFrame) -> str:
    return "  ".join(f"{m} {df[m].mean():.4f}" for m in SHOWN)


def print_candidate(name, seconds, choices, result, provisional, frozen) -> None:
    per = {r["evaluation_animal"]: r for r in result.per_animal.iter_rows(named=True)}
    print(
        "evaluation  id    onset  cont  smooth  gap  min   inner F1  ties  edges"
        "            bound                 sens   FA/h    F1  count err"
    )
    for c in choices.iter_rows(named=True):
        m = per[c["evaluation_animal"]]
        print(
            f"{c['evaluation_animal']:<10}  {c['setting_id']:<4}  {c['onset']:.2f}   "
            f"{c['continuation']:.2f}  {c['smooth_s']:<6.1f}  {c['merge_gap_s']:<3.1f}  "
            f"{c['min_duration_s']:<4.1f}  {c['inner_mean_event_f1']:.4f}    "
            f"{c['n_tied']:<4}  {c['edge_flags'] or '-':<15}  "
            f"{c['bound_flags'] or '-':<20}  "
            f"{m['event_sensitivity']:.3f}  {m['false_alarms_per_hour']:5.2f}  "
            f"{m['event_f1']:.3f}  {m['burden_error_eph']:+6.2f}"
        )
    nested = result.per_animal
    print(f"provisional (0.5 / 0.5 / none / 0.5 s / 1 s): {_means(provisional)}")
    print(f"nested stage-2 (honest):                     {_means(nested)}")
    setting = ", ".join(f"{f}={frozen[f]}" for f in stage2.FIELDS)
    print(
        f"frozen setting (selected maximum): id {frozen['setting_id']}: {setting}; "
        f"mean event F1 {frozen['mean_event_f1']:.4f}, ties {frozen['n_tied']}, "
        f"edges [{frozen['edge_flags']}], bound [{frozen['bound_flags']}]"
    )
    print(f"({seconds / 60:.1f} min)")


def print_summary(selection, comparisons, two, rankings, stage2_ids, summary_id):
    print("\n=== selection (rule FR-013) ===")
    print(selection["rule"])
    print("candidate  mean nested event F1   p vs c26   non-zero  qualifies")
    for r in selection["candidates"]:
        p = "-" if r["p_vs_reference"] is None else f"{r['p_vs_reference']:.4f}"
        nz = "-" if r["n_nonzero"] is None else str(r["n_nonzero"])
        print(
            f"{r['name']:<9}  {r['mean_nested_event_f1']:.4f}                 "
            f"{p:<9}  {nz:<8}  {r['qualifies']}"
        )
    fs = selection["frozen_setting"]
    setting = ", ".join(f"{f}={fs[f]}" for f in stage2.FIELDS)
    print(
        f"\nchosen pipeline: {selection['chosen']} with setting {fs['setting_id']} "
        f"({setting})"
    )
    print(f"untuned model qualifies: {selection['untuned_qualifies']}")
    print(f"top-3 outcome: {selection['outcome']}")
    for metric, label in (
        ("event_f1", "event F1"),
        ("burden_error_eph", "signed count error"),
        ("abs_burden_error_eph", "absolute count error"),
    ):
        print(f"\npost-processing effect (nested minus provisional, {label}):")
        model_row = None
        for r in comparisons.iter_rows(named=True):
            if r["metric"] != metric:
                continue
            if r["comparison"].startswith("postprocessing:"):
                name = r["comparison"].split(":")[1]
                print(f"  {name:<8} {r['mean_diff']:+.4f}  p = {r['p']:.4f}")
            elif r["comparison"] == "model:nested":
                model_row = r
        if model_row is not None:
            print(
                f"model effect under tuned post-processing ({model_row['a']} minus "
                f"{model_row['b']}, {label}): {model_row['mean_diff']:+.4f}  "
                f"p = {model_row['p']:.4f}"
            )
    print("\n2 x 2 (means ± SD over 8 animals; selected maxima)")
    print(
        "model     post-processing  sensitivity      FA/h            event F1"
        "         count error (ev/h)  |count error|"
    )
    for r in two.iter_rows(named=True):
        print(
            f"{r['model']:<8}  {r['postprocessing']:<15}  "
            f"{r['event_sensitivity_mean']:.3f} ± {r['event_sensitivity_sd']:.3f}  "
            f"{r['false_alarms_per_hour_mean']:5.2f} ± {r['false_alarms_per_hour_sd']:5.2f}  "
            f"{r['event_f1_mean']:.3f} ± {r['event_f1_sd']:.3f}  "
            f"{r['burden_error_eph_mean']:+6.2f} ± {r['burden_error_eph_sd']:5.2f}  "
            f"{r['abs_burden_error_eph_mean']:5.2f} ± {r['abs_burden_error_eph_sd']:5.2f}"
        )
    print("\nrankings (tuned candidates)")
    print("candidate  config  weights       AUPRC   AUPRC rank  nested F1  F1 rank")
    for r in rankings.iter_rows(named=True):
        print(
            f"{r['candidate']:<9}  {r['configuration']:<6}  {r['class_weights']:<12}  "
            f"{r['search_auprc']:.4f}  {r['auprc_rank']:<10}  "
            f"{r['mean_nested_event_f1']:.4f}     {r['nested_rank']}"
        )
    print("\ncomparisons (paired signed-rank test; 'noise' where p >= 0.05)")
    print(
        "comparison              metric                 a                 b"
        "                    mean diff  n≠0  p"
    )
    for r in comparisons.iter_rows(named=True):
        note = "  noise" if r["inside_noise"] else ""
        print(
            f"{r['comparison']:<22}  {r['metric']:<21}  {r['a']:<16}  {r['b']:<19}  "
            f"{r['mean_diff']:+9.4f}  {r['n_nonzero']:<3}  {r['p']:.4f}{note}"
        )
    print("\nruns:")
    for name, run_id in stage2_ids.items():
        print(f"  {name:<8} {run_id}")
    print(f"  summary  {summary_id}")


def print_existing(summary_id: str) -> None:
    run = MlflowClient().get_run(summary_id)
    selection = json.loads(_download(summary_id, "selection.json").read_text())
    tables = {
        n: pl.read_parquet(_download(summary_id, f"{n}.parquet"))
        for n in ("comparisons", "two_by_two", "rankings")
    }
    stage2_ids = {
        k.removeprefix("stage2."): v
        for k, v in run.data.params.items()
        if k.startswith("stage2.")
    }
    print_summary(
        selection,
        tables["comparisons"],
        tables["two_by_two"],
        tables["rankings"],
        stage2_ids,
        summary_id,
    )


def rankings_table(nested: dict[str, pl.DataFrame]) -> pl.DataFrame:
    tuned = [c for c in config.CANDIDATES if c.configuration is not None]
    means = {c.name: float(nested[c.name]["event_f1"].mean()) for c in tuned}
    order = sorted(means, key=lambda n: -means[n])
    return pl.DataFrame(
        {
            "candidate": [c.name for c in tuned],
            "configuration": [c.configuration for c in tuned],
            "class_weights": [c.class_weights for c in tuned],
            "search_auprc": [c.search_auprc for c in tuned],
            "auprc_rank": [c.auprc_rank for c in tuned],
            "mean_nested_event_f1": [means[c.name] for c in tuned],
            "nested_rank": [order.index(c.name) + 1 for c in tuned],
        }
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    missing = [c.name for c in config.CANDIDATES if len(c.run_id) != 32]
    if missing:
        print(f"refused: no run ID for {', '.join(missing)}")
        return 1

    definition = stage2.grid_definition()
    grid = stage2.setting_grid(definition)
    if len(grid) != definition["size"] or PROVISIONAL not in grid:
        print("refused: the grid does not contain the provisional setting")
        return 1
    ghash = stage2.grid_hash(definition)
    shash = stage2.selection_hash(definition)
    n_sel = len(stage2.selectable_ids(grid))
    print(f"grid: {len(grid)} settings, hash {ghash[:12]}")
    print(
        f"bridge cap {config.STAGE2.bridge_cap_s:g} s: {n_sel} selectable settings, "
        f"selection hash {shash[:12]}"
    )

    tracking.open_experiment(config.STAGE2.experiment)
    run_ids = {c.name: c.run_id for c in config.CANDIDATES}
    existing = tracking.find_stage2_summary(shash, run_ids)
    if existing and not args.force:
        print(f"already done: summary run {existing}; nothing recomputed")
        print_existing(existing)
        return 0

    manifest = prepare.prepare_all()
    recordings = prepare.load_recordings("train", manifest)
    provisional_id = grid.index(PROVISIONAL)

    computed: dict[str, dict] = {}
    for c in config.CANDIDATES:
        print(f"\n=== {c.name} (source run {c.run_id})")
        t1 = time.perf_counter()
        try:
            traces = stage2.load_candidate(c, recordings)
        except ValueError as e:
            print(f"refused: {e}")
            return 1

        def progress(done: int, total: int, t1: float = t1) -> None:
            if done % 20 == 0 or done == total:
                elapsed = time.perf_counter() - t1
                print(f"  scored {done}/{total} threshold groups ({elapsed:.0f} s)")
                sys.stdout.flush()

        reused = (
            None if args.rescore else tracking.find_stage2_score_table(c.run_id, ghash)
        )
        if reused:
            table = pl.read_parquet(_download(reused, "score_table.parquet"))
            print(f"score table reused from stage-2 run {reused}")
        else:
            table = stage2.score_table(traces, recordings, grid, progress)
        problems = stage2.check_provisional(table, grid, source_per_animal(c.run_id))
        if problems:
            print("provisional check FAILED (SC-002); nothing logged:")
            for p in problems:
                print(f"  {p}")
            return 1
        print("provisional check passed: the score table reproduces the source run")
        choices = stage2.fold_choices(table, grid)
        result = stage2.nested_result(traces, recordings, choices, grid)
        frozen = stage2.frozen_choice(table, grid)
        provisional = stage2.per_animal_at(table, provisional_id)
        seconds = time.perf_counter() - t1
        print_candidate(c.name, seconds, choices, result, provisional, frozen)
        computed[c.name] = {
            "table": table,
            "choices": choices,
            "result": result,
            "frozen": frozen,
            "provisional": provisional,
            "seconds": seconds,
            "reused": reused,
        }
        del traces

    stage2_ids = {}
    for c in config.CANDIDATES:
        d = computed[c.name]
        settings, tags, artifacts, metrics = stage2.candidate_record(
            c,
            d["table"],
            d["choices"],
            d["frozen"],
            definition,
            seconds=d["seconds"],
            source_experiment=source_experiment(c.run_id),
            score_table_run_id=d["reused"],
        )
        stage2_ids[c.name] = tracking.log_cv(
            d["result"],
            settings,
            feature=tracking.STAGE2_FEATURE,
            extra_artifacts=artifacts,
            extra_metrics=metrics,
            tags=tags,
        )

    nested = {n: d["result"].per_animal for n, d in computed.items()}
    provisional = {n: d["provisional"] for n, d in computed.items()}
    selection = stage2.select_pipeline(
        nested, {n: d["frozen"] for n, d in computed.items()}
    )
    selection["chosen_run_id"] = stage2_ids[selection["chosen"]]
    selection["outcome"] = stage2.top3_outcome(nested, selection)
    comparisons = stage2.comparisons(provisional, nested, selection)
    two = stage2.two_by_two(provisional, nested, selection)
    rankings = rankings_table(nested)
    settings = {
        "rule": stage2.RULE,
        "alpha": config.STAGE2.alpha,
        "reference": config.STAGE2.reference,
        "grid_hash": ghash,
        "bridge_cap_s": config.STAGE2.bridge_cap_s,
        "selection_hash": shash,
        **{f"candidate.{n}": r for n, r in run_ids.items()},
        **{f"stage2.{n}": r for n, r in stage2_ids.items()},
    }
    summary_id = tracking.log_stage2_summary(
        selection, comparisons, two, rankings, settings
    )
    print_summary(selection, comparisons, two, rankings, stage2_ids, summary_id)
    print(f"\n({(time.perf_counter() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
