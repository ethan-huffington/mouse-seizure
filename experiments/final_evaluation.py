"""The test-split evaluation of the frozen pipelines (008; contracts/cli.md).

    uv run python experiments/final_evaluation.py preregister [--replace]
    caffeinate -s uv run python experiments/final_evaluation.py rehearse [--recipe NAME]
    caffeinate -s uv run python experiments/final_evaluation.py run
    uv run python experiments/final_evaluation.py show

``rehearse`` and ``preregister`` read no test-split data. ``run`` reads it once, after
the pre-registration and run-once checks pass; nothing is chosen from its results.

Exit codes: 0 = done; 1 = refused or failed.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import polars as pl

from mouse_seizure import config, final, prepare, tracking

HEADLINES = ("event_sensitivity", "false_alarms_per_hour")


def _recipes(defn: dict) -> dict[str, dict]:
    return {r["name"]: r for r in defn["recipes"]}


def cmd_preregister(args: argparse.Namespace) -> int:
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    live = final.definition(prepare.read_manifest())
    path = final.PREREGISTRATION
    if path.is_file() and not args.replace:
        doc = json.loads(path.read_text())
        if final.differences({k: v for k, v in doc.items() if k != "hash"}, live):
            print(
                f"refused: {path.name} exists and differs from the live definition; "
                "pass --replace to overwrite it (the change will show in git)"
            )
            return 1
        print(f"{path.name} is up to date (hash {doc['hash']})")
        return 0
    doc = final.write_preregistration(path, live)
    rel = path.relative_to(config.ROOT)
    print(f"wrote {rel}\nhash {doc['hash']}\ncode hash {doc['code_hash']}")
    for p in doc["pipelines"]:
        r = _recipes(doc)[p["recipe"]]
        s = r["frozen_setting"] if p["kind"] == "frozen" else doc["provisional_setting"]
        print(
            f"  {p['name']:<34} {p['role']:<12} onset {s['onset']}/{s['continuation']} "
            f"smooth {s['smooth_s']} s gap {s['merge_gap_s']} s min {s['min_duration_s']} s"
        )
    print(
        "\nReview it, then commit it with the code before `run`:\n"
        f"  git add {rel} src experiments tests\n"
        '  git commit -m "Pre-register 008: test-split evaluation"'
    )
    return 0


def cmd_rehearse(args: argparse.Namespace) -> int:
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    manifest = prepare.read_manifest()
    defn = final.definition(manifest)
    recordings = prepare.load_recordings("train", manifest)
    names = [args.recipe] if args.recipe else list(_recipes(defn))
    ok = True
    for name in names:
        t0 = time.perf_counter()
        r = final.rehearse(_recipes(defn)[name], recordings)
        ok &= r["passed"]
        print(
            f"{'PASS' if r['passed'] else 'FAIL'} {name} on {r['fold']}: "
            f"refit {r['train_seconds'] / 60:.1f} min, total "
            f"{(time.perf_counter() - t0) / 60:.1f} min"
        )
        for k in (
            "table_problems",
            "trace_problems",
            "nested_mismatches",
            "provisional_mismatches",
        ):
            for line in r[k]:
                print(f"  {k}: {line}")
    print(f"SC-001 {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _fmt(mean: float, sd: float, digits: int) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def print_results(
    side: pl.DataFrame,
    comparisons: pl.DataFrame,
    spread: dict[str, pl.DataFrame],
    defn: dict,
    compute: dict,
) -> None:
    print(
        "\n=== test split (10 animals; mean ± SD) beside development (8 animals, "
        "selected maxima)"
    )
    print(f"{'pipeline':<34} {'metric':<22} {'development':>17} {'test':>17}")
    for row in side.iter_rows(named=True):
        d = 1 if row["metric"] == "false_alarms_per_hour" else 3
        print(
            f"{row['pipeline']:<34} {row['metric']:<22} "
            f"{_fmt(row['development_mean'], row['development_sd'], d):>17} "
            f"{_fmt(row['test_mean'], row['test_sd'], d):>17}"
            + ("" if row["test_n"] == 10 else f"  (n = {row['test_n']})")
        )
    print(
        "\n=== comparisons (paired signed-rank across test animals; reporting only, "
        "nothing is chosen)"
    )
    print(
        f"{'comparison':<24} {'metric':<22} {'mean a':>8} {'mean b':>8} {'diff':>8} "
        f"{'n':>3} {'n≠0':>4} {'p':>7}"
    )
    for row in comparisons.iter_rows(named=True):
        print(
            f"{row['comparison']:<24} {row['metric']:<22} {row['mean_a']:8.3f} "
            f"{row['mean_b']:8.3f} {row['mean_diff']:+8.3f} {row['n']:3d} "
            f"{row['n_nonzero']:4d} {row['p']:7.4f}"
            + ("  noise" if row["noise"] else "")
            + (f"  dropped {row['dropped']}" if row["dropped"] else "")
        )
    for name, table in spread.items():
        print(f"\n=== seed spread, {name} (seeds 0-2; seed 0 is the result)")
        for row in table.filter(pl.col("evaluation_animal") == "all").iter_rows(
            named=True
        ):
            seeds = " ".join(f"{row[k]:.3f}" for k in row if k.startswith("seed"))
            print(f"  {row['metric']:<22} seed means {seeds}  SD {row['sd']:.4f}")
    print(f"\npublished benchmark ({defn['benchmark']['source']}):")
    for k, v in defn["benchmark"].items():
        if k != "source":
            print(f"  {k}: {v}")
    print(
        f"\nU-Net refit compute: {compute['unet_hours']:.2f} h (evaluation; the "
        f"development total is {compute['unet_development_hours']:.1f} h of the 24 h "
        "search budget)"
    )


def cmd_run(args: argparse.Namespace) -> int:
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    done = final.completed_run()
    if done:
        print(f"refused: the test split was evaluated in run {done}")
        return cmd_show(args)
    manifest = prepare.read_manifest()
    live = final.definition(manifest)
    problems = final.check_preregistration(final.PREREGISTRATION, live)
    if problems:
        print("refused (no test-split data read):")
        for p in problems:
            print(f"  {p}")
        return 1
    doc = json.loads(final.PREREGISTRATION.read_text())
    previous = [r.info.run_id for r in final.attempts()]
    recipes = _recipes(doc)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with mlflow.start_run(run_name="test-split-evaluation") as parent:
            mlflow.set_tags(
                {
                    **tracking.code_version(),
                    "run_kind": "test_attempt",
                    "feature": final.FEATURE,
                    "preregistration_hash": doc["hash"],
                    "previous_attempts": ",".join(previous),
                }
            )
            mlflow.log_params(
                {"n_test_animals": 10, "pipelines": len(doc["pipelines"])}
            )
            mlflow.log_artifact(str(final.PREREGISTRATION))

            train = prepare.load_recordings("train", manifest)
            test = prepare.load_recordings("test", manifest)
            print(f"opened the test split: {len(test)} recordings")

            def tables(recs: list, family: str) -> dict:
                cached = all(r.split == "train" for r in recs)
                return final.tables_for(recs, family, cached=cached)

            results = final.evaluate(doc, train, test, tables)

            refit_runs = {}
            for r in results.refits:
                rec = recipes[r.recipe]
                refit_runs[(r.recipe, r.seed)] = final.log_refit(
                    r, rec, final.final_seed(rec, r.seed), tmp
                )
            for p in doc["pipelines"]:
                rec = recipes[p["recipe"]]
                setting = (
                    rec["frozen_setting"]
                    if p["kind"] == "frozen"
                    else doc["provisional_setting"]
                )
                final.log_pipeline(
                    p,
                    rec,
                    refit_runs[(p["recipe"], p["seed"])],
                    results.per_animal[p["name"]],
                    results.events[p["name"]],
                    setting,
                    tmp,
                )

            dev = {
                p["name"]: final.development_table(recipes[p["recipe"]], p["kind"])
                for p in doc["pipelines"]
            }
            side = final.side_by_side(dev, results.per_animal)
            long = pl.concat(
                [
                    df.with_columns(pl.lit(name).alias("pipeline"))
                    for name, df in results.per_animal.items()
                ],
                how="diagonal",
            )
            unet_s = sum(
                r.train_seconds + r.predict_seconds
                for r in results.refits
                if recipes[r.recipe]["family"] == "unet"
            )
            compute = {
                "unet_hours": unet_s / 3600,
                "unet_development_hours": tracking.unet_hours(),
                "total_minutes": (time.perf_counter() - t0) / 60,
                "refits": [
                    {
                        "recipe": r.recipe,
                        "seed": r.seed,
                        "train_seconds": r.train_seconds,
                        "predict_seconds": r.predict_seconds,
                    }
                    for r in results.refits
                ],
            }
            for name, table in {
                "results.parquet": long,
                "development.parquet": side,
                "comparisons.parquet": results.comparisons,
                **{
                    f"seed_spread_{k}.parquet": v
                    for k, v in results.seed_spread.items()
                },
            }.items():
                table.write_parquet(tmp / name)
                mlflow.log_artifact(str(tmp / name))
            (tmp / "compute.json").write_text(json.dumps(compute, indent=1) + "\n")
            mlflow.log_artifact(str(tmp / "compute.json"))
            mlflow.set_tag("complete", "true")

    print_results(side, results.comparisons, results.seed_spread, doc, compute)
    print(f"\nsummary run {parent.info.run_id} ({compute['total_minutes']:.1f} min)")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    run_id = final.completed_run()
    if run_id is None:
        print("no completed test-split evaluation")
        return 0
    doc = json.loads(
        tracking.download_artifact(run_id, "preregistration.json").read_text()
    )
    side = pl.read_parquet(tracking.download_artifact(run_id, "development.parquet"))
    comp = pl.read_parquet(tracking.download_artifact(run_id, "comparisons.parquet"))
    spread = {
        r["name"]: pl.read_parquet(
            tracking.download_artifact(run_id, f"seed_spread_{r['name']}.parquet")
        )
        for r in doc["recipes"]
        if len(r["seeds"]) > 1
    }
    compute = json.loads(tracking.download_artifact(run_id, "compute.json").read_text())
    print_results(side, comp, spread, doc, compute)
    print(f"\nsummary run {run_id} (pre-registration {doc['hash'][:12]})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preregister")
    p.add_argument("--replace", action="store_true")
    p = sub.add_parser("rehearse")
    p.add_argument("--recipe", choices=[r.name for r in config.FINAL_RECIPES])
    sub.add_parser("run")
    sub.add_parser("show")
    args = parser.parse_args(argv)
    return {
        "preregister": cmd_preregister,
        "rehearse": cmd_rehearse,
        "run": cmd_run,
        "show": cmd_show,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
