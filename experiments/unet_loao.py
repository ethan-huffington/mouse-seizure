"""One seeded 8-fold LOAO run of the U-Net, logged to MLflow (005 US1, US3; contracts/cli.md).

    caffeinate -s uv run python experiments/unet_loao.py [--seed N] [--force]
    uv run python experiments/unet_loao.py --seed 0 --folds train_M1 --compare-to RUN

Uses training-split recordings only. A finished run with the same settings is reused
unless ``--force``. ``--folds`` trains only the named folds (the others predict zeros),
logs nothing, and with ``--compare-to`` checks the trained folds' traces against that
run's (SC-003).
"""

import argparse
import sys
import time

import numpy as np
import polars as pl

from mouse_seizure import config, loao, prepare, tracking, unet

FEATURE = "005-unet-loao-baseline"


def compare_traces(result: loao.CVResult, animals: list[str], run_id: str) -> bool:
    logged = tracking.load_traces(run_id)
    ok = True
    for animal in animals:
        new = result.traces[animal].sort("recording_id", "start_s")
        old = logged.filter(pl.col("animal_id") == animal)
        same = new.equals(old)
        diff = (
            float(
                np.abs(
                    new["probability"].to_numpy() - old["probability"].to_numpy()
                ).max()
            )
            if new.height == old.height
            else float("nan")
        )
        ok &= same
        print(
            f"  {animal}: {'identical' if same else f'DIFFERS (max |Δp| {diff:.3g})'}"
        )
    print(f"SC-003 {'PASS' if ok else 'FAIL'}: traces against run {run_id[:8]}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", help="comma-separated evaluation animals to train")
    ap.add_argument("--compare-to", help="parent run whose traces --folds must match")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    settings = unet.run_settings(manifest, args.seed)
    tracking.open_experiment(config.UNET_EXPERIMENT)
    if not args.folds and not args.force:
        done = tracking.find_cv_run(config.UNET_EXPERIMENT, settings["settings_hash"])
        if done:
            print(f"already done: run {done} has these settings (use --force to rerun)")
            return 0

    recordings = prepare.load_recordings("train", manifest)
    usable = [r for r in recordings if not r.excluded]
    tables = {r.recording_id: unet.bin_table(r) for r in usable}
    device = unet.pick_device()
    fit_fold = unet.make_fit_fold(usable, seed=args.seed, device=device)
    chosen = set(args.folds.split(",")) if args.folds else None
    print(
        f"seed {args.seed}, device {device.type}, {len(usable)} recordings, "
        f"{sum(t.height for t in tables.values()):,} bins "
        f"({time.perf_counter() - t0:.0f} s)",
        flush=True,
    )

    def logged_fit(fold: loao.Fold, training_tables: dict) -> loao.FoldFit:
        if chosen is not None and fold.evaluation_animal not in chosen:
            return loao.FoldFit(predict=lambda table: np.zeros(table.height))
        t = time.perf_counter()
        fit = fit_fold(fold, training_tables)
        print(
            f"  {fold.evaluation_animal}: trained in {(time.perf_counter() - t) / 60:.1f}"
            f" min, final loss {fit.metrics['final_loss']:.4f}",
            flush=True,
        )
        return fit

    try:
        result = loao.run(recordings, tables, logged_fit, window_s=config.TRACE_BIN_S)
    except FloatingPointError as e:
        print(f"training diverged: {e}")
        return 1

    if chosen is not None:
        print(f"partial run ({', '.join(sorted(chosen))}); not logged")
        if args.compare_to:
            return 0 if compare_traces(result, sorted(chosen), args.compare_to) else 1
        return 0

    unet.print_folds(result)
    with pl.Config(tbl_rows=-1, float_precision=4):
        print(result.summary)
    if result.excluded:
        print(f"excluded: {', '.join(result.excluded)}")

    wall = (time.perf_counter() - t0) / 60
    n_params = next(iter(result.fold_metrics.values()))["n_parameters"]
    run_id = tracking.log_cv(
        result,
        {**settings, "device": device.type, "n_parameters": int(n_params)},
        feature=FEATURE,
        extra_metrics={"wall_minutes": wall},
    )
    print(f"\nparent run {run_id}  ({wall:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
