"""Paired comparisons of the U-Net with CatBoost and between seeds (005 US2, US3).

    uv run python experiments/unet_compare.py [--seed0 RUN] [--seed1 RUN]

Reads logged per-animal metrics only; nothing is retrained. Defaults: the earliest
finished U-Net runs with seed 0 and seed 1. Logs one comparison run to `unet-loao`.
"""

import argparse
import sys

import polars as pl
from mlflow import MlflowClient

from mouse_seizure import config, tracking, unet

FEATURE = "005-unet-loao-baseline"
CATBOOST_UNTUNED = "b2ed33ac18634e498775ec43d2f7f880"
CATBOOST_C26 = "5620feb8bdf040a9bf4deaf5ef61b02a"
METRICS = (
    "event_sensitivity",
    "false_alarms_per_hour",
    "event_f1",
    "sample_f1",
    "sample_precision",
    "sample_recall",
    "burden_error_eph",
    "abs_burden_error_eph",
    "cohen_kappa",
)
"""FR-010. AUPRC is excluded: bins and windows are not comparable (FR-012)."""


def unet_run(seed: int) -> str | None:
    exp = MlflowClient().get_experiment_by_name(config.UNET_EXPERIMENT)
    if exp is None:
        return None
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string=(
            "tags.run_kind = 'cv_parent' and attributes.status = 'FINISHED' "
            f"and params.seed = '{seed}'"
        ),
        order_by=["attributes.start_time ASC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def print_block(title: str, table: pl.DataFrame, labels: tuple[str, str]) -> None:
    print(f"\n{title}")
    print(
        f"  {'metric':<22} {labels[0]:>9} {labels[1]:>9} {'diff':>8} {'p':>6}"
        f"  {'max |animal diff|':>17}"
    )
    for r in table.iter_rows(named=True):
        noise = "  inside the noise" if r["p"] >= 0.05 else ""
        print(
            f"  {r['metric']:<22} {r['mean_a']:>9.3f} {r['mean_b']:>9.3f}"
            f" {r['mean_diff']:>+8.3f} {r['p']:>6.3f}  {r['max_abs_animal_diff']:>17.3f}"
            f"{noise}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed0")
    ap.add_argument("--seed1")
    args = ap.parse_args()

    tracking.open_experiment(config.UNET_EXPERIMENT)
    seed0 = args.seed0 or unet_run(0)
    seed1 = args.seed1 or unet_run(1)
    if seed0 is None:
        print("no finished seed-0 U-Net run; run experiments/unet_loao.py first")
        return 1

    u0 = tracking.load_per_animal(seed0)
    pairs = [
        ("unet_vs_catboost_untuned", seed0, CATBOOST_UNTUNED, ("U-Net", "CB 002")),
        ("unet_vs_catboost_c26", seed0, CATBOOST_C26, ("U-Net", "CB c26")),
    ]
    if seed1:
        pairs.append(("seed1_vs_seed0", seed1, seed0, ("seed 1", "seed 0")))
    else:
        print("no seed-1 run yet: CatBoost comparisons only")

    parts = []
    for name, run_a, run_b, labels in pairs:
        a = u0 if run_a == seed0 else tracking.load_per_animal(run_a)
        b = u0 if run_b == seed0 else tracking.load_per_animal(run_b)
        table = unet.compare_per_animal(a, b, METRICS)
        print_block(
            f"{name}  ({run_a[:8]} vs {run_b[:8]}, n = {a.height})", table, labels
        )
        parts.append(
            table.with_columns(
                comparison=pl.lit(name), run_a=pl.lit(run_a), run_b=pl.lit(run_b)
            )
        )
    comparisons = pl.concat(parts).select(
        "comparison", "metric", "mean_a", "mean_b", "mean_diff", "n_nonzero",
        "statistic", "p", "max_abs_animal_diff", "run_a", "run_b",
    )  # fmt: skip

    print("\nU-Net AUPRC on 0.1 s bins (diagnostic only, FR-012)")
    for r in u0.sort("evaluation_animal").iter_rows(named=True):
        flag = "" if r["auprc"] > r["prevalence"] else "  <- not above prevalence"
        print(
            f"  {r['evaluation_animal']:<10} {r['auprc']:.3f} vs prevalence "
            f"{r['prevalence']:.4f}{flag}"
        )

    metrics = {}
    for r in comparisons.iter_rows(named=True):
        metrics[f"{r['comparison']}__{r['metric']}__diff"] = r["mean_diff"]
        metrics[f"{r['comparison']}__{r['metric']}__p"] = r["p"]
    run_id = tracking.log_table_run(
        "compare",
        {"comparisons": comparisons},
        params={
            "unet_seed0_run": seed0,
            "unet_seed1_run": seed1 or "none",
            "catboost_untuned_run": CATBOOST_UNTUNED,
            "catboost_c26_run": CATBOOST_C26,
            "metrics": ",".join(METRICS),
        },
        metrics=metrics,
        tags={"run_kind": "comparison", "feature": FEATURE},
    )
    print(f"\ncomparison run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
