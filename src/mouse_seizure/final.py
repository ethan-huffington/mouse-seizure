"""The test-split evaluation of the frozen pipelines (008; constitution Principle II).

Every function takes the recordings it works on as an argument. Only
``experiments/final_evaluation.py run`` passes test-split recordings, and only after
``check_preregistration`` and ``completed_run`` pass. The rehearsal refuses them.

The path is the same for the rehearsal and the test run: ``refit`` on a fold's training
animals through the development fold fitters, ``predict`` traces, ``score`` them with a
post-processing setting at the trace's own width.
"""

import dataclasses
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow.tracking import MlflowClient

from mouse_seizure import catboost_model, config, features, tracking, unet, windows
from mouse_seizure.events import PROVISIONAL, PostProcessing, form_events
from mouse_seizure.loao import Fold, FoldFit, folds
from mouse_seizure.scoring import animal_metrics, score_recording, summarise
from mouse_seizure.stage2 import paired_test

FEATURE = "008-test-split-evaluation"
DRIVER = "experiments/final_evaluation.py"
PREREGISTRATION = config.ROOT / "specs" / FEATURE / "preregistration.json"

SETTING_FIELDS = ("onset", "continuation", "smooth_s", "merge_gap_s", "min_duration_s")
BURDEN_COLUMNS = ("burden_error_eph", "abs_burden_error_eph")
"""Never reported on the test split: 8 of 10 files are cropped at 100 seizures
(Principle VI)."""
METRICS = (
    "event_sensitivity",
    "false_alarms_per_hour",
    "event_f1",
    "event_precision",
    "sample_f1",
    "sample_precision",
    "sample_recall",
    "cohen_kappa",
    "auprc",
)
"""Reported per test animal (research R5). Headlines: the first two."""
AUPRC_TOL = 1e-6
"""Logged development AUPRC came from float64 probabilities; traces are stored float32
(feature 005's tolerance)."""

FINAL_SEED_RULE = (
    "CatBoost: random_seed = seed, screening seed as in development. U-Net: fold seed "
    "seed * 1000 + 8, the number of training animals; development folds use 0-7."
)


# --- pipelines and the definition --------------------------------------------------


@dataclass(frozen=True)
class FinalFold:
    """Fit on every training animal; hold out none (research R1)."""

    training_animals: tuple[str, ...]
    held_out: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return "final"


def pipeline_name(recipe: str, kind: str, seed: int) -> str:
    return f"{recipe}/{kind}/seed{seed}"


def pipeline_specs(recipes=config.FINAL_RECIPES) -> list[dict]:
    """The pipeline evaluations of data-model "Pipeline", in a fixed order."""
    out = []
    for r in recipes:
        role = "primary" if r.tuned else "untuned"
        out.append(
            {"recipe": r.name, "kind": "frozen", "seed": r.seeds[0], "role": role}
        )
        if r.tuned:
            out.append(
                {"recipe": r.name, "kind": "provisional", "seed": r.seeds[0]}
                | {"role": "provisional"}
            )
            for s in r.seeds[1:]:
                out.append(
                    {
                        "recipe": r.name,
                        "kind": "frozen",
                        "seed": s,
                        "role": "seed_spread",
                    }
                )
    for p in out:
        p["name"] = pipeline_name(p["recipe"], p["kind"], p["seed"])
    return out


def _primary(family: str, recipes=config.FINAL_RECIPES) -> str:
    return next(r.name for r in recipes if r.family == family and r.tuned)


def _untuned(family: str, recipes=config.FINAL_RECIPES) -> str:
    return next(r.name for r in recipes if r.family == family and not r.tuned)


def comparison_specs(recipes=config.FINAL_RECIPES) -> list[dict]:
    """Research R6. All reporting only."""
    cb, un = _primary("catboost", recipes), _primary("unet", recipes)
    no_auprc = [m for m in METRICS if m != "auprc"]
    out = [
        {
            "comparison": "family",
            "a": pipeline_name(un, "frozen", 0),
            "b": pipeline_name(cb, "frozen", 0),
            "metrics": no_auprc,
        }
    ]
    for fam, chosen in (("catboost", cb), ("unet", un)):
        out.append(
            {
                "comparison": f"model:{fam}",
                "a": pipeline_name(chosen, "frozen", 0),
                "b": pipeline_name(_untuned(fam, recipes), "frozen", 0),
                "metrics": list(METRICS),
            }
        )
    for fam, chosen in (("catboost", cb), ("unet", un)):
        out.append(
            {
                "comparison": f"postprocessing:{fam}",
                "a": pipeline_name(chosen, "frozen", 0),
                "b": pipeline_name(chosen, "provisional", 0),
                "metrics": no_auprc,
            }
        )
    return out


def _typed(value: str) -> object:
    if value == "None":
        return None
    for t in (int, float):
        try:
            return t(value)
        except ValueError:
            pass
    return value


def recipe_record(r: config.FinalRecipe, client: MlflowClient | None = None) -> dict:
    """A recipe as logged: its model params, trace width and frozen setting."""
    client = client or MlflowClient()
    src = client.get_run(r.source_run_id).data.params
    s2 = client.get_run(r.stage2_run_id).data
    if s2.tags.get("source_run_id") != r.source_run_id:
        raise ValueError(
            f"{r.name}: stage-2 run {r.stage2_run_id} was made from "
            f"{s2.tags.get('source_run_id')}, not {r.source_run_id}"
        )
    if r.family == "catboost":
        params = (
            {
                k.removeprefix("catboost."): v
                for k, v in src.items()
                if k.startswith("catboost.")
                and k not in ("catboost.random_seed", "catboost.thread_count")
            }
            if r.tuned
            else {}
        )
        dev_seed = int(src["catboost.random_seed"])
        window_s = float(src["window_s"])
    else:
        params = {
            k.removeprefix("unet_"): v for k, v in src.items() if k.startswith("unet_")
        }
        dev_seed = int(src["seed"])
        window_s = float(src["trace_window_s"])
    frozen = json.loads(
        tracking.download_artifact(r.stage2_run_id, "frozen_setting.json").read_text()
    )
    return {
        "name": r.name,
        "family": r.family,
        "tuned": r.tuned,
        "source_run_id": r.source_run_id,
        "stage2_run_id": r.stage2_run_id,
        "params": dict(sorted(params.items())),
        "development_seed": dev_seed,
        "seeds": list(r.seeds),
        "window_s": window_s,
        "frozen_setting": {f: frozen[f] for f in SETTING_FIELDS},
        "frozen_setting_id": frozen["setting_id"],
    }


def code_hash() -> str:
    files = sorted((config.ROOT / "src" / "mouse_seizure").rglob("*.py"))
    files.append(config.ROOT / DRIVER)
    h = hashlib.sha256()
    for f in files:
        if f.is_file():
            h.update(str(f.relative_to(config.ROOT)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _canonical(obj: object) -> object:
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def definition(manifest: dict, client: MlflowClient | None = None) -> dict:
    """Every frozen choice that decides the test results (data-model "Definition").

    Reads logged development runs and the manifest; reads no test-split recording.
    """
    recordings = manifest["recordings"]
    return _canonical(
        {
            "feature": FEATURE,
            "recipes": [recipe_record(r, client) for r in config.FINAL_RECIPES],
            "pipelines": pipeline_specs(),
            "final_seed_rule": FINAL_SEED_RULE,
            "provisional_setting": dataclasses.asdict(PROVISIONAL),
            "scoring": config.SCORING.as_dict(),
            "signal": config.signal_settings(),
            "features": config.features_settings(),
            "screening": config.SCREENING.as_dict(),
            "catboost_base": config.CATBOOST,
            "cpu_count": os.cpu_count(),
            "cache_key": manifest["cache_key"],
            "training_recordings": sorted(
                r["recording_id"] for r in recordings if r["split"] == "train"
            ),
            "excluded_recordings": sorted(
                r["recording_id"] for r in recordings if r["excluded"]
            ),
            "test_recordings": sorted(
                r["recording_id"] for r in recordings if r["split"] == "test"
            ),
            "code_hash": code_hash(),
            "metrics": list(METRICS),
            "not_reported": list(BURDEN_COLUMNS),
            "comparisons": comparison_specs(),
            "alpha": config.FINAL_ALPHA,
            "experiment": config.FINAL_EXPERIMENT,
            "benchmark": config.FINAL_BENCHMARK,
            "v1_test": config.V1_TEST,
        }
    )


# --- the pre-registration -----------------------------------------------------------


def _digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def with_hash(defn: dict) -> dict:
    body = _canonical({k: v for k, v in defn.items() if k != "hash"})
    return {**body, "hash": _digest(body)}


def verify_hash(doc: dict) -> bool:
    return doc.get("hash") == _digest({k: v for k, v in doc.items() if k != "hash"})


def write_preregistration(path: Path, defn: dict) -> dict:
    doc = with_hash(defn)
    path.write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
    return doc


def differences(a: object, b: object, path: str = "") -> list[str]:
    """Key paths at which two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a or k not in b:
                out.append(p)
            else:
                out += differences(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            d
            for i, (x, y) in enumerate(zip(a, b))
            for d in differences(x, y, f"{path}[{i}]")
        ]
    return [] if a == b else [path or "(root)"]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=False
    )


def check_preregistration(
    path: Path, live: dict, git: Callable[..., subprocess.CompletedProcess] = _git
) -> list[str]:
    """Problems that forbid the run; empty when the file is committed, unchanged since
    the commit, its hash verifies and it equals the live definition (research R2)."""
    if not path.is_file():
        return [f"{path.name} does not exist: run `final_evaluation.py preregister`"]
    rel = str(path.relative_to(config.ROOT))
    problems = []
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        problems.append(f"{rel} is not committed")
    elif git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        problems.append(f"{rel} has changed since the last commit")
    doc = json.loads(path.read_text())
    if not verify_hash(doc):
        problems.append(f"{rel}: its hash does not verify")
    diff = differences({k: v for k, v in doc.items() if k != "hash"}, live)
    if diff:
        problems.append(
            "the live definition differs from the pre-registration at: "
            + ", ".join(diff)
        )
    return problems


def attempts(experiment: str = config.FINAL_EXPERIMENT) -> list:
    """Every test-split attempt run, oldest first (call ``open_experiment`` first)."""
    exp = MlflowClient().get_experiment_by_name(experiment)
    if exp is None:
        return []
    runs = MlflowClient().search_runs(
        [exp.experiment_id], filter_string="tags.run_kind = 'test_attempt'"
    )
    return sorted(runs, key=lambda r: r.info.start_time)


def completed_run(experiment: str = config.FINAL_EXPERIMENT) -> str | None:
    done = [r for r in attempts(experiment) if r.data.tags.get("complete") == "true"]
    return done[0].info.run_id if done else None


# --- refit, predict, score ----------------------------------------------------------


def uncached_feature_table(rec) -> pl.DataFrame:
    """The feature table built as ``features.feature_table`` builds it, without the
    training-only cache (test recordings are never cached)."""
    signal = np.asarray(rec.signal)
    w = windows.build_window_table(
        signal, np.asarray(rec.mask), rec.recording_id, rec.animal_id
    )
    return features.build_feature_table(w, signal)


def tables_for(recordings: list, family: str, *, cached: bool = True) -> dict:
    """Per-row tables of the family: feature tables for CatBoost, bin tables for the U-Net."""
    if family == "unet":
        return {r.recording_id: unet.bin_table(r) for r in recordings}
    if cached:
        return {r.recording_id: features.feature_table(r)[0] for r in recordings}
    return {r.recording_id: uncached_feature_table(r) for r in recordings}


def unet_params(params: dict) -> config.UNetParams:
    kwargs = {}
    for f in dataclasses.fields(config.UNetParams):
        raw = params[f.name]
        if f.name == "widths":
            kwargs[f.name] = tuple(int(w) for w in raw.split(","))
        elif isinstance(f.default, int):
            kwargs[f.name] = int(raw)
        else:
            kwargs[f.name] = float(raw)
    return config.UNetParams(**kwargs)


def catboost_params(params: dict, seed: int) -> dict:
    """The development overlay (none for the untuned model) with the seed set."""
    return {**{k: _typed(v) for k, v in params.items()}, "random_seed": seed}


def refit(
    recipe: dict, seed: int, recordings: list, tables: dict, fold: Fold | FinalFold
) -> FoldFit:
    """Fit one recipe on ``fold``'s training animals through the development fitter.

    ``recordings`` may include the recordings to predict later (the U-Net looks signals
    up by ID); only the training animals' tables reach the fitter.
    """
    usable = [r for r in recordings if not r.excluded and r.split == "train"]
    training = {
        a: [tables[r.recording_id] for r in usable if r.animal_id == a]
        for a in fold.training_animals
    }
    t0 = time.perf_counter()
    if recipe["family"] == "catboost":
        fit = catboost_model.make_fit_fold(catboost_params(recipe["params"], seed))(
            fold, training
        )
    else:
        fit = unet.make_fit_fold(
            recordings, seed=seed, params=unet_params(recipe["params"])
        )(fold, training)
    fit.metrics.setdefault("train_seconds", time.perf_counter() - t0)
    return fit


def predict(fit: FoldFit, recordings: list, tables: dict) -> dict[str, pl.DataFrame]:
    """A float32 trace per recording, as development stores them."""
    out = {}
    for rec in recordings:
        table = tables[rec.recording_id]
        p = fit.predict(table)
        out[rec.recording_id] = pl.DataFrame(
            {
                "recording_id": table["recording_id"],
                "animal_id": table["animal_id"],
                "start_s": table["start_s"],
                "probability": pl.Series(p, dtype=pl.Float32),
                "label": table["label"],
            }
        )
    return out


def setting_of(d: dict) -> PostProcessing:
    return PostProcessing(**{f: float(d[f]) for f in SETTING_FIELDS})


def score(
    traces: dict[str, pl.DataFrame],
    recordings: list,
    setting: PostProcessing,
    window_s: float,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-animal metrics and the predicted events, from stored traces."""
    rows, event_parts = [], []
    for animal in sorted({r.animal_id for r in recordings}):
        counts, labels, probs = [], [], []
        for rec in (r for r in recordings if r.animal_id == animal):
            t = traces[rec.recording_id]
            p = t["probability"].to_numpy()
            pred = form_events(
                t["start_s"].to_numpy(), p, rec.duration_s, setting, window_s
            )
            counts.append(score_recording(rec.events, pred, rec.duration_s))
            labels.append(t["label"].to_numpy())
            probs.append(p)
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
        m = animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))
        rows.append({"evaluation_animal": animal, **m})
    return pl.DataFrame(rows), pl.concat(event_parts)


def test_metrics(per_animal: pl.DataFrame) -> pl.DataFrame:
    """The per-animal table without burden (research R5)."""
    return per_animal.drop([c for c in BURDEN_COLUMNS if c in per_animal.columns])


# --- comparisons and spread ---------------------------------------------------------


def compare(
    name: str,
    a_label: str,
    a: pl.DataFrame,
    b_label: str,
    b: pl.DataFrame,
    metrics: list[str],
    alpha: float = config.FINAL_ALPHA,
) -> pl.DataFrame:
    """Paired signed-rank rows; animals with an undefined value on either side are
    dropped and named. Reporting only (FR-014)."""
    rows = []
    for metric in metrics:
        va = dict(zip(a["evaluation_animal"], a[metric], strict=True))
        vb = dict(zip(b["evaluation_animal"], b[metric], strict=True))
        if set(va) != set(vb):
            raise ValueError(f"{name}: the two sides cover different animals")

        def bad(v) -> bool:
            return v is None or math.isnan(v)

        dropped = sorted(k for k in va if bad(va[k]) or bad(vb[k]))
        kept = sorted(k for k in va if k not in dropped)
        if len(kept) >= 2:
            t = paired_test({k: va[k] for k in kept}, {k: vb[k] for k in kept})
            computable = True
        else:
            t = {"mean_a": math.nan, "mean_b": math.nan, "mean_diff": math.nan}
            t |= {"n_nonzero": 0, "statistic": math.nan, "p": math.nan}
            computable = False
        rows.append(
            {
                "comparison": name,
                "metric": metric,
                "a": a_label,
                "b": b_label,
                "n": len(kept),
                "dropped": ",".join(dropped),
                **t,
                "computable": computable,
                "noise": not (computable and t["p"] < alpha),
                "reporting_only": True,
            }
        )
    return pl.DataFrame(rows)


def seed_spread(by_seed: dict[int, pl.DataFrame], metrics=METRICS) -> pl.DataFrame:
    """Per animal and metric: each seed's value, range and SD; animal ``all`` holds the
    seed means and their SD (research R7)."""
    seeds = sorted(by_seed)
    rows = []
    animals = by_seed[seeds[0]]["evaluation_animal"].to_list()
    for metric in metrics:
        per = {
            s: dict(zip(by_seed[s]["evaluation_animal"], by_seed[s][metric]))
            for s in seeds
        }
        groups = [(a, [per[s][a] for s in seeds]) for a in animals]
        means = []
        for s in seeds:
            v = np.array([per[s][a] for a in animals], dtype=np.float64)
            means.append(float(np.nanmean(v)) if np.isfinite(v).any() else math.nan)
        groups.append(("all", means))
        for animal, values in groups:
            v = np.array(values, dtype=np.float64)
            ok = v[np.isfinite(v)]
            rows.append(
                {
                    "evaluation_animal": animal,
                    "metric": metric,
                    **{f"seed{s}": float(x) for s, x in zip(seeds, v)},
                    "range": float(ok.max() - ok.min()) if len(ok) else math.nan,
                    "sd": float(ok.std(ddof=1)) if len(ok) > 1 else math.nan,
                }
            )
    return pl.DataFrame(rows)


def development_table(recipe: dict, kind: str) -> pl.DataFrame:
    """The development per-animal results of a pipeline: nested stage 2 for the frozen
    setting, the source LOAO run for the provisional one (selected maxima)."""
    run = recipe["stage2_run_id"] if kind == "frozen" else recipe["source_run_id"]
    return pl.read_parquet(
        tracking.download_artifact(run, "per_animal_metrics.parquet")
    )


def side_by_side(
    dev: dict[str, pl.DataFrame], test: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """Mean ± SD (n) per pipeline and metric, development beside test; no test between
    them (different animals)."""
    rows = []
    for name, table in test.items():
        d = {r["metric"]: r for r in summarise(dev[name]).iter_rows(named=True)}
        t = {r["metric"]: r for r in summarise(table).iter_rows(named=True)}
        for metric in METRICS:
            rows.append(
                {
                    "pipeline": name,
                    "metric": metric,
                    "development_mean": d[metric]["mean"],
                    "development_sd": d[metric]["sd"],
                    "development_n": d[metric]["n"],
                    "test_mean": t[metric]["mean"],
                    "test_sd": t[metric]["sd"],
                    "test_n": t[metric]["n"],
                }
            )
    return pl.DataFrame(rows)


# --- the evaluation -----------------------------------------------------------------


@dataclass
class Refit:
    recipe: str
    seed: int
    fit: FoldFit
    traces: dict[str, pl.DataFrame]
    train_seconds: float
    predict_seconds: float


@dataclass
class Results:
    refits: list[Refit] = field(default_factory=list)
    per_animal: dict[str, pl.DataFrame] = field(default_factory=dict)
    events: dict[str, pl.DataFrame] = field(default_factory=dict)
    comparisons: pl.DataFrame | None = None
    seed_spread: dict[str, pl.DataFrame] = field(default_factory=dict)


def evaluate(
    defn: dict,
    train: list,
    test: list,
    tables: Callable[[list, str], dict],
    refit_fn: Callable[..., FoldFit] = refit,
    progress: Callable[[str], None] = print,
) -> Results:
    """Refit every recipe and seed on all training animals, predict the test
    recordings, score every pipeline, compare (the core of ``run``; no MLflow).

    ``tables(recordings, family)`` returns per-row tables.
    """
    if any(r.split != "train" for r in train) or any(r.split != "test" for r in test):
        raise ValueError("train and test recordings are mixed up")
    usable = [r for r in train if not r.excluded]
    fold = FinalFold(tuple(sorted({r.animal_id for r in usable})))
    recipes = {r["name"]: r for r in defn["recipes"]}
    out = Results()

    for name, recipe in recipes.items():
        t = {**tables(usable, recipe["family"]), **tables(test, recipe["family"])}
        for seed in recipe["seeds"]:
            progress(
                f"refit {name} seed {seed} on {len(fold.training_animals)} animals"
            )
            fit = refit_fn(recipe, seed, usable + test, t, fold)
            t0 = time.perf_counter()
            traces = predict(fit, test, t)
            out.refits.append(
                Refit(
                    name,
                    seed,
                    fit,
                    traces,
                    float(fit.metrics.get("train_seconds", math.nan)),
                    time.perf_counter() - t0,
                )
            )

    by_key = {(r.recipe, r.seed): r for r in out.refits}
    for p in defn["pipelines"]:
        recipe = recipes[p["recipe"]]
        setting = (
            setting_of(recipe["frozen_setting"])
            if p["kind"] == "frozen"
            else setting_of(defn["provisional_setting"])
        )
        per, ev = score(
            by_key[(p["recipe"], p["seed"])].traces, test, setting, recipe["window_s"]
        )
        out.per_animal[p["name"]] = test_metrics(per)
        out.events[p["name"]] = ev

    out.comparisons = pl.concat(
        [
            compare(
                c["comparison"],
                c["a"],
                out.per_animal[c["a"]],
                c["b"],
                out.per_animal[c["b"]],
                c["metrics"],
                defn["alpha"],
            )
            for c in defn["comparisons"]
        ]
    )
    for name, recipe in recipes.items():
        if len(recipe["seeds"]) > 1:
            out.seed_spread[name] = seed_spread(
                {
                    s: out.per_animal[pipeline_name(name, "frozen", s)]
                    for s in recipe["seeds"]
                }
            )
    return out


# --- the rehearsal ------------------------------------------------------------------


def _fold_artifact(source_run_id: str, animal: str, path: str) -> pl.DataFrame:
    client = MlflowClient()
    parent = client.get_run(source_run_id)
    child = client.search_runs(
        [parent.info.experiment_id],
        filter_string=(
            f"tags.mlflow.parentRunId = '{source_run_id}' "
            f"and tags.evaluation_animal = '{animal}'"
        ),
    )
    if len(child) != 1:
        raise ValueError(f"run {source_run_id}: no single child for {animal}")
    return pl.read_parquet(tracking.download_artifact(child[0].info.run_id, path))


def _row_mismatches(got: pl.DataFrame, logged: pl.DataFrame) -> list[str]:
    a, b = got.row(0, named=True), logged.row(0, named=True)
    bad = []
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if isinstance(x, str) or isinstance(y, str):
            same = x == y
        elif x is None or y is None:
            same = x is None and y is None
        elif math.isnan(float(x)) or math.isnan(float(y)):
            same = math.isnan(float(x)) and math.isnan(float(y))
        elif k == "auprc":
            same = abs(float(x) - float(y)) <= AUPRC_TOL
        else:
            same = float(x) == float(y)
        if not same:
            bad.append(f"{k}: {x!r} vs logged {y!r}")
    return bad


def rehearse(
    recipe: dict, recordings: list, fold_name: str = config.FINAL_REHEARSAL_FOLD
) -> dict:
    """The test path on one training fold; must reproduce development (research R4)."""
    if any(r.split != "train" for r in recordings):
        raise ValueError("the rehearsal reads training recordings only")
    usable = [r for r in recordings if not r.excluded]
    fold = next(f for f in folds([r.animal_id for r in usable]) if f.name == fold_name)
    evaluation = [r for r in usable if r.animal_id == fold_name]
    training = [r for r in usable if r.animal_id != fold_name]

    tables = tables_for(training, recipe["family"])
    eval_tables = tables_for(evaluation, recipe["family"], cached=False)
    table_problems = []
    if recipe["family"] == "catboost":
        for rid, t in eval_tables.items():
            if not t.equals(
                tables_for(
                    [r for r in evaluation if r.recording_id == rid], "catboost"
                )[rid]
            ):
                table_problems.append(
                    f"{rid}: uncached feature table differs from the cache"
                )
    tables |= eval_tables

    t0 = time.perf_counter()
    fit = refit(recipe, recipe["development_seed"], usable, tables, fold)
    train_s = time.perf_counter() - t0
    traces = predict(fit, evaluation, tables)

    logged = _fold_artifact(recipe["source_run_id"], fold_name, "trace.parquet")
    trace_problems = []
    for rid, t in traces.items():
        old = logged.filter(pl.col("recording_id") == rid).sort("start_s")
        same = t["start_s"].equals(old["start_s"]) and np.array_equal(
            t["probability"].to_numpy(), old["probability"].to_numpy()
        )
        if not same:
            diff = float(
                np.max(
                    np.abs(t["probability"].to_numpy() - old["probability"].to_numpy())
                )
                if t.height == old.height
                else math.inf
            )
            trace_problems.append(f"{rid}: trace differs (max |diff| {diff:.3g})")

    choices = pl.read_parquet(
        tracking.download_artifact(recipe["stage2_run_id"], "fold_choices.parquet")
    ).filter(pl.col("evaluation_animal") == fold_name)
    nested, _ = score(
        traces, evaluation, setting_of(choices.row(0, named=True)), recipe["window_s"]
    )
    prov, _ = score(traces, evaluation, PROVISIONAL, recipe["window_s"])
    nested_logged = development_table(recipe, "frozen").filter(
        pl.col("evaluation_animal") == fold_name
    )
    prov_logged = development_table(recipe, "provisional").filter(
        pl.col("evaluation_animal") == fold_name
    )
    result = {
        "recipe": recipe["name"],
        "fold": fold_name,
        "table_problems": table_problems,
        "trace_problems": trace_problems,
        "nested_mismatches": _row_mismatches(nested, nested_logged),
        "provisional_mismatches": _row_mismatches(prov, prov_logged),
        "train_seconds": train_s,
    }
    result["passed"] = not any(
        result[k]
        for k in (
            "table_problems",
            "trace_problems",
            "nested_mismatches",
            "provisional_mismatches",
        )
    )
    return result


# --- the run record -----------------------------------------------------------------


def log_refit(r: Refit, recipe: dict, final_seed: int, tmp: Path) -> str:
    """One child run per refit model, with its model file and test traces."""
    with mlflow.start_run(
        run_name=f"refit-{r.recipe}-seed{r.seed}", nested=True
    ) as run:
        mlflow.set_tags(
            {"run_kind": "test_refit", "recipe": r.recipe, "feature": FEATURE}
        )
        mlflow.log_params(
            {
                **{f"param.{k}": v for k, v in recipe["params"].items()},
                "seed": r.seed,
                "final_seed": final_seed,
                **r.fit.params,
            }
        )
        mlflow.log_metrics(
            {"train_seconds": r.train_seconds, "predict_seconds": r.predict_seconds}
        )
        d = tmp / f"{r.recipe}-{r.seed}"
        d.mkdir()
        if recipe["family"] == "catboost":
            r.fit.model.save_model(str(d / "model.cbm"))
            mlflow.log_artifact(str(d / "model.cbm"))
        else:
            import torch

            torch.save(r.fit.model.state_dict(), d / "model.pt")
            mlflow.log_artifact(str(d / "model.pt"))
        pl.concat(list(r.traces.values())).write_parquet(d / "trace.parquet")
        mlflow.log_artifact(str(d / "trace.parquet"))
        for name, table in r.fit.artifacts.items():
            table.write_parquet(d / f"{name}.parquet")
            mlflow.log_artifact(str(d / f"{name}.parquet"))
        return run.info.run_id


def log_pipeline(
    spec: dict,
    recipe: dict,
    refit_run: str,
    per: pl.DataFrame,
    ev: pl.DataFrame,
    setting: dict,
    tmp: Path,
) -> str:
    with mlflow.start_run(run_name=spec["name"], nested=True) as run:
        mlflow.set_tags(
            {
                "run_kind": "test_pipeline",
                "role": spec["role"],
                "recipe": spec["recipe"],
                "refit_run_id": refit_run,
                "setting_source": (
                    f"frozen:{recipe['stage2_run_id']}"
                    if spec["kind"] == "frozen"
                    else "provisional"
                ),
                "feature": FEATURE,
            }
        )
        mlflow.log_params(
            {
                **{f"setting.{k}": v for k, v in setting.items()},
                "window_s": recipe["window_s"],
                "seed": spec["seed"],
            }
        )
        metrics = {}
        for row in summarise(per).iter_rows(named=True):
            if row["metric"] in METRICS:
                for k in ("mean", "sd"):
                    if row[k] is not None and math.isfinite(row[k]):
                        metrics[f"{row['metric']}_{k}"] = row[k]
        mlflow.log_metrics(metrics)
        d = tmp / spec["name"].replace("/", "_")
        d.mkdir()
        per.write_parquet(d / "per_animal_metrics.parquet")
        ev.write_parquet(d / "events.parquet")
        mlflow.log_artifact(str(d / "per_animal_metrics.parquet"))
        mlflow.log_artifact(str(d / "events.parquet"))
        return run.info.run_id


def final_seed(recipe: dict, seed: int, n_animals: int = 8) -> int:
    return seed if recipe["family"] == "catboost" else seed * 1000 + n_animals
