"""The final write-up pages (feature 009): generated blocks, figures and page checks.

Every block that holds a computed number is built here from logged runs and written
between ``<!-- block:NAME -->`` and ``<!-- /block:NAME -->`` markers. The
loaders only read; the one computation that is not a read re-forms events from logged
traces for the two excerpt figures, with the project's own event formation.
"""

import html as htmllib
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from mouse_seizure import config, final, prepare, tracking
from mouse_seizure.events import (
    PROVISIONAL,
    events_from_grid,
    grid_to_events,
    hysteresis,
    smooth,
    trace_on_grid,
)
from mouse_seizure.scoring import METRIC_JOBS, false_alarm_events

DOCS = config.ROOT / "docs"
PAGES = ("index", "pipeline", "results", "metrics", "search-strategy")
FIGURES = DOCS / "figures"
"""Standalone SVG files for the README; tracked, unlike the pages."""
NAV = (
    ("index", "Overview"),
    ("pipeline", "Pipeline"),
    ("results", "Results"),
    ("metrics", "Metrics"),
    ("search-strategy", "Search strategy"),
)
ALPHA = config.FINAL_ALPHA
SPAN_S = 60.0
FORBIDDEN = re.compile(r"\b(trials?|epochs?)\b", re.IGNORECASE)
TEST_BLOCKS = (
    "headline",
    "fig-per-animal",
    "side-by-side",
    "fig-dev-test",
    "comparisons-test",
    "seed-spread",
    "fig-test-excerpt",
)
"""Blocks with test-split numbers: burden must never appear in them."""

LABEL = {
    "event_sensitivity": "event sensitivity",
    "false_alarms_per_hour": "false alarms / h",
    "event_f1": "event F1",
    "event_precision": "event precision",
    "sample_f1": "sample F1",
    "sample_precision": "sample precision",
    "sample_recall": "sample recall",
    "cohen_kappa": "Cohen's κ",
    "auprc": "AUPRC",
    "burden_error_eph": "burden error",
    "abs_burden_error_eph": "|burden error|",
}
JOB = {
    "event_sensitivity": "headline",
    "false_alarms_per_hour": "headline",
    "event_f1": "stage-2 ranking",
    "event_precision": "diagnostic",
    "sample_f1": "benchmark",
    "sample_precision": "benchmark",
    "sample_recall": "benchmark",
    "cohen_kappa": "agreement, 1 annotator",
    "auprc": "diagnostic, within family",
    "burden_error_eph": "lab deliverable",
    "abs_burden_error_eph": "lab deliverable",
}
assert set(JOB) == set(METRIC_JOBS)
DIGITS = {"false_alarms_per_hour": 1, "burden_error_eph": 1, "abs_burden_error_eph": 1}
FAMILY = {"unet": "U-Net", "catboost": "CatBoost"}
COLOUR = {"unet": "var(--signal)", "catboost": "var(--ember)"}
MONO = "IBM Plex Mono, monospace"
DISPLAY = "Archivo, sans-serif"


# --- markers -------------------------------------------------------------------------


def _block_re(name: str) -> re.Pattern:
    return re.compile(
        rf"(<!-- block:{re.escape(name)} -->\n)(.*?)(\n[ \t]*<!-- /block:{re.escape(name)} -->)",
        re.DOTALL,
    )


def block_names(html: str) -> list[str]:
    """Block names in page order; every opened marker must be closed, in order."""
    opened = re.findall(r"<!-- block:([\w-]+) -->", html)
    closed = re.findall(r"<!-- /block:([\w-]+) -->", html)
    if opened != closed:
        raise ValueError(f"unbalanced block markers: {opened} vs {closed}")
    return opened


def block_content(html: str, name: str) -> str:
    m = list(_block_re(name).finditer(html))
    if len(m) != 1:
        raise KeyError(f"block {name!r} found {len(m)} times")
    return m[0].group(2)


def replace_block(html: str, name: str, content: str) -> str:
    """``html`` with exactly the text between ``name``'s markers replaced."""
    matches = list(_block_re(name).finditer(html))
    if len(matches) != 1:
        raise KeyError(f"block {name!r} found {len(matches)} times")
    m = matches[0]
    return html[: m.start(2)] + content + html[m.end(2) :]


# --- formatting ----------------------------------------------------------------------


def fmt(x: float, digits: int) -> str:
    """Fixed decimals; NaN prints as an en dash; no negative zero."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:.{digits}f}"
    if s.startswith("-"):
        s = s[1:] if float(s) == 0 else "−" + s[1:]
    return s


def signed(x: float, digits: int) -> str:
    s = fmt(x, digits)
    return s if s.startswith("−") or s == "–" else f"+{s}"


def digits(metric: str) -> int:
    return DIGITS.get(metric, 3)


def pm(mean: float, sd: float, metric: str) -> str:
    d = digits(metric)
    return f"{fmt(mean, d)} ± {fmt(sd, d)}"


def p_text(p: float, alpha: float = ALPHA) -> str:
    """``p = 0.002``; p ≥ α adds an inside-the-noise tag."""
    s = "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"
    if p >= alpha:
        s += ' <span class="noise">inside the noise</span>'
    return s


def esc(s: str) -> str:
    return htmllib.escape(s, quote=True)


def short(run_id: str) -> str:
    return f"<code>{run_id[:8]}…</code>"


def code(run_id: str) -> str:
    return f"<code>{run_id}</code>"


def pipe_label(name: str) -> str:
    """``unet-c27/frozen/seed1`` → ``U-Net c27 · frozen · seed 1``."""
    recipe, kind, seed = name.split("/")
    family, model = recipe.split("-", 1)
    out = f"{FAMILY[family]} {model} · {kind}"
    return out if seed == "seed0" else f"{out} · seed {seed.removeprefix('seed')}"


# --- excerpt rules -------------------------------------------------------


def lower_median_animal(values: dict[str, float]) -> str:
    """The animal at sorted position ⌈n/2⌉ (1-based); ties broken by animal ID."""
    ranked = sorted(values, key=lambda a: (values[a], a))
    return ranked[math.ceil(len(ranked) / 2) - 1]


def _overlaps(events: np.ndarray, a: float, b: float) -> bool:
    ev = np.asarray(events).reshape(-1, 2)
    return bool(np.any((ev[:, 0] < b) & (ev[:, 1] > a)))


def _spans(duration_s: float):
    k = 0
    while (k + 1) * SPAN_S <= duration_s:
        yield k * SPAN_S, (k + 1) * SPAN_S
        k += 1


def split_excerpt_start(
    ref_events: np.ndarray, false_alarms: np.ndarray, duration_s: float
) -> float:
    """First whole-minute span with an annotated event and a false alarm."""
    for a, b in _spans(duration_s):
        if _overlaps(ref_events, a, b) and _overlaps(false_alarms, a, b):
            return a
    raise ValueError("no span holds both an annotated event and a false alarm")


def formation_excerpt_start(
    ref_events: np.ndarray,
    n_provisional: Callable[[float, float], int],
    n_frozen: Callable[[float, float], int],
    duration_s: float,
) -> float:
    """First whole-minute span with an annotated event where the provisional and frozen
    settings give different numbers of events."""
    for a, b in _spans(duration_s):
        if _overlaps(ref_events, a, b) and n_provisional(a, b) != n_frozen(a, b):
            return a
    raise ValueError("no span where the provisional and frozen settings differ")


def envelope(signal: np.ndarray, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column min and max over ``n_cols`` near-equal splits."""
    parts = np.array_split(np.asarray(signal, dtype=float), n_cols)
    return np.array([p.min() for p in parts]), np.array([p.max() for p in parts])


def count_in(events: np.ndarray) -> Callable[[float, float], int]:
    ev = np.asarray(events).reshape(-1, 2)
    return lambda a, b: int(np.sum((ev[:, 0] < b) & (ev[:, 1] > a)))


# --- page checks -----------------------------------------------------


def _visible_text(html: str) -> str:
    html = re.sub(r"<!--.*?-->", " ", html, flags=re.DOTALL)
    html = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.DOTALL)
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", html))


def _local_targets(html: str) -> list[str]:
    out = []
    for target in re.findall(r'(?:href|src)="([^"]+)"', html):
        if re.match(r"^(https?:|mailto:)", target) or target == "#":
            continue
        out.append(target)
    return out


def linked_repo_files(docs: Path, root: Path) -> set[Path]:
    """Repository files outside ``docs/`` that the pages link to (repo-relative)."""
    out = set()
    for name in PAGES:
        page = docs / f"{name}.html"
        for target in _local_targets(page.read_text()):
            path = target.split("#")[0]
            if not path:
                continue
            resolved = (page.parent / path).resolve()
            if resolved.is_file() and docs.resolve() not in resolved.parents:
                out.add(resolved.relative_to(root.resolve()))
    return out


def check_page(path: Path, root: Path) -> list[str]:
    """Problems on one page; an empty list means it passes."""
    html = path.read_text()
    problems = []
    if '<link rel="stylesheet" href="style.css">' not in html:
        problems.append("no link to style.css")
    nav = re.search(r'<nav class="nav".*?</nav>', html, re.DOTALL)
    if not nav or any(f'href="{p}.html"' not in nav.group(0) for p in PAGES):
        problems.append("navigation bar missing or incomplete")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    for target in _local_targets(html):
        file, _, frag = target.partition("#")
        if not file:
            if frag not in ids:
                problems.append(f"broken anchor {target}")
            continue
        dest = (path.parent / file).resolve()
        if not dest.exists():
            problems.append(f"broken link {target}")
        elif frag and dest.suffix == ".html":
            if f'id="{frag}"' not in dest.read_text():
                problems.append(f"broken anchor {target}")
        elif root.resolve() not in [dest, *dest.parents]:
            problems.append(f"link outside the repository {target}")
    try:
        names = block_names(html)
    except ValueError as e:
        problems.append(str(e))
        names = []
    for name in names:
        try:
            content = block_content(html, name)
        except KeyError as e:
            problems.append(str(e))
            continue
        if 'class="pending"' in content:
            problems.append(f"block {name} holds a placeholder")
        if name in TEST_BLOCKS and "burden" in content.lower():
            problems.append(f"block {name} (test split) mentions burden")
    for word in sorted(
        {m.group(0).lower() for m in FORBIDDEN.finditer(_visible_text(html))}
    ):
        problems.append(f"forbidden word {word!r}")
    return problems


def cited_run_ids(html: str) -> set[str]:
    """Full 32-hex run IDs and 8-hex prefixes in ``<code>``."""
    full = set(re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", html))
    prefixes = set(re.findall(r"<code>([0-9a-f]{8})(?:…|&hellip;)?</code>", html))
    return full | prefixes


def resolve_run_id(text: str, runs: list[str]) -> str:
    hits = [r for r in runs if r.startswith(text)]
    if len(hits) != 1:
        raise KeyError(f"run ID {text} resolves to {len(hits)} runs")
    return hits[0]


# --- sources -------------------------------------------------------------


@dataclass
class Sources:
    summary_run: str
    results: pl.DataFrame
    development: pl.DataFrame
    comparisons: pl.DataFrame
    seed_spread: dict[str, pl.DataFrame]
    compute: dict
    pipeline_runs: dict[str, str]
    refit_runs: dict[str, str]
    recipes: dict[str, dict]
    two_by_two: dict[str, pl.DataFrame]
    dev_comparisons: dict[str, pl.DataFrame]
    cross_model: pl.DataFrame
    dev_per_animal: dict[str, pl.DataFrame]
    totals: dict[str, dict]


def _table(run_id: str, name: str) -> pl.DataFrame:
    try:
        return pl.read_parquet(tracking.download_artifact(run_id, name))
    except Exception as e:
        raise FileNotFoundError(
            f"run {run_id}: artifact {name} unavailable ({e})"
        ) from e


def load_sources() -> Sources:
    """Every logged result the blocks need. Raises naming any missing run."""
    import json

    from mlflow.tracking import MlflowClient

    tracking.open_experiment(config.FINAL_EXPERIMENT)
    client = MlflowClient()
    summary = final.completed_run()
    if summary is None:
        raise FileNotFoundError("no completed test-split run in 'test-split'")
    exp = client.get_run(summary).info.experiment_id
    children = client.search_runs(
        [exp], filter_string=f"tags.mlflow.parentRunId = '{summary}'", max_results=100
    )
    pipeline_runs, refit_runs = {}, {}
    for r in children:
        kind = r.data.tags.get("run_kind")
        if kind == "test_pipeline":
            pipeline_runs[r.info.run_name] = r.info.run_id
        elif kind == "test_refit":
            refit_runs[r.info.run_name.removeprefix("refit-")] = r.info.run_id
    seed_spread = {
        r.name: _table(summary, f"seed_spread_{r.name}.parquet")
        for r in config.FINAL_RECIPES
        if r.tuned
    }
    s2 = config.WRITEUP_STAGE2_SUMMARIES
    recipes = {r.name: final.recipe_record(r, client) for r in config.FINAL_RECIPES}
    manifest = prepare.read_manifest()
    if manifest is None:
        raise FileNotFoundError(
            "no prepared-data manifest: run experiments/prepare_data.py"
        )
    return Sources(
        summary_run=summary,
        results=_table(summary, "results.parquet"),
        development=_table(summary, "development.parquet"),
        comparisons=_table(summary, "comparisons.parquet"),
        seed_spread=seed_spread,
        compute=json.loads(
            tracking.download_artifact(summary, "compute.json").read_text()
        ),
        pipeline_runs=pipeline_runs,
        refit_runs=refit_runs,
        recipes=recipes,
        two_by_two={f: _table(s2[f], "two_by_two.parquet") for f in s2},
        dev_comparisons={f: _table(s2[f], "comparisons.parquet") for f in s2},
        cross_model=_table(s2["unet"], "cross_model.parquet"),
        dev_per_animal={
            r.name: _table(r.stage2_run_id, "per_animal_metrics.parquet")
            for r in config.FINAL_RECIPES
        },
        totals={s: prepare.dataset_totals(manifest, s) for s in ("train", "test")},
    )


# --- lookups ---------------------------------------------------------------------------

C26, C27 = "catboost-c26/frozen/seed0", "unet-c27/frozen/seed0"
CB_UNTUNED, UNET_UNTUNED = "catboost-untuned/frozen/seed0", "unet-untuned/frozen/seed0"
C26_PROV, C27_PROV = "catboost-c26/provisional/seed0", "unet-c27/provisional/seed0"


def side(src: Sources, pipeline: str, metric: str) -> dict:
    rows = src.development.filter(
        (pl.col("pipeline") == pipeline) & (pl.col("metric") == metric)
    ).to_dicts()
    if len(rows) != 1:
        raise KeyError(f"{pipeline} {metric}: {len(rows)} rows in development.parquet")
    return rows[0]


def comparison(df: pl.DataFrame, name: str, metric: str) -> dict:
    rows = df.filter((pl.col("comparison") == name) & (pl.col("metric") == metric))
    if rows.height != 1:
        raise KeyError(f"comparison {name} {metric}: {rows.height} rows")
    return rows.to_dicts()[0]


def per_animal(src: Sources, pipeline: str, metric: str) -> dict[str, float]:
    d = src.results.filter(pl.col("pipeline") == pipeline).sort("evaluation_animal")
    return dict(zip(d["evaluation_animal"].to_list(), d[metric].to_list(), strict=True))


def two_by_two_row(src: Sources, family: str, role: str, post: str) -> dict:
    d = src.two_by_two[family].filter(
        (pl.col("role") == role) & (pl.col("postprocessing") == post)
    )
    if d.height != 1:
        raise KeyError(f"two_by_two {family} {role} {post}: {d.height} rows")
    return d.to_dicts()[0]


def _require(condition: bool, finding: str) -> None:
    if not condition:
        raise ValueError(f"logged results no longer support finding: {finding}")


# --- text blocks -------------------------------------------------------------------------


def block_facts(src: Sources) -> str:
    tr, te = src.totals["train"], src.totals["test"]
    facts = [
        ("Training split", f"{tr['animals']} animals · {tr['recordings']} recordings"),
        ("Training signal", f"{tr['hours']:,.0f} h"),
        ("Annotated events", f"{tr['events']:,}"),
        ("Test split", f"{te['animals']} animals · {te['recordings']} recordings"),
        ("Test signal", f"{te['hours']:.1f} h"),
        ("Test events scored", f"{te['events']:,}"),
    ]
    rows = "\n".join(
        f'      <div class="fact"><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>'
        for k, v in facts
    )
    return f'    <dl class="facts">\n{rows}\n    </dl>'


def _tile(src: Sources, pipeline: str, family: str, name: str) -> str:
    s, fa = (
        side(src, pipeline, "event_sensitivity"),
        side(src, pipeline, "false_alarms_per_hour"),
    )
    return f"""      <div class="tile" style="--k: {COLOUR[family]}">
        <span class="who">{esc(name)}</span>
        <div class="nums">
          <div class="num"><b>{fmt(s["test_mean"], 3)} <small>± {fmt(s["test_sd"], 3)}</small></b><span>event sensitivity</span></div>
          <div class="num"><b>{fmt(fa["test_mean"], 1)} <small>± {fmt(fa["test_sd"], 1)}</small></b><span>false alarms per hour</span></div>
        </div>
        <p>Development (nested LOAO, selected maxima): {fmt(s["development_mean"], 3)} and
          {fmt(fa["development_mean"], 1)} per hour. Pipeline run {short(src.pipeline_runs[pipeline])}.</p>
      </div>"""


def block_headline(src: Sources) -> str:
    ps = comparison(src.comparisons, "family", "event_sensitivity")["p"]
    pf = comparison(src.comparisons, "family", "false_alarms_per_hour")["p"]
    return f"""    <div class="tiles">
{_tile(src, C27, "unet", "U-Net, configuration 27")}
{_tile(src, C26, "catboost", "CatBoost, configuration 26")}
    </div>
    <p class="note">Test split: mean ± SD over the 10 test animals, frozen pipelines, seed 0.
      U-Net against CatBoost, paired signed-rank test across the 10 test animals: event
      sensitivity {p_text(ps)}, false alarms per hour {p_text(pf)}. Test-split run
      {code(src.summary_run)}.</p>"""


def _finding(n: int, title: str, body: str, evidence: str) -> str:
    return f"""      <article class="finding">
        <span class="n">{n}</span>
        <h3>{title}</h3>
        <p>{body}</p>
        <p class="evidence">{evidence}</p>
      </article>"""


def block_findings(src: Sources) -> str:
    c = src.comparisons
    s2 = config.WRITEUP_STAGE2_SUMMARIES
    # 1. family
    fam = c.filter(pl.col("comparison") == "family")
    max_p = float(fam["p"].max())
    dev_f1 = comparison(src.cross_model, "family:nested", "event_f1")
    _require(
        max_p < ALPHA and dev_f1["p"] >= ALPHA,
        "U-Net beats CatBoost, tied in development",
    )
    g = lambda p, m: side(src, p, m)["test_mean"]
    f1 = _finding(
        1,
        "On unseen animals the U-Net beats CatBoost; in development they were tied",
        f"On the test animals the U-Net finds more seizures (event sensitivity "
        f"{fmt(g(C27, 'event_sensitivity'), 3)} against {fmt(g(C26, 'event_sensitivity'), 3)}) "
        f"with far fewer false alarms ({fmt(g(C27, 'false_alarms_per_hour'), 1)} against "
        f"{fmt(g(C26, 'false_alarms_per_hour'), 1)} per hour), and it is ahead on every "
        f"reported metric. In development the two were tied: event F1 "
        f"{fmt(dev_f1['mean_a'], 3)} against {fmt(dev_f1['mean_b'], 3)}, "
        f"{p_text(dev_f1['p'])}, as selected maxima.",
        f"Paired signed-rank test across 10 test animals: every metric p ≤ {max_p:.3f}. "
        f"Development: 8 animals. Runs {short(src.summary_run)}, {short(s2['unet'])}.",
    )
    # 2. model tuning
    dev_m = {
        f: comparison(src.dev_comparisons[f], "model:nested", "event_f1") for f in s2
    }
    test_m = {f: comparison(c, f"model:{f}", "event_f1") for f in s2}
    au = {f: comparison(c, f"model:{f}", "auprc") for f in s2}
    _require(
        all(dev_m[f]["p"] >= ALPHA for f in s2)
        and all(test_m[f]["mean_diff"] <= 0 or test_m[f]["p"] >= ALPHA for f in s2),
        "tuning bought nothing at event level",
    )
    _require(
        au["catboost"]["p"] < ALPHA and au["catboost"]["mean_diff"] > 0,
        "CatBoost AUPRC gain",
    )
    f2 = _finding(
        2,
        "Tuning the model bought nothing at event level",
        f"Each model is scored with its own frozen setting. Tuned minus untuned event F1 was "
        f"{signed(dev_m['catboost']['mean_diff'], 3)} for CatBoost ({p_text(dev_m['catboost']['p'])}) "
        f"and {signed(dev_m['unet']['mean_diff'], 3)} for the U-Net ({p_text(dev_m['unet']['p'])}) "
        f"in development. On the test animals it was {signed(test_m['catboost']['mean_diff'], 3)} "
        f"({p_text(test_m['catboost']['p'])}) and {signed(test_m['unet']['mean_diff'], 3)} "
        f"({p_text(test_m['unet']['p'])}): on unseen animals the untuned models are, if "
        f"anything, slightly better. Stage 1 did raise CatBoost's AUPRC on the test animals "
        f"({fmt(au['catboost']['mean_a'], 3)} against {fmt(au['catboost']['mean_b'], 3)}, "
        f"{p_text(au['catboost']['p'])}; the U-Net's gain: {p_text(au['unet']['p'])}), but "
        f"event formation does not pass that gain on.",
        f"Paired signed-rank tests: 8 development animals (runs {short(s2['catboost'])}, "
        f"{short(s2['unet'])}), 10 test animals (run {short(src.summary_run)}).",
    )
    # 3. post-processing
    pp = {
        f: {
            m: comparison(c, f"postprocessing:{f}", m)
            for m in ("false_alarms_per_hour", "event_f1", "event_sensitivity")
        }
        for f in s2
    }
    pp_max = max(pp[f][m]["p"] for f in s2 for m in pp[f])
    _require(
        pp_max < ALPHA
        and all(
            abs(pp[f]["event_f1"]["mean_diff"]) > abs(test_m[f]["mean_diff"])
            for f in s2
        ),
        "post-processing decides event-level performance",
    )
    f3 = _finding(
        3,
        "Post-processing decides event-level performance",
        f"Replacing the provisional setting with each pipeline's frozen setting cuts false "
        f"alarms on the test animals from {fmt(pp['unet']['false_alarms_per_hour']['mean_b'], 1)} "
        f"to {fmt(pp['unet']['false_alarms_per_hour']['mean_a'], 1)} per hour for the U-Net and "
        f"from {fmt(pp['catboost']['false_alarms_per_hour']['mean_b'], 1)} to "
        f"{fmt(pp['catboost']['false_alarms_per_hour']['mean_a'], 1)} for CatBoost. It raises "
        f"event F1 by {fmt(pp['unet']['event_f1']['mean_diff'], 3)} and "
        f"{fmt(pp['catboost']['event_f1']['mean_diff'], 3)}, at a cost of "
        f"{fmt(-pp['unet']['event_sensitivity']['mean_diff'], 3)} and "
        f"{fmt(-pp['catboost']['event_sensitivity']['mean_diff'], 3)} in sensitivity. Within "
        f"each family the setting moves event F1 more than tuning the model does.",
        f"Paired signed-rank test across 10 test animals, every comparison here p ≤ "
        f"{pp_max:.3f}. Run {short(src.summary_run)}.",
    )
    # 4. the shift
    dev_fa = src.dev_per_animal["catboost-c26"]["false_alarms_per_hour"].to_list()
    test_fa = per_animal(src, C26, "false_alarms_per_hour")
    above = sum(v > max(dev_fa) for v in test_fa.values())
    fa_c26, s_c26 = (
        side(src, C26, "false_alarms_per_hour"),
        side(src, C26, "event_sensitivity"),
    )
    fa_c27 = side(src, C27, "false_alarms_per_hour")
    _require(
        fa_c26["test_mean"] > 2 * fa_c26["development_mean"],
        "CatBoost false alarms rose",
    )
    f4 = _finding(
        4,
        "CatBoost's false alarms rose sharply on unseen animals; the cause is not established",
        f"CatBoost c26 went from {fmt(fa_c26['development_mean'], 1)} false alarms per hour in "
        f"development to {fmt(fa_c26['test_mean'], 1)} on the test animals, while its "
        f"sensitivity stayed level ({fmt(s_c26['development_mean'], 3)} and "
        f"{fmt(s_c26['test_mean'], 3)}). {above} of 10 test animals have more false alarms "
        f"than the worst development animal ({fmt(max(dev_fa), 1)} per hour). The U-Net moved "
        f"from {fmt(fa_c27['development_mean'], 1)} to {fmt(fa_c27['test_mean'], 1)}. v1's "
        f"feature pipeline showed the same pattern on this split "
        f"({fmt(config.V1_TEST['feature pipeline']['false_alarms_per_hour'], 1)} per hour). "
        f"These runs cannot separate the possible causes, so none is claimed.",
        f"Development: nested LOAO, 8 animals, selected maxima (run "
        f"{short(config.FINAL_RECIPES[0].stage2_run_id)}). Test: run "
        f"{short(src.pipeline_runs[C26])}. v1: its README (tag v1-complete), context only.",
    )
    return '    <div class="findings">\n' + f"{f1}\n{f2}\n{f3}\n{f4}" + "\n    </div>"


def _th(cells: list[str], cls: list[str] | None = None) -> str:
    cls = cls or [""] * len(cells)
    return "".join(
        f'<th class="{c}">{x}</th>' if c else f"<th>{x}</th>"
        for x, c in zip(cells, cls, strict=True)
    )


def _tr(cells: list[str], row_cls: str = "", num_from: int = 1) -> str:
    tds = "".join(
        f'<td class="num">{x}</td>' if i >= num_from else f"<td>{x}</td>"
        for i, x in enumerate(cells)
    )
    return f'<tr class="{row_cls}">{tds}</tr>' if row_cls else f"<tr>{tds}</tr>"


def _table_html(head: list[str], rows: list[str], num_from: int = 1) -> str:
    cls = ["" if i < num_from else "num" for i in range(len(head))]
    body = "\n".join(f"          {r}" for r in rows)
    return f"""    <div class="tablewrap">
      <table class="plain">
        <thead><tr>{_th(head, cls)}</tr></thead>
        <tbody>
{body}
        </tbody>
      </table>
    </div>"""


def _side_table(src: Sources, metrics: list[str], runs: bool = True) -> str:
    head = ["pipeline", "", *[LABEL[m] for m in metrics]]
    rows = [
        _tr(
            ["<i>job</i>", "", *[f"<i>{JOB[m]}</i>" for m in metrics]], "sub jobrow", 99
        )
    ]
    for spec in final.pipeline_specs():
        name = final.pipeline_name(spec["recipe"], spec["kind"], spec["seed"])
        test, dev = [], []
        for m in metrics:
            r = side(src, name, m)
            hl = m in ("event_sensitivity", "false_alarms_per_hour")
            test.append(
                pm(r["test_mean"], r["test_sd"], m)
                if hl
                else fmt(r["test_mean"], digits(m))
            )
            dev.append(fmt(r["development_mean"], digits(m)))
        label = esc(pipe_label(name))
        if runs:
            label += f" {short(src.pipeline_runs[name])}"
        rows.append(_tr([label, "test", *test], num_from=2))
        if spec["seed"] == 0:
            rows.append(_tr(["", "development", *dev], "sub", 2))
    return _table_html(head, rows, 2)


def block_side_by_side(src: Sources) -> str:
    event = [
        "event_sensitivity",
        "false_alarms_per_hour",
        "event_f1",
        "event_precision",
    ]
    rest = [m for m in final.METRICS if m not in event]
    return (
        "    <h3>Event level</h3>\n"
        + _side_table(src, event)
        + "\n    <h3>Sample level, agreement and AUPRC</h3>\n"
        + _side_table(src, rest, runs=False)
        + f"""
    <p class="note">Test: mean over the 10 test animals (± SD for the headlines).
      Development: nested LOAO mean over the 8 training animals, a selected maximum; seeds
      1 and 2 were run on the test split only, so they have no development row. AUPRC is
      compared within a family only, because the two families compute it on different
      rows. Run {code(src.summary_run)}.</p>"""
    )


def block_burden(src: Sources) -> str:
    s2 = config.WRITEUP_STAGE2_SUMMARIES
    head = [
        "pipeline",
        "setting",
        "burden error",
        "|burden error|",
        "event sensitivity",
        "false alarms / h",
    ]
    rows = []
    for f, chosen in (("unet", "c27"), ("catboost", "c26")):
        for role, model in (("chosen", chosen), ("untuned", "untuned")):
            for post in ("nested", "provisional"):
                r = two_by_two_row(src, f, role, post)
                rows.append(
                    _tr(
                        [
                            f"{FAMILY[f]} {model}",
                            "frozen (nested)" if post == "nested" else "provisional",
                            pm(
                                r["burden_error_eph_mean"],
                                r["burden_error_eph_sd"],
                                "burden_error_eph",
                            ),
                            pm(
                                r["abs_burden_error_eph_mean"],
                                r["abs_burden_error_eph_sd"],
                                "abs_burden_error_eph",
                            ),
                            fmt(r["event_sensitivity_mean"], 3),
                            fmt(r["false_alarms_per_hour_mean"], 1),
                        ],
                        num_from=2,
                    )
                )
    fam = comparison(src.cross_model, "family:nested", "abs_burden_error_eph")
    return (
        _table_html(head, rows, 2)
        + f"""
    <p class="note">Development only: mean ± SD over the 8 training animals, in events per
      hour (predicted minus annotated; the absolute value averages misses and surpluses
      without cancelling). U-Net c27 against CatBoost c26, |burden error|: {p_text(fam["p"])}.
      Runs {code(s2["unet"])} and {code(s2["catboost"])}.</p>"""
    )


def _comparison_rows(
    df: pl.DataFrame,
    names: list[str],
    label: Callable[[str], str],
    metrics: list[str],
    n_animals: int | None = None,
) -> list[str]:
    """Grouped comparison rows. ``n`` comes from the row, or from ``n_animals`` for
    tables that do not log it (the development summaries)."""
    rows = []
    for name in names:
        part = df.filter(pl.col("comparison") == name)
        if part.height == 0:
            raise KeyError(f"comparison {name} not logged")
        first = part.row(0, named=True)
        rows.append(
            f'<tr class="group"><td colspan="8">{esc(label(first["a"]))} (a) against '
            f"{esc(label(first['b']))} (b)</td></tr>"
        )
        for m in metrics:
            sel = part.filter(pl.col("metric") == m)
            if sel.height == 0:
                continue
            r = sel.row(0, named=True)
            d = digits(m)
            computable = r.get("computable", True)
            n = r.get("n", n_animals)
            rows.append(
                _tr(
                    [
                        f"{LABEL[m]} <small>({JOB[m]})</small>",
                        fmt(r["mean_a"], d),
                        fmt(r["mean_b"], d),
                        signed(r["mean_diff"], d),
                        str(n),
                        str(r["n_nonzero"]),
                        p_text(r["p"]) if computable else "not computable",
                    ]
                )
            )
    return rows


COMPARISON_HEAD = [
    "metric",
    "mean a",
    "mean b",
    "a − b",
    "n",
    "n ≠ 0",
    "paired signed-rank",
]


def block_comparisons_test(src: Sources) -> str:
    names = [
        "family",
        "model:unet",
        "model:catboost",
        "postprocessing:unet",
        "postprocessing:catboost",
    ]
    rows = _comparison_rows(src.comparisons, names, pipe_label, list(final.METRICS))
    return (
        _table_html(COMPARISON_HEAD, rows)
        + f"""
    <p class="note">Reporting only: nothing was chosen from these. Each row is a paired
      signed-rank test across the 10 test animals; "n ≠ 0" counts the animals whose
      difference is not zero. AUPRC is absent where the two sides compute it on different
      rows (family) or on the same trace (post-processing). Run {code(src.summary_run)}.</p>"""
    )


def _dev_label(family: str) -> Callable[[str], str]:
    def label(s: str) -> str:
        if ":" in s:  # cross_model names such as "unet-stage2:c27/nested"
            fam, rest = s.split(":", 1)
            family_ = "unet" if fam.startswith("unet") else "catboost"
            model, post = rest.split("/")
        else:
            family_, (model, post) = family, s.split("/")
        post = "frozen (nested)" if post == "nested" else post
        return f"{FAMILY[family_]} {model} · {post}"

    return label


def block_comparisons_dev(src: Sources) -> str:
    s2 = config.WRITEUP_STAGE2_SUMMARIES
    metrics = [
        "event_sensitivity",
        "false_alarms_per_hour",
        "event_f1",
        "burden_error_eph",
        "abs_burden_error_eph",
    ]
    n_dev = src.totals["train"]["animals"]
    rows = _comparison_rows(
        src.cross_model, ["family:nested"], _dev_label("unet"), metrics, n_dev
    )
    for f, chosen in (("unet", "c27"), ("catboost", "c26")):
        rows += _comparison_rows(
            src.dev_comparisons[f],
            [
                "model:nested",
                "model:provisional",
                f"postprocessing:{chosen}",
                "postprocessing:untuned",
            ],
            _dev_label(f),
            metrics,
            n_dev,
        )
    return (
        _table_html(COMPARISON_HEAD, rows)
        + f"""
    <p class="note">Development: paired signed-rank tests across the 8 training animals, on
      nested results (each fold's setting chosen on the other 7 animals). The candidates
      themselves were chosen on all 8, so these are selected maxima. Runs
      {code(s2["unet"])} (U-Net, and U-Net against CatBoost) and {code(s2["catboost"])}
      (CatBoost).</p>"""
    )


def block_seed_spread(src: Sources) -> str:
    head = [
        "pipeline",
        "metric",
        "seed 0",
        "seed 1",
        "seed 2",
        "SD of seed means",
        "largest per-animal range",
    ]
    rows = []
    for r in config.FINAL_RECIPES:
        if not r.tuned:
            continue
        spread = src.seed_spread[r.name]
        for m in final.METRICS:
            means = [
                side(src, final.pipeline_name(r.name, "frozen", s), m)["test_mean"]
                for s in r.seeds
            ]
            rng = float(spread.filter(pl.col("metric") == m)["range"].max())
            d = digits(m)
            rows.append(
                _tr(
                    [
                        f"{FAMILY[r.family]} {r.name.split('-', 1)[1]}"
                        if m == final.METRICS[0]
                        else "",
                        LABEL[m],
                        *[fmt(x, d) for x in means],
                        fmt(float(np.std(means, ddof=1)), d + 1),
                        fmt(rng, d),
                    ],
                    num_from=2,
                )
            )
    return (
        _table_html(head, rows, 2)
        + f"""
    <p class="note">The same recipe refit with seeds 0, 1 and 2, each scored on the 10 test
      animals at its frozen setting. Seed 0 is the result; the others measure how much a
      refit moves it. Run {code(src.summary_run)}.</p>"""
    )


def block_context(src: Sources) -> str:
    bench = config.FINAL_BENCHMARK
    head = ["", "sample F1", "sample precision", "sample recall", "source"]
    rows = []
    for name in ("AugUNet1D", "Twin Peaks"):
        v = bench[name]
        rows.append(
            _tr(
                [
                    name,
                    *[
                        fmt(v[k], 2) if k in v else "–"
                        for k in ("sample_f1", "sample_precision", "sample_recall")
                    ],
                    "published (arXiv:2601.00459), cited, not re-run",
                ],
            )
        )
    for p in (C27, UNET_UNTUNED, C26):
        rows.append(
            _tr(
                [
                    esc(pipe_label(p)),
                    *[
                        fmt(side(src, p, m)["test_mean"], 3)
                        for m in ("sample_f1", "sample_precision", "sample_recall")
                    ],
                    f"v2 test split, run {short(src.pipeline_runs[p])}",
                ]
            )
        )
    bench_table = _table_html(head, rows)
    v1 = config.V1_TEST
    head2 = ["", "event F1", "false alarms / h", "source"]
    rows2 = [
        _tr(
            [
                "v1 feature pipeline",
                fmt(v1["feature pipeline"]["event_f1"], 3),
                fmt(v1["feature pipeline"]["false_alarms_per_hour"], 1),
                "v1 README (tag v1-complete)",
            ]
        ),
        _tr(
            [
                "v1 U-Net",
                fmt(v1["U-Net"]["event_f1"], 3),
                fmt(v1["U-Net"]["false_alarms_per_hour"], 1),
                "v1 README (tag v1-complete)",
            ]
        ),
        _tr(
            [
                esc(pipe_label(C26)),
                fmt(side(src, C26, "event_f1")["test_mean"], 3),
                fmt(side(src, C26, "false_alarms_per_hour")["test_mean"], 1),
                f"run {short(src.pipeline_runs[C26])}",
            ]
        ),
        _tr(
            [
                esc(pipe_label(C27)),
                fmt(side(src, C27, "event_f1")["test_mean"], 3),
                fmt(side(src, C27, "false_alarms_per_hour")["test_mean"], 1),
                f"run {short(src.pipeline_runs[C27])}",
            ]
        ),
    ]
    v1_table = _table_html(head2, rows2)
    comp = src.compute
    dev_h, test_h = comp["unet_development_hours"], comp["unet_hours"]
    reh = config.FINAL_REHEARSAL_UNET_HOURS
    cb_min = (
        sum(
            r["train_seconds"] + r["predict_seconds"]
            for r in comp["refits"]
            if r["recipe"].startswith("catboost")
        )
        / 60
    )
    total = dev_h + reh + test_h
    head3 = ["U-Net compute", "hours", "source"]
    rows3 = [
        _tr(
            [
                "development (features 005–007)",
                fmt(dev_h, 1),
                "summed from the logged U-Net runs",
            ]
        ),
        _tr(
            [
                "rehearsal (feature 008)",
                fmt(reh, 1),
                "measured in the rehearsal log (not an MLflow run)",
            ]
        ),
        _tr(
            [
                "test-split refits and prediction",
                fmt(test_h, 2),
                f"run {short(src.summary_run)}, compute.json",
            ]
        ),
        _tr(["<b>total</b>", f"<b>{fmt(total, 1)}</b>", f"budget {fmt(24.0, 0)} h"]),
    ]
    compute_table = _table_html(head3, rows3)
    over = total > 24.0
    return f"""{bench_table}
    <p class="note">The benchmark's numbers come from the paper as v1 cited them. Its scoring
      may differ from v2's, so the comparison is indicative only.</p>
{v1_table}
    <p class="note">v1 scored with its own pipelines and scoring; context only.</p>
{compute_table}
    <p class="note">CatBoost's four test-split refits took {fmt(cb_min, 0)} minutes in all.
      {"The U-Net total is over the 24 h budget; the owner allowed exceeding it before the test-split run." if over else "The U-Net total is within the 24 h budget."}</p>"""


def block_frozen_settings(src: Sources) -> str:
    head = [
        "pipeline",
        "onset",
        "continuation",
        "smoothing",
        "merge gap",
        "minimum duration",
        "stage-2 run",
    ]
    rows = []
    for r in config.FINAL_RECIPES:
        s = src.recipes[r.name]["frozen_setting"]
        rows.append(
            _tr(
                [
                    f"{FAMILY[r.family]} {r.name.split('-', 1)[1]} · frozen",
                    f"{s['onset']:.2f}",
                    f"{s['continuation']:.2f}",
                    f"{s['smooth_s']:g} s",
                    f"{s['merge_gap_s']:g} s",
                    f"{s['min_duration_s']:g} s",
                    short(r.stage2_run_id),
                ]
            )
        )
    p = PROVISIONAL
    rows.append(
        _tr(
            [
                "provisional (every model)",
                f"{p.onset:.2f}",
                f"{p.continuation:.2f}",
                "none",
                f"{p.merge_gap_s:g} s",
                f"{p.min_duration_s:g} s",
                "feature 001",
            ],
            "sub",
        )
    )
    return _table_html(head, rows)


def block_scoring_table() -> str:
    from timescoring import scoring as ts

    defaults = vars(ts.EventScoring.Parameters())
    used = config.SCORING.as_dict()
    meaning = {
        "toleranceStart": "a detection may start this early",
        "toleranceEnd": "a detection may end this late",
        "minOverlap": "fraction of an event a detection must cover (0 = any overlap)",
        "maxEventDuration": "longer events are split",
        "minDurationBetweenEvents": "closer events are merged",
    }
    unit = {"minOverlap": ""}
    rows = [
        _tr(
            [
                f"<code>{k}</code>",
                f"{used[k]:g}{unit.get(k, ' s')}",
                f"{defaults[k]:g}{unit.get(k, ' s')}",
                meaning[k],
            ],
            num_from=1,
        )
        for k in used
    ]
    return _table_html(
        ["parameter", "rodent scale (used)", "timescoring default", "meaning"], rows
    )


# --- SVG -----------------------------------------------------------------------------------


def _n(x: float) -> str:
    return fmt(round(float(x), 1), 1)


class Svg:
    """A tiny, deterministic SVG writer: coordinates to 0.1 px, colours as CSS variables."""

    def __init__(self, width: int, height: int, label: str) -> None:
        self.width, self.height, self.label = width, height, label
        self.parts: list[str] = []

    def text(
        self,
        x,
        y,
        s,
        size=10,
        anchor="start",
        fill="currentColor",
        font=MONO,
        weight=None,
        opacity=None,
    ):
        extra = (f' font-weight="{weight}"' if weight else "") + (
            f' opacity="{opacity}"' if opacity else ""
        )
        anchor_attr = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.parts.append(
            f'<text x="{_n(x)}" y="{_n(y)}"{anchor_attr} font-family="{font}" font-size="{size}" '
            f'fill="{fill}"{extra}>{esc(s)}</text>'
        )

    def line(
        self, x1, y1, x2, y2, stroke="currentColor", width=1.0, opacity=None, dash=None
    ):
        extra = (f' opacity="{opacity}"' if opacity else "") + (
            f' stroke-dasharray="{dash}"' if dash else ""
        )
        self.parts.append(
            f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{stroke}" '
            f'stroke-width="{width:g}"{extra}></line>'
        )

    def circle(self, cx, cy, r, fill, stroke=None, width=1.5, opacity=None):
        extra = (f' stroke="{stroke}" stroke-width="{width:g}"' if stroke else "") + (
            f' opacity="{opacity}"' if opacity else ""
        )
        self.parts.append(
            f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{r:g}" fill="{fill}"{extra}></circle>'
        )

    def rect(self, x, y, w, h, fill, opacity=None, stroke=None):
        extra = (f' opacity="{opacity}"' if opacity else "") + (
            f' stroke="{stroke}"' if stroke else ""
        )
        self.parts.append(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(max(w, 0.0))}" height="{_n(h)}" fill="{fill}"{extra}></rect>'
        )

    def polyline(self, xs, ys, stroke, width=1.0, opacity=None):
        pts = " ".join(f"{_n(x)},{_n(y)}" for x, y in zip(xs, ys, strict=True))
        extra = f' opacity="{opacity}"' if opacity else ""
        self.parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{width:g}" '
            f'stroke-linejoin="round"{extra}></polyline>'
        )

    def polygon(self, xs, ys, fill, opacity=None):
        pts = " ".join(f"{_n(x)},{_n(y)}" for x, y in zip(xs, ys, strict=True))
        extra = f' opacity="{opacity}"' if opacity else ""
        self.parts.append(f'<polygon points="{pts}" fill="{fill}"{extra}></polygon>')

    def render(self) -> str:
        body = "\n".join(f"          {p}" for p in self.parts)
        return (
            f'        <svg viewBox="0 0 {self.width} {self.height}" role="img"\n'
            f'             aria-label="{esc(self.label)}">\n{body}\n        </svg>'
        )


def scale(d0: float, d1: float, r0: float, r1: float) -> Callable[[float], float]:
    return lambda v: r0 + (float(v) - d0) * (r1 - r0) / (d1 - d0)


def _title(svg: Svg, x: float, y: float, s: str) -> None:
    svg.text(x, y, s, size=13, font=DISPLAY, weight="600", fill="var(--ink)")


def _y_axis(
    svg: Svg, y: Callable, x0: float, x1: float, ticks: list[float], d: int
) -> None:
    for t in ticks:
        svg.line(x0, y(t), x1, y(t), opacity="0.15")
        svg.text(x0 - 6, y(t) + 3.5, fmt(t, d), anchor="end")


def figure(svg: Svg, caption: str) -> str:
    return f"""    <figure>
      <div class="scroller">
{svg.render()}
      </div>
      <figcaption>{caption}</figcaption>
    </figure>"""


def svg_per_animal(
    unet: dict[str, dict[str, float]], cat: dict[str, dict[str, float]]
) -> Svg:
    """Figure (a): one line per test animal, CatBoost to U-Net, two panels."""
    panels = [
        (
            "event_sensitivity",
            "Event sensitivity",
            0.6,
            1.0,
            [0.6, 0.7, 0.8, 0.9, 1.0],
            1,
        ),
        (
            "false_alarms_per_hour",
            "False alarms per hour",
            0.0,
            45.0,
            [0, 10, 20, 30, 40],
            0,
        ),
    ]
    svg = Svg(
        720,
        330,
        "Per test animal: event sensitivity and false alarms per hour, CatBoost c26 against U-Net c27, one line per animal.",
    )
    for i, (m, title, lo, hi, ticks, d) in enumerate(panels):
        x0 = 60 + i * 350
        y = scale(lo, hi, 290, 50)
        _title(svg, x0 - 40, 22, title)
        _y_axis(svg, y, x0, x0 + 260, ticks, d)
        xc, xu = x0 + 50, x0 + 210
        svg.text(xc, 312, "CatBoost c26", anchor="middle", fill="var(--ember)")
        svg.text(xu, 312, "U-Net c27", anchor="middle", fill="var(--signal)")
        for a in sorted(unet[m]):
            svg.line(xc, y(cat[m][a]), xu, y(unet[m][a]), opacity="0.35")
            svg.circle(xc, y(cat[m][a]), 3.6, "var(--ember)")
            svg.circle(xu, y(unet[m][a]), 3.6, "var(--signal)")
        for x, vals, col in (
            (xc, cat[m], "var(--ember)"),
            (xu, unet[m], "var(--signal)"),
        ):
            mean = float(np.mean(list(vals.values())))
            svg.line(x - 16, y(mean), x + 16, y(mean), stroke=col, width=2.5)
            svg.text(
                x + (20 if x == xu else -20),
                y(mean) + 3.5,
                fmt(mean, 3 if d else 1),
                anchor="start" if x == xu else "end",
                fill=col,
            )
    return svg


def svg_dev_test(rows: list[dict]) -> Svg:
    """Figure (b): development (hollow) to test (filled, ± SD) per pipeline."""
    panels = [
        (
            "event_sensitivity",
            "Event sensitivity",
            0.8,
            1.0,
            [0.8, 0.85, 0.9, 0.95, 1.0],
            2,
        ),
        (
            "false_alarms_per_hour",
            "False alarms per hour",
            0.0,
            100.0,
            [0, 25, 50, 75, 100],
            0,
        ),
    ]
    h = 70 + 34 * len(rows)
    svg = Svg(
        720,
        h + 30,
        "Development (hollow) against test split (filled, with SD) for each pipeline: event sensitivity and false alarms per hour.",
    )
    top = 50
    for j, r in enumerate(rows):
        svg.text(
            170, top + 34 * j + 18, r["label"], anchor="end", fill=COLOUR[r["family"]]
        )
    for i, (m, title, lo, hi, ticks, d) in enumerate(panels):
        x0 = 190 + i * 270
        x = scale(lo, hi, x0, x0 + 230)
        _title(svg, x0, 22, title)
        for t in ticks:
            svg.line(x(t), top, x(t), top + 34 * len(rows), opacity="0.15")
            svg.text(x(t), top + 34 * len(rows) + 16, fmt(t, d), anchor="middle")
        for j, r in enumerate(rows):
            yy = top + 34 * j + 14
            col = COLOUR[r["family"]]
            dev, test, sd = r[m]["development_mean"], r[m]["test_mean"], r[m]["test_sd"]
            svg.line(
                x(max(lo, test - sd)),
                yy,
                x(min(hi, test + sd)),
                yy,
                stroke=col,
                width=1.2,
                opacity="0.6",
            )
            svg.line(x(dev), yy, x(test), yy, stroke=col, width=1.0, dash="2 2")
            svg.circle(x(dev), yy, 4, "var(--bg)", stroke=col)
            svg.circle(x(test), yy, 4, col)
    svg.text(
        190,
        h + 22,
        "hollow: development (selected maximum) · filled: test split, mean ± SD",
        size=9.5,
        fill="var(--ink-3)",
    )
    return svg


def svg_postprocessing(points: list[dict]) -> Svg:
    """Figure (c): sensitivity against false alarms, provisional → frozen, per family and set."""
    svg = Svg(
        720,
        400,
        "Post-processing effect: event sensitivity against false alarms per hour, arrows from the provisional to the frozen setting, development dashed and test solid, per family.",
    )
    x = scale(0, 80, 120, 660)
    y = scale(0.85, 1.0, 320, 60)
    _title(svg, 40, 22, "Provisional → frozen setting, per family (means)")
    _y_axis(svg, y, 120, 660, [0.85, 0.9, 0.95, 1.0], 2)
    for t in (0, 20, 40, 60, 80):
        svg.text(x(t), 338, fmt(t, 0), anchor="middle")
    svg.text(390, 356, "false alarms per hour", anchor="middle", fill="var(--ink-3)")
    svg.text(120, 46, "event sensitivity", fill="var(--ink-3)")
    for p in points:
        col = COLOUR[p["family"]]
        x0, y0, x1, y1 = x(p["fa0"]), y(p["s0"]), x(p["fa1"]), y(p["s1"])
        svg.line(
            x0,
            y0,
            x1,
            y1,
            stroke=col,
            width=1.6,
            dash=None if p["set"] == "test" else "4 3",
        )
        ang = math.atan2(y1 - y0, x1 - x0)
        hx = [x1, x1 - 8 * math.cos(ang - 0.4), x1 - 8 * math.cos(ang + 0.4)]
        hy = [y1, y1 - 8 * math.sin(ang - 0.4), y1 - 8 * math.sin(ang + 0.4)]
        svg.polygon(hx, hy, col)
        svg.circle(x0, y0, 3.5, "var(--bg)", stroke=col)
        left = p["family"] == "unet" and p["set"] == "development"
        svg.text(
            x0 - 7 if left else x0 + 7,
            y0 + 4,
            f"{p['name']}, {p['set']}",
            size=9.5,
            fill=col,
            anchor="end" if left else "start",
        )
    svg.text(
        120,
        378,
        "hollow circle: provisional setting · arrowhead: frozen setting",
        size=9.5,
        fill="var(--ink-3)",
    )
    svg.text(
        120,
        392,
        "dashed: development (nested, selected maxima) · solid: test split",
        size=9.5,
        fill="var(--ink-3)",
    )
    return svg


@dataclass
class Excerpt:
    recording_id: str
    animal_id: str
    start_s: float
    signal: np.ndarray
    annotated: np.ndarray
    rows: list[dict]
    """One dict per panel: ``label``, ``family``, ``trace`` (10 Hz grid over the span),
    ``events``, ``false_alarms`` and optional ``lines`` (threshold, label)."""


def _bars(
    svg: Svg,
    events: np.ndarray,
    t: Callable,
    y: float,
    h: float,
    fill: str,
    a: float,
    opacity=None,
) -> None:
    for e0, e1 in np.asarray(events).reshape(-1, 2):
        lo, hi = max(e0, a), min(e1, a + SPAN_S)
        if hi > lo:
            svg.rect(t(lo), y, t(hi) - t(lo), h, fill, opacity)


def svg_excerpt(ex: Excerpt, title: str, label: str) -> Svg:
    """Figures (d) and (e): signal with annotated events, then one trace panel per row."""
    row_h = 74
    h = 40 + 80 + row_h * len(ex.rows) + 40
    svg = Svg(720, h, label)
    a = ex.start_s
    t = scale(a, a + SPAN_S, 130, 668)
    _title(svg, 10, 20, title)
    # signal
    top = 36
    lo, hi = envelope(ex.signal, 570)
    amp = float(max(np.max(np.abs(lo)), np.max(np.abs(hi)), 1e-9))
    ys = scale(-amp, amp, top + 70, top)
    _bars(svg, ex.annotated, t, top - 2, 74, "var(--ink-3)", a, opacity="0.18")
    cols = np.linspace(a, a + SPAN_S, len(lo), endpoint=False) + SPAN_S / len(lo) / 2
    xs = [t(c) for c in cols]
    svg.polygon(
        xs + xs[::-1],
        [ys(v) for v in hi] + [ys(v) for v in lo[::-1]],
        "currentColor",
        opacity="0.75",
    )
    svg.text(120, top + 30, "signal", anchor="end")
    svg.text(120, top + 44, "annotated", anchor="end", fill="var(--ink-3)", size=9)
    for k, r in enumerate(ex.rows):
        y0 = top + 86 + row_h * k
        y = scale(0, 1, y0 + 46, y0)
        col = COLOUR[r["family"]] if r.get("family") else "currentColor"
        _bars(svg, ex.annotated, t, y0, 46, "var(--ink-3)", a, opacity="0.10")
        svg.line(130, y(0), 668, y(0), opacity="0.2")
        for thr, name in r.get("lines", []):
            svg.line(130, y(thr), 668, y(thr), dash="3 3", opacity="0.5")
            svg.text(672, y(thr) + 3, name, size=8.5, fill="var(--ink-3)")
        if r.get("trace") is not None:
            tr = np.asarray(r["trace"])
            tt = a + (np.arange(len(tr)) + 0.5) / config.TRACE_FS
            svg.polyline([t(v) for v in tt], [y(v) for v in tr], col, 1.1)
        _bars(svg, r["events"], t, y0 + 52, 7, col, a)
        _bars(
            svg, r.get("false_alarms", np.empty((0, 2))), t, y0 + 61, 3, "var(--ink)", a
        )
        for i, line in enumerate(r["label"].split("\n")):
            svg.text(
                120,
                y0 + 20 + 12 * i,
                line,
                anchor="end",
                fill=col if i == 0 else "var(--ink-3)",
                size=10 if i == 0 else 8.5,
            )
    yb = top + 86 + row_h * len(ex.rows) + 4
    for s in range(0, int(SPAN_S) + 1, 10):
        svg.text(t(a + s), yb + 8, f"{a + s:g}", anchor="middle", size=9)
    svg.text(
        399,
        yb + 24,
        f"seconds into {ex.recording_id} ({ex.animal_id})",
        anchor="middle",
        fill="var(--ink-3)",
        size=9.5,
    )
    return svg


# --- excerpt data ---------------------------------------------------------------------------


def _recording(split: str, animal: str) -> prepare.Recording:
    recs = sorted(
        (r for r in prepare.load_recordings(split) if r.animal_id == animal),
        key=lambda r: r.recording_id,
    )
    if not recs:
        raise FileNotFoundError(f"no prepared recording for {animal}")
    return recs[0]


def _span(rec: prepare.Recording, a: float) -> np.ndarray:
    i0, i1 = round(a * config.TARGET_FS), round((a + SPAN_S) * config.TARGET_FS)
    return np.asarray(rec.signal[i0:i1], dtype=float)


def _grid_span(grid: np.ndarray, a: float) -> np.ndarray:
    return grid[round(a * config.TRACE_FS) : round((a + SPAN_S) * config.TRACE_FS)]


def split_excerpt(src: Sources) -> Excerpt:
    """Figure (d) data, chosen by the fixed excerpt rule."""
    animal = lower_median_animal(per_animal(src, C26, "false_alarms_per_hour"))
    rec = _recording("test", animal)
    panels = {}
    for pipe, recipe in ((C26, "catboost-c26"), (C27, "unet-c27")):
        trace = (
            _table(src.refit_runs[f"{recipe}-seed0"], "trace.parquet")
            .filter(pl.col("recording_id") == rec.recording_id)
            .sort("start_s")
        )
        logged = (
            _table(src.pipeline_runs[pipe], "events.parquet")
            .filter(pl.col("recording_id") == rec.recording_id)
            .sort("onset_s")
        )
        logged_ev = logged.select("onset_s", "offset_s").to_numpy().reshape(-1, 2)
        record = src.recipes[recipe]
        setting = final.setting_of(record["frozen_setting"])
        grid = trace_on_grid(
            trace["start_s"].to_numpy(),
            trace["probability"].to_numpy(),
            rec.duration_s,
            record["window_s"],
        )
        ev = events_from_grid(grid, setting)
        if ev.shape != logged_ev.shape or not np.allclose(ev, logged_ev):
            raise ValueError(
                f"{pipe}: re-formed events differ from the logged events.parquet"
            )
        panels[pipe] = (
            record,
            setting,
            grid,
            ev,
            false_alarm_events(rec.events, ev, rec.duration_s),
        )
    a = split_excerpt_start(rec.events, panels[C26][4], rec.duration_s)
    rows = []
    for pipe, family, name in (
        (C26, "catboost", "CatBoost c26"),
        (C27, "unet", "U-Net c27"),
    ):
        record, setting, grid, ev, fa = panels[pipe]
        rows.append(
            {
                "label": f"{name}\nframe {record['window_s']:g} s",
                "family": family,
                "trace": _grid_span(smooth(grid, setting.smooth_s), a),
                "events": ev,
                "false_alarms": fa,
                "lines": [(setting.onset, "onset"), (setting.continuation, "cont.")],
            }
        )
    return Excerpt(rec.recording_id, rec.animal_id, a, _span(rec, a), rec.events, rows)


def formation_excerpt(src: Sources) -> Excerpt:
    """Figure (e) data: c27's out-of-fold trace of the rehearsal fold, chosen by the fixed excerpt rule."""
    from mlflow.tracking import MlflowClient

    record = src.recipes["unet-c27"]
    client = MlflowClient()
    parent = client.get_run(record["source_run_id"])
    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=(
            f"tags.mlflow.parentRunId = '{record['source_run_id']}' and "
            f"tags.evaluation_animal = '{config.FINAL_REHEARSAL_FOLD}'"
        ),
    )
    if len(children) != 1:
        raise FileNotFoundError(
            f"c27 child for {config.FINAL_REHEARSAL_FOLD}: {len(children)} runs"
        )
    rec = _recording("train", config.FINAL_REHEARSAL_FOLD)
    trace = (
        _table(children[0].info.run_id, "trace.parquet")
        .filter(pl.col("recording_id") == rec.recording_id)
        .sort("start_s")
    )
    frozen = final.setting_of(record["frozen_setting"])
    grid = trace_on_grid(
        trace["start_s"].to_numpy(),
        trace["probability"].to_numpy(),
        rec.duration_s,
        record["window_s"],
    )
    prov_ev = events_from_grid(grid, PROVISIONAL)
    frozen_ev = events_from_grid(grid, frozen)
    a = formation_excerpt_start(
        rec.events, count_in(prov_ev), count_in(frozen_ev), rec.duration_s
    )
    smoothed = smooth(grid, frozen.smooth_s)
    mask = hysteresis(smoothed, frozen.onset, frozen.continuation)
    runs = grid_to_events(mask, 0.0, 0.0)
    merged = grid_to_events(mask, frozen.merge_gap_s, 0.0)
    rows = [
        {
            "label": "1 · trace\nprovisional events",
            "family": "unet",
            "trace": _grid_span(grid, a),
            "events": prov_ev,
            "lines": [(PROVISIONAL.onset, "0.5")],
        },
        {
            "label": f"2 · smoothed\nmedian {frozen.smooth_s:g} s",
            "family": "unet",
            "trace": _grid_span(smoothed, a),
            "events": runs,
            "lines": [(frozen.onset, "onset"), (frozen.continuation, "cont.")],
        },
        {
            "label": f"3 · merge gap\n≤ {frozen.merge_gap_s:g} s joined",
            "family": "unet",
            "trace": None,
            "events": merged,
        },
        {
            "label": f"4 · minimum\n≥ {frozen.min_duration_s:g} s kept",
            "family": "unet",
            "trace": None,
            "events": frozen_ev,
        },
    ]
    return Excerpt(rec.recording_id, rec.animal_id, a, _span(rec, a), rec.events, rows)


# --- figure blocks ---------------------------------------------------------------------------


def _per_animal_figure(src: Sources) -> Svg:
    ms = ("event_sensitivity", "false_alarms_per_hour")
    u = {m: per_animal(src, C27, m) for m in ms}
    c = {m: per_animal(src, C26, m) for m in ms}
    return svg_per_animal(u, c)


def block_fig_per_animal(src: Sources) -> str:
    return figure(
        _per_animal_figure(src),
        f"Each line is one test animal, from its CatBoost c26 value to its U-Net c27 value "
        f"(frozen pipelines, seed 0); the short bars are the means. Paired signed-rank test "
        f"across the 10 test animals: event sensitivity "
        f"{p_text(comparison(src.comparisons, 'family', 'event_sensitivity')['p'])}, false "
        f"alarms per hour {p_text(comparison(src.comparisons, 'family', 'false_alarms_per_hour')['p'])}. "
        f"Runs {short(src.pipeline_runs[C27])} and {short(src.pipeline_runs[C26])}.",
    )


def block_fig_dev_test(src: Sources) -> str:
    rows = []
    for p in (C27, UNET_UNTUNED, C27_PROV, C26, CB_UNTUNED, C26_PROV):
        rows.append(
            {
                "label": pipe_label(p),
                "family": p.split("-")[0],
                **{
                    m: side(src, p, m)
                    for m in ("event_sensitivity", "false_alarms_per_hour")
                },
            }
        )
    return figure(
        svg_dev_test(rows),
        f"Development against test split for each pipeline. The U-Net pipelines keep their "
        f"development numbers on the test animals; the CatBoost pipelines keep their "
        f"sensitivity, but their false alarms rise. Run {short(src.summary_run)}.",
    )


def block_fig_postprocessing(src: Sources) -> str:
    pts = []
    for fam, chosen, prov_p, frozen_p in (
        ("unet", "c27", C27_PROV, C27),
        ("catboost", "c26", C26_PROV, C26),
    ):
        d0 = two_by_two_row(src, fam, "chosen", "provisional")
        d1 = two_by_two_row(src, fam, "chosen", "nested")
        pts.append(
            {
                "family": fam,
                "name": f"{FAMILY[fam]} {chosen}",
                "set": "development",
                "s0": d0["event_sensitivity_mean"],
                "fa0": d0["false_alarms_per_hour_mean"],
                "s1": d1["event_sensitivity_mean"],
                "fa1": d1["false_alarms_per_hour_mean"],
            }
        )
        s0, s1 = (
            side(src, prov_p, "event_sensitivity"),
            side(src, frozen_p, "event_sensitivity"),
        )
        f0, f1 = (
            side(src, prov_p, "false_alarms_per_hour"),
            side(src, frozen_p, "false_alarms_per_hour"),
        )
        pts.append(
            {
                "family": fam,
                "name": f"{FAMILY[fam]} {chosen}",
                "set": "test",
                "s0": s0["test_mean"],
                "fa0": f0["test_mean"],
                "s1": s1["test_mean"],
                "fa1": f1["test_mean"],
            }
        )
    s2 = config.WRITEUP_STAGE2_SUMMARIES
    return figure(
        svg_postprocessing(pts),
        f"The frozen setting trades a little sensitivity for far fewer false alarms, in both "
        f"families and on both sets of animals. Development: nested results, runs "
        f"{short(s2['unet'])} and {short(s2['catboost'])}; test: run {short(src.summary_run)}.",
    )


def block_fig_test_excerpt(src: Sources, ex: Excerpt) -> str:
    svg = svg_excerpt(
        ex,
        "One minute of a test recording (illustrative)",
        f"Illustrative excerpt of test recording {ex.recording_id}: signal with annotated events, then the CatBoost c26 and U-Net c27 traces with their predicted events; false alarms marked.",
    )
    return figure(
        svg,
        f"Illustrative, not evidence. Rule fixed before the figure was first drawn: take the "
        f"test animal with the lower median CatBoost c26 false-alarm rate ({ex.animal_id}), "
        f"and in its recording the first whole minute that holds at least one annotated event "
        f"and at least one CatBoost c26 false alarm. Grey bands: annotated events. Each trace is "
        f"shown after its pipeline's smoothing, with its onset and continuation thresholds; "
        f"coloured bars are predicted events and black ticks under them are the predicted events "
        f"the scorer counts as false alarms. Traces: refit runs "
        f"{short(src.refit_runs['catboost-c26-seed0'])} and {short(src.refit_runs['unet-c27-seed0'])}; "
        f"events match the logged pipeline runs {short(src.pipeline_runs[C26])} and "
        f"{short(src.pipeline_runs[C27])}.",
    )


def block_fig_event_formation(src: Sources, ex: Excerpt) -> str:
    rec = src.recipes["unet-c27"]
    svg = svg_excerpt(
        ex,
        "Event formation, step by step (U-Net c27, frozen setting)",
        f"Illustrative excerpt of training recording {ex.recording_id}: signal, U-Net c27 trace, smoothing and hysteresis, merge gap and minimum duration, ending in the predicted events.",
    )
    return figure(
        svg,
        f"Illustrative. Rule fixed before the figure was first drawn: the U-Net c27 "
        f"out-of-fold trace of {config.FINAL_REHEARSAL_FOLD} (the rehearsal fold), its first "
        f"recording, and the first whole minute that holds an annotated event and in which the "
        f"provisional and frozen settings give different numbers of events. Row 1 shows the "
        f"provisional setting's events (one 0.5 threshold); rows 2&ndash;4 apply the frozen "
        f"setting one step at a time. Grey bands: annotated events. Trace from run "
        f"{short(rec['source_run_id'])} (fold {config.FINAL_REHEARSAL_FOLD}); frozen setting "
        f"from run {short(rec['stage2_run_id'])}.",
    )


# --- assembly --------------------------------------------------------------------------------


# --- standalone figures (README) -------------------------------------------------------

LIGHT = {
    "--bg": "#fbfcfd",
    "--ink": "#0f151c",
    "--ink-2": "#495868",
    "--ink-3": "#78889a",
    "--signal": "#2a78d6",
    "--ember": "#c25219",
}
"""The light theme of ``docs/style.css``, inlined: an SVG shown as an image cannot read it."""


def standalone(svg: Svg) -> str:
    """A self-contained SVG file: literal colours on an opaque card, readable on any theme."""
    body = "\n".join(f"    {p}" for p in svg.parts)
    body = re.sub(r"var\((--[a-z0-9-]+)\)", lambda m: LIGHT[m.group(1)], body)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg.width}" height="{svg.height}" '
        f'viewBox="0 0 {svg.width} {svg.height}" role="img" aria-label="{esc(svg.label)}">\n'
        f'  <rect width="{svg.width}" height="{svg.height}" rx="8" fill="{LIGHT["--bg"]}"></rect>\n'
        f'  <g color="{LIGHT["--ink-2"]}">\n{body}\n  </g>\n</svg>\n'
    )


def build_figures(src: Sources) -> dict[str, str]:
    """Every standalone figure file, by name under ``FIGURES``."""
    return {"test-per-animal.svg": standalone(_per_animal_figure(src))}


def build_blocks(src: Sources) -> dict[str, dict[str, str]]:
    """Every generated block, by page and block name."""
    test_ex = split_excerpt(src)
    form_ex = formation_excerpt(src)
    return {
        "index": {
            "facts": block_facts(src),
            "headline": block_headline(src),
            "findings": block_findings(src),
            "fig-per-animal": block_fig_per_animal(src),
        },
        "pipeline": {
            "fig-event-formation": block_fig_event_formation(src, form_ex),
            "scoring-table": block_scoring_table(),
            "frozen-settings": block_frozen_settings(src),
        },
        "results": {
            "side-by-side": block_side_by_side(src),
            "fig-dev-test": block_fig_dev_test(src),
            "burden": block_burden(src),
            "comparisons-test": block_comparisons_test(src),
            "comparisons-dev": block_comparisons_dev(src),
            "fig-postprocessing": block_fig_postprocessing(src),
            "seed-spread": block_seed_spread(src),
            "fig-test-excerpt": block_fig_test_excerpt(src, test_ex),
            "context": block_context(src),
        },
    }


def apply_blocks(
    pages: dict[str, str], blocks: dict[str, dict[str, str]]
) -> dict[str, str]:
    """New page texts; every block a page holds must be built, and vice versa."""
    out = {}
    for name, html in pages.items():
        have = set(block_names(html))
        built = set(blocks.get(name, {}))
        if have != built:
            raise KeyError(
                f"{name}.html blocks {sorted(have)} but built {sorted(built)}"
            )
        for b, content in blocks.get(name, {}).items():
            html = replace_block(html, b, content)
        out[name] = html
    return out
