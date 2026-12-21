"""Generate the figures in docs/search-strategy.html.

1. "AUPRC is blind to time order" (markers ``figure:auprc-time``). A 60 s toy recording with one annotated seizure. Trace A and trace B hold exactly the same
window probabilities: B is A with values moved in time, only ever between windows of the
same label. AUPRC sees only (probability, label) pairs, so it is identical by construction.
Both traces go through the project's own event formation and scoring, so the event
numbers in the figure are what the pipeline would report.

Schematic data, not recordings.

2. "Search history" (markers ``figure:search-history``): score by configuration number,
read from the stage-1 Optuna study. Complete configurations are dots, pruned ones are
hollow at their running mean when stopped, failed or interrupted ones are crosses below the
axis. The defaults configuration and the top 3 are labelled. If the study does not exist
yet, the markers keep their placeholder.

3. "Stage-2 thresholds" (markers ``figure:stage2-threshold``): mean event F1 over the 8
animals against the onset threshold, one line per stage-2 candidate, each point the best
over the other post-processing parameters among the settings within the bridge cap (a
selected maximum). Read from the latest stage-2 summary run's candidate score tables in
MLflow. If no summary run exists, the markers keep their placeholder.

4. "U-Net stage-2 thresholds" (markers ``figure:unet-stage2-threshold``, feature 007): the
same figure for the U-Net's stage-2 candidates, with configuration 27 and the untuned
U-Net highlighted.

Run: uv run python experiments/make_search_figures.py
"""

import dataclasses
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import optuna
import polars as pl
from mlflow.tracking import MlflowClient

from mouse_seizure import config, search, stage2
from mouse_seizure.events import form_events, trace_on_grid
from mouse_seizure.scoring import animal_metrics, score_recording

PAGE = config.ROOT / "docs" / "search-strategy.html"


def marker(name: str) -> re.Pattern:
    return re.compile(
        rf"(<!-- figure:{name} -->\n).*?(\n\s*<!-- /figure:{name} -->)", re.DOTALL
    )


DURATION_S = 60.0
SEIZURE = (20.0, 35.0)
DIP, BLIP = 0.2, 0.75


def toy_traces() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Window starts, labels, trace A, trace B, and which windows were moved."""
    starts = np.arange(0.0, DURATION_S - config.WINDOW_S + 1e-9, config.STEP_S)
    overlap = np.clip(
        np.minimum(starts + config.WINDOW_S, SEIZURE[1])
        - np.maximum(starts, SEIZURE[0]),
        0,
        None,
    )
    labels = (overlap > config.WINDOW_S / 2).astype(np.int8)

    rng = np.random.default_rng(0)
    a = np.where(labels == 1, 0.85, 0.08) + rng.normal(0, 0.03, len(starts))
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)

    # A: dips and blips are isolated, so the grid average smooths them away.
    dips_a = pos[[1, 5, 9, 13, 17, 21, 24, 27]]
    blips_a = neg[[6, 16, 26, 60, 70, 80]]
    a[dips_a], a[blips_a] = DIP, BLIP

    # B: the same values, gathered into runs. Seizure values only swap with seizure values,
    # non-seizure values only with non-seizure values.
    dips_b = np.r_[pos[7:11], pos[18:22]]
    blips_b = neg[np.flatnonzero(starts[neg] >= 46.0)[:6]]
    b = a.copy()
    for src, dst in ((dips_a, dips_b), (blips_a, blips_b)):
        moved = np.union1d(src, dst)
        fill = b[np.setdiff1d(moved, src)]  # ordinary values displaced by the run
        b[dst] = a[src]
        b[np.setdiff1d(src, dst)] = fill[: len(np.setdiff1d(src, dst))]

    for cls in (0, 1):  # identical (probability, label) multisets
        assert np.array_equal(np.sort(a[labels == cls]), np.sort(b[labels == cls]))
    return (
        starts,
        labels,
        a,
        b,
        (np.union1d(dips_a, blips_a), np.union1d(dips_b, blips_b)),
    )


def score(starts, labels, p) -> dict:
    pred = form_events(starts, p, DURATION_S)
    counts = score_recording(np.array([SEIZURE]), pred, DURATION_S)
    m = animal_metrics([counts], labels, p)
    return {"pred": pred, **m}


def panel(y0, title, starts, p, moved, stats) -> str:
    x0, x1, h = 60.0, 700.0, 110.0
    sx = (x1 - x0) / DURATION_S

    def X(t):
        return x0 + t * sx

    def Y(v):
        return y0 + 44 + (1 - v) * h

    grid = trace_on_grid(starts, p, DURATION_S)
    tg = (np.arange(len(grid)) + 0.5) / config.TRACE_FS
    line = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(tg, grid))
    centers = starts + config.WINDOW_S / 2
    dots = "\n".join(
        f'<circle cx="{X(c):.1f}" cy="{Y(v):.1f}" r="{2.6 if i in moved else 1.8}" '
        f'fill="{"var(--ember)" if i in moved else "currentColor"}" '
        f'opacity="{1 if i in moved else 0.45}"></circle>'
        for i, (c, v) in enumerate(zip(centers, p))
    )
    events = "\n".join(
        f'<rect x="{X(a):.1f}" y="{y0 + 164}" width="{(b - a) * sx:.1f}" height="9" rx="2" '
        f'fill="var(--ink)"></rect>'
        for a, b in stats["pred"]
    )
    summary = (
        f"AUPRC {stats['auprc']:.3f} · {int(stats['n_pred_events'])} predicted "
        f"event{'s' if stats['n_pred_events'] != 1 else ''} · "
        f"false alarms {stats['false_alarms_per_hour'] * stats['hours']:.0f} · "
        f"event F1 {stats['event_f1']:.2f}"
    )
    return f"""
          <text x="{x0}" y="{y0 + 12}" font-family="Archivo, sans-serif" font-size="14"
                font-weight="600" fill="var(--ink)">{title}</text>
          <text x="{x0}" y="{y0 + 30}" font-family="IBM Plex Mono, monospace"
                font-size="11.5" fill="var(--ink-2)">{summary}</text>
          <rect x="{X(SEIZURE[0]):.1f}" y="{y0 + 44}" width="{(SEIZURE[1] - SEIZURE[0]) * sx:.1f}"
                height="{h}" fill="var(--signal-dim)"></rect>
          <line x1="{x0}" y1="{Y(0.5):.1f}" x2="{x1}" y2="{Y(0.5):.1f}" stroke="currentColor"
                stroke-dasharray="4 3" opacity="0.6"></line>
          <text x="{x0 - 8}" y="{Y(0.5) + 4:.1f}" text-anchor="end" font-family="IBM Plex Mono, monospace"
                font-size="10" fill="currentColor">0.5</text>
          <text x="{x0 - 8}" y="{Y(1) + 4:.1f}" text-anchor="end" font-family="IBM Plex Mono, monospace"
                font-size="10" fill="currentColor">1</text>
          <text x="{x0 - 8}" y="{Y(0) + 4:.1f}" text-anchor="end" font-family="IBM Plex Mono, monospace"
                font-size="10" fill="currentColor">0</text>
          <line x1="{x0}" y1="{Y(0):.1f}" x2="{x1}" y2="{Y(0):.1f}" stroke="currentColor" opacity="0.35"></line>
          <text x="{X(SEIZURE[0]) + 5:.1f}" y="{Y(0) - 6:.1f}" font-family="IBM Plex Mono, monospace"
                font-size="10" fill="var(--signal)">annotated seizure</text>
{dots}
          <polyline points="{line}" fill="none" stroke="var(--signal)" stroke-width="1.8"></polyline>
{events}
          <text x="{x0 - 8}" y="{y0 + 172}" text-anchor="end" font-family="IBM Plex Mono, monospace"
                font-size="10" fill="currentColor">events</text>"""


def figure() -> tuple[str, dict, dict]:
    starts, labels, a, b, (moved_a, moved_b) = toy_traces()
    sa, sb = score(starts, labels, a), score(starts, labels, b)
    assert sa["auprc"] == sb["auprc"]
    x0, sx = 60.0, 640.0 / DURATION_S
    ticks = "\n".join(
        f'<text x="{x0 + t * sx:.1f}" y="410" text-anchor="middle" '
        f'font-family="IBM Plex Mono, monospace" font-size="10" fill="currentColor">{t:.0f} s</text>'
        for t in range(0, 61, 10)
    )
    svg = f"""        <svg viewBox="0 0 720 420" role="img"
             aria-label="Two traces with identical window probabilities in different time order. Trace A, with isolated low and high values, gives one predicted event matching the annotated seizure. Trace B, with the same values gathered into runs, splits the seizure into fragments and adds a false alarm. AUPRC is identical for both.">
{panel(0, "A · values as the model ordered them", starts, a, set(moved_a), sa)}
{panel(204, "B · the same values, moved in time", starts, b, set(moved_b), sb)}
{ticks}
        </svg>"""
    return svg, sa, sb


MONO = 'font-family="IBM Plex Mono, monospace"'


def load_study() -> optuna.Study | None:
    path = config.OPTUNA_DIR / f"{config.STAGE1.study_name}.db"
    if not path.is_file():
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.load_study(
        study_name=config.STAGE1.study_name, storage=f"sqlite:///{path}"
    )


def history_points(study: optuna.Study) -> list[tuple[int, str, float | None]]:
    """(configuration, status, score) per finished configuration.

    Pruned configurations score at their last reported running mean.
    """
    points = []
    for t in study.trials:
        st = search.status(t)
        if st == "complete":
            points.append((t.number, st, float(t.value)))
        elif st == "pruned":
            iv = t.intermediate_values
            points.append((t.number, st, float(iv[max(iv)]) if iv else None))
        elif st in ("failed", "interrupted"):
            points.append((t.number, st, None))
    return points


def history_figure(study: optuna.Study) -> tuple[str, str]:
    """The SVG and a one-line summary."""
    pts = history_points(study)
    scored = [v for _, _, v in pts if v is not None]
    if not scored:
        raise ValueError("the study has no scored configurations yet")
    best = search.top(study, config.STAGE1.n_final)
    rank = {t.number: i + 1 for i, t in enumerate(best)}
    defaults = next(
        (t for t in study.trials if t.user_attrs.get("role") == "defaults"), None
    )
    d_score = defaults.value if defaults is not None else None

    n = max(c for c, _, _ in pts) + 1
    x0, x1, y_top, y_bot, y_fail = 60.0, 700.0, 46.0, 236.0, 258.0
    lo = math.floor(min(scored) * 100) / 100 - 0.01
    hi = math.ceil(max(scored) * 100) / 100

    def X(c: float) -> float:
        return x0 + (c + 0.5) * (x1 - x0) / n

    def Y(v: float) -> float:
        return y_bot - (v - lo) / (hi - lo) * (y_bot - y_top)

    parts = []
    step = 0.01 if hi - lo <= 0.06 else 0.02 if hi - lo <= 0.12 else 0.05
    for k in range(math.ceil(lo / step), math.floor(hi / step) + 1):
        v = k * step
        parts.append(
            f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="currentColor" '
            f'opacity="0.15"></line>\n'
            f'<text x="{x0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" {MONO} font-size="10" '
            f'fill="currentColor">{v:.2f}</text>'
        )
    if d_score is not None:
        parts.append(
            f'<line x1="{x0}" y1="{Y(d_score):.1f}" x2="{x1}" y2="{Y(d_score):.1f}" '
            f'stroke="var(--ember)" stroke-dasharray="4 3" opacity="0.8"></line>'
        )

    running, best_so_far = [], -math.inf
    for c, st, v in sorted(pts):
        if st == "complete" and v > best_so_far:
            best_so_far = v
        if best_so_far > -math.inf:
            running.append(
                f"{X(c - 0.5):.1f},{Y(best_so_far):.1f} {X(c + 0.5):.1f},{Y(best_so_far):.1f}"
            )
    if running:
        parts.append(
            f'<polyline points="{" ".join(running)}" fill="none" stroke="var(--signal)" '
            f'stroke-width="1.4" opacity="0.7"></polyline>'
        )

    for c, st, v in pts:
        x = X(c)
        if v is None:
            parts.append(
                f'<path d="M{x - 4:.1f},{y_fail - 4:.1f} l8,8 m0,-8 l-8,8" stroke="currentColor" '
                f'stroke-width="1.5" opacity="0.7"></path>'
            )
            continue
        y = Y(v)
        if st == "pruned":
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="none" stroke="currentColor" '
                f'stroke-width="1.2" opacity="0.6"></circle>'
            )
            continue
        colour = (
            "var(--ember)"
            if defaults is not None and c == defaults.number
            else "var(--signal)"
            if c in rank
            else "currentColor"
        )
        r = 4.6 if c in rank or colour == "var(--ember)" else 3.4
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{colour}"></circle>'
        )
        if c in rank:
            parts.append(
                f'<text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" {MONO} font-size="11" '
                f'font-weight="600" fill="var(--signal)">{rank[c]}</text>'
            )

    tick_every = 5 if n <= 60 else 10
    for c in range(0, n, tick_every):
        parts.append(
            f'<text x="{X(c):.1f}" y="284" text-anchor="middle" {MONO} font-size="10" '
            f'fill="currentColor">{c}</text>'
        )
    parts.append(
        f'<text x="{x0 - 8}" y="{y_fail + 4}" text-anchor="end" {MONO} font-size="10" '
        f'fill="currentColor">failed</text>'
    )
    parts.append(
        f'<line x1="{x0}" y1="{y_bot + 8}" x2="{x1}" y2="{y_bot + 8}" stroke="currentColor" '
        f'opacity="0.35"></line>'
    )

    counts = {s: sum(1 for _, st, _ in pts if st == s) for s in ("complete", "pruned")}
    n_fail = sum(1 for _, _, v in pts if v is None)
    top_txt = ", ".join(
        f"{i + 1}: config {t.number} ({t.value:.4f})" for i, t in enumerate(best)
    )
    summary = (
        f"{len(pts)} configurations · {counts['complete']} complete · {counts['pruned']} pruned"
        f" · {n_fail} failed or interrupted"
    )
    title = f"top {len(best)}: {top_txt}"
    if d_score is not None:
        title += f" · defaults {d_score:.4f}"
    svg = f"""        <svg viewBox="0 0 720 300" role="img"
             aria-label="Stage-1 search history: mean per-animal AUPRC by configuration number. {summary}. {title}.">
          <text x="{x0}" y="14" font-family="Archivo, sans-serif" font-size="14"
                font-weight="600" fill="var(--ink)">{summary}</text>
          <text x="{x0}" y="32" {MONO} font-size="11.5" fill="var(--ink-2)">{title}</text>
{chr(10).join("          " + p for p in parts)}
          <text x="{(x0 + x1) / 2}" y="298" text-anchor="middle" {MONO} font-size="10"
                fill="var(--ink-3)">configuration number</text>
        </svg>"""
    return svg, f"{summary}; {title}"


# --- 3. stage-2 threshold figure (004 research R13) ----------------------------------

STAGE2_COLOURS = {"c26": "var(--signal)", "untuned": "var(--ember)"}
UNET_STAGE2_COLOURS = {"c27": "var(--signal)", "untuned": "var(--ember)"}


def load_stage2(
    definition: stage2.Stage2Definition | None = None,
) -> tuple[str, dict[str, pl.DataFrame], dict, list] | None:
    """The latest stage-2 summary run of a family (CatBoost by default), each candidate's
    score table restricted to the settings a fold could choose (the summary's bridge cap,
    FR-004b), the selection and the grid the runs logged."""
    d = definition or stage2.catboost_definition()
    if not (config.MLFLOW_DIR / "mlflow.db").is_file():
        return None
    mlflow.set_tracking_uri(f"sqlite:///{config.MLFLOW_DIR / 'mlflow.db'}")
    exp = mlflow.get_experiment_by_name(d.params.experiment)
    if exp is None:
        return None
    runs = MlflowClient().search_runs(
        [exp.experiment_id],
        filter_string="tags.run_kind = 'stage2_summary'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    summary = runs[0]
    with tempfile.TemporaryDirectory() as tmp:
        selection = json.loads(
            Path(
                mlflow.artifacts.download_artifacts(
                    run_id=summary.info.run_id,
                    artifact_path="selection.json",
                    dst_path=tmp,
                )
            ).read_text()
        )
        definition = json.loads(
            Path(
                mlflow.artifacts.download_artifacts(
                    run_id=summary.data.params[f"stage2.{d.params.reference}"],
                    artifact_path="setting_grid.json",
                    dst_path=tmp,
                )
            ).read_text()
        )
        tables = {}
        for c in d.candidates:
            run_id = summary.data.params[f"stage2.{c.name}"]
            dst = Path(tmp) / c.name
            dst.mkdir()
            tables[c.name] = pl.read_parquet(
                mlflow.artifacts.download_artifacts(
                    run_id=run_id,
                    artifact_path="score_table.parquet",
                    dst_path=str(dst),
                )
            )
    grid = stage2.setting_grid(definition)
    cap = summary.data.params.get("bridge_cap_s")
    if cap is not None:
        params = dataclasses.replace(d.params, bridge_cap_s=float(cap))
        allowed = stage2.selectable_ids(grid, params)
        tables = {
            n: t.filter(pl.col("setting_id").is_in(allowed)) for n, t in tables.items()
        }
    return summary.info.run_id, tables, selection, grid


def threshold_curves(
    tables: dict[str, pl.DataFrame], grid_list: list
) -> dict[str, list[tuple[float, float]]]:
    """Per candidate: (onset, best mean event F1 over the other parameters, among the
    settings in ``tables``)."""
    grid = stage2.grid_frame(grid_list)
    out = {}
    for name, table in tables.items():
        means = (
            table.group_by("setting_id")
            .agg(pl.col("event_f1").mean())
            .join(grid, on="setting_id")
            .group_by("onset")
            .agg(pl.col("event_f1").max())
            .sort("onset")
        )
        out[name] = list(
            zip(means["onset"].to_list(), means["event_f1"].to_list(), strict=True)
        )
    return out


def stage2_figure(
    tables: dict[str, pl.DataFrame],
    selection: dict,
    run_id: str,
    grid: list,
    colours: dict[str, str] = STAGE2_COLOURS,
    clip: str = "stage2-plot",
    label: str = "Stage-2",
) -> tuple[str, str]:
    """The SVG and a one-line summary. ``colours`` highlights the reference and the
    untuned candidate, in that order; ``clip`` must be unique on the page.

    The y axis starts 0.15 below the lowest candidate peak, so the region where the
    candidates differ is readable. Lines that fall below it are clipped, and their end
    labels give the value at the highest onset.
    """
    curves = threshold_curves(tables, grid)
    values = [v for pts in curves.values() for _, v in pts]
    peaks_all = [max(v for _, v in pts) for pts in curves.values()]
    x0, x1, y_top, y_bot = 60.0, 640.0, 50.0, 330.0
    step = 0.05
    lo = max(0.0, math.floor((min(peaks_all) - 0.15) / step) * step)
    hi = math.ceil(max(values) / step) * step

    t_lo = math.floor(min(g.onset for g in grid) * 10) / 10

    def X(t: float) -> float:
        return x0 + (t - t_lo) / (1.0 - t_lo) * (x1 - x0)

    def Y(v: float) -> float:
        return y_bot - (v - lo) / (hi - lo) * (y_bot - y_top)

    parts = [
        (
            f'<clipPath id="{clip}"><rect x="{x0}" y="{y_top - 4}" '
            f'width="{x1 - x0 + 4}" height="{y_bot - y_top + 4}"></rect></clipPath>'
        )
    ]
    for k in range(round(lo / step), round(hi / step) + 1):
        v = k * step
        parts.append(
            f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="currentColor" '
            f'opacity="0.15"></line>\n'
            f'<text x="{x0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" {MONO} font-size="10" '
            f'fill="currentColor">{v:.2f}</text>'
        )
    for t in [k / 10 for k in range(round(t_lo * 10), 11)]:
        parts.append(
            f'<text x="{X(t):.1f}" y="{y_bot + 20}" text-anchor="middle" {MONO} font-size="10" '
            f'fill="currentColor">{t:.1f}</text>'
        )
    parts.append(
        f'<line x1="{X(0.5):.1f}" y1="{y_top}" x2="{X(0.5):.1f}" y2="{y_bot}" stroke="currentColor" '
        f'stroke-dasharray="4 3" opacity="0.6"></line>\n'
        f'<text x="{X(0.5) + 5:.1f}" y="{y_bot - 6}" {MONO} font-size="10" fill="var(--ink-2)">'
        f"provisional 0.5</text>"
    )
    labels = []
    # Grey lines first, so the highlighted ones are drawn on top.
    for name, pts in sorted(curves.items(), key=lambda kv: kv[0] in colours):
        colour = colours.get(name, "currentColor")
        opacity = "1" if name in colours else "0.45"
        width = "2" if name in colours else "1.2"
        line = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in pts)
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="{width}" '
            f'opacity="{opacity}" clip-path="url(#{clip})"></polyline>'
        )
        best_t, best_v = max(pts, key=lambda p: (p[1], -p[0]))
        parts.append(
            f'<circle cx="{X(best_t):.1f}" cy="{Y(best_v):.1f}" r="3.4" fill="{colour}" '
            f'opacity="{opacity}"></circle>'
        )
        end = pts[-1][1]
        text = name if end >= lo else f"{name} ↓{end:.2f}"
        labels.append([min(Y(end), y_bot) + 4, -end, text, colour, opacity])
    labels.sort()
    for i in range(1, len(labels)):  # keep end labels at least 12 px apart
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 12)
    labels[-1][0] = min(labels[-1][0], y_bot + 4)  # none below the plot floor
    for i in range(len(labels) - 2, -1, -1):
        labels[i][0] = min(labels[i][0], labels[i + 1][0] - 12)
    for y, _, name, colour, opacity in labels:
        parts.append(
            f'<text x="{X(0.99) + 8:.1f}" y="{y:.1f}" {MONO} font-size="10.5" '
            f'fill="{colour}" opacity="{opacity}">{name}</text>'
        )

    chosen = selection["chosen"]
    fs = selection["frozen_setting"]
    ref, untuned = colours
    peaks = {n: max(curves[n], key=lambda p: (p[1], -p[0])) for n in (ref, untuned)}
    summary = (
        f"peaks: {ref} {peaks[ref][1]:.3f} at onset {peaks[ref][0]:.2f}, {untuned} "
        f"{peaks[untuned][1]:.3f} at {peaks[untuned][0]:.2f} · chosen: {chosen}, "
        f"onset {fs['onset']:.2f}"
    )
    svg = f"""        <svg viewBox="0 0 740 380" role="img"
             aria-label="{label}: mean event F1 over 8 animals against onset threshold, best over the other post-processing parameters within the bridge cap, one line per candidate. {summary}. Summary run {run_id}.">
          <text x="{x0}" y="14" font-family="Archivo, sans-serif" font-size="14"
                font-weight="600" fill="var(--ink)">Mean event F1 by onset threshold (best selectable setting; selected maxima)</text>
          <text x="{x0}" y="32" {MONO} font-size="11.5" fill="var(--ink-2)">{summary}</text>
{chr(10).join("          " + p for p in parts)}
          <text x="{(x0 + x1) / 2}" y="372" text-anchor="middle" {MONO} font-size="10"
                fill="var(--ink-3)">onset threshold</text>
        </svg>"""
    return svg, summary


def write_figure(html: str, name: str, svg: str) -> str:
    pattern = marker(name)
    if not pattern.search(html):
        raise ValueError(f"figure:{name} markers not found in the page")
    return pattern.sub(lambda m: m.group(1) + svg + m.group(2), html)


def main() -> int:
    svg, sa, sb = figure()
    for name, s in (("A", sa), ("B", sb)):
        print(
            f"{name}: auprc={s['auprc']:.6f} events={s['pred'].round(1).tolist()} "
            f"sens={s['event_sensitivity']:.2f} fa={s['false_alarms_per_hour'] * s['hours']:.0f} "
            f"f1={s['event_f1']:.2f}"
        )
    if not PAGE.is_file():
        print(f"{PAGE} not found; figures not written")
        return 1
    html = write_figure(PAGE.read_text(), "auprc-time", svg)
    study = load_study()
    if study is None:
        print("no stage-1 study yet; search-history placeholder kept")
    else:
        history, line = history_figure(study)
        html = write_figure(html, "search-history", history)
        print(f"search history: {line}")
    found = load_stage2()
    if found is None:
        print("no stage-2 summary run yet; stage2-threshold placeholder kept")
    else:
        run_id, tables, selection, grid = found
        svg2, line2 = stage2_figure(tables, selection, run_id, grid)
        html = write_figure(html, "stage2-threshold", svg2)
        print(f"stage-2 thresholds (summary run {run_id}): {line2}")
    found = load_stage2(stage2.unet_definition())
    if found is None or not marker("unet-stage2-threshold").search(html):
        print("no U-Net stage-2 summary run or no marker yet; placeholder kept")
    else:
        run_id, tables, selection, grid = found
        svg3, line3 = stage2_figure(
            tables,
            selection,
            run_id,
            grid,
            UNET_STAGE2_COLOURS,
            "unet-stage2-plot",
            "U-Net stage 2",
        )
        html = write_figure(html, "unet-stage2-threshold", svg3)
        print(f"U-Net stage-2 thresholds (summary run {run_id}): {line3}")
    PAGE.write_text(html)
    print(f"wrote figures into {PAGE.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
