"""Generate the 'AUPRC is blind to time order' figure for docs/search-strategy.html.

A 60 s toy recording with one annotated seizure. Trace A and trace B hold exactly the same
window probabilities: B is A with values moved in time, only ever between windows of the
same label. AUPRC sees only (probability, label) pairs, so it is identical by construction.
Both traces go through the project's own event formation and scoring, so the event
numbers in the figure are what the pipeline would report.

Schematic data, not recordings. Run: uv run python experiments/make_search_schematic.py
"""

import re
import sys

import numpy as np

from mouse_seizure import config
from mouse_seizure.events import form_events, trace_on_grid
from mouse_seizure.scoring import animal_metrics, score_recording

PAGE = config.ROOT / "docs" / "search-strategy.html"
MARK = re.compile(
    r"(<!-- figure:auprc-time -->\n).*?(\n\s*<!-- /figure:auprc-time -->)", re.DOTALL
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


def main() -> int:
    svg, sa, sb = figure()
    for name, s in (("A", sa), ("B", sb)):
        print(
            f"{name}: auprc={s['auprc']:.6f} events={s['pred'].round(1).tolist()} "
            f"sens={s['event_sensitivity']:.2f} fa={s['false_alarms_per_hour'] * s['hours']:.0f} "
            f"f1={s['event_f1']:.2f}"
        )
    if not PAGE.is_file():
        print(f"{PAGE} not found; figure not written")
        return 1
    html = PAGE.read_text()
    if not MARK.search(html):
        print("figure markers not found in the page")
        return 1
    PAGE.write_text(MARK.sub(lambda m: m.group(1) + svg + m.group(2), html))
    print(f"wrote figure into {PAGE.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
