"""Per-fold feature screening (002 research R3, R4; FR-007 to FR-009).

Screening is feature selection, not artifact handling. For each training animal of a fold:
1. Draw a locally matched sample. Each event's middle window is paired with one
   non-seizure window 10-60 s from that event, so slow drifts in state cancel.
2. Run tsfresh's relevance test (Mann-Whitney U per feature, Benjamini-Yekutieli FDR).

A candidate is selected if it is relevant in at least ``min_votes`` of the 7 training
animals. Drift probes run alongside as controls; a probe reaching the vote threshold is a
finding.

Why local matching: in a pilot on the real windows, unmatched sampling let slowly
drifting noise pass the vote, because seizures cluster in time. Local matching rejected
all five probes.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from tsfresh.feature_selection.relevance import calculate_relevance_table

from mouse_seizure import config
from mouse_seizure.loao import Fold, GroupFold

BASE = ("recording_id", "animal_id", "start_s", "label")
PROBE_PREFIX = "probe_drift_"


@dataclass(frozen=True)
class Screening:
    table: pl.DataFrame
    """Long format: one row per (training animal, candidate or probe)."""
    selection: pl.DataFrame
    """One row per candidate: feature, votes, selected."""
    selected: tuple[str, ...]
    probe_failures: int


def _rng(recording_id: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{recording_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def matched_sample(table: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Matched pairs for one recording, with drift-probe columns appended."""
    rng = (
        _rng(table["recording_id"][0], seed)
        if table.height
        else np.random.default_rng(0)
    )
    label = table["label"].to_numpy()
    edges = np.flatnonzero(np.diff(np.concatenate(([0], label, [0]))))
    on, off = edges[::2], edges[1::2]  # run = windows on..off-1

    lo, hi = (round(s / config.STEP_S) for s in config.SCREENING.match_window_s)
    rows = []
    for a, b in zip(on, off):
        last = b - 1
        cand = np.r_[np.arange(a - hi, a - lo + 1), np.arange(last + lo, last + hi + 1)]
        cand = cand[(cand >= 0) & (cand < len(label))]
        cand = cand[label[cand] == 0]
        if len(cand):
            rows += [(a + b - 1) // 2, int(rng.choice(cand))]

    probes = {}
    for i in range(config.SCREENING.n_probes):
        walk = np.cumsum(rng.normal(size=table.height))
        sd = walk.std()
        probes[f"{PROBE_PREFIX}{i}"] = (walk - walk.mean()) / sd if sd > 0 else walk
    out = table.with_columns(pl.Series(k, v) for k, v in probes.items())
    return out[rows] if rows else out.clear()


def _test_animal(
    sample: pl.DataFrame, cols: list[str]
) -> dict[str, tuple[float, bool, bool]]:
    """``feature -> (p_value, relevant, constant)`` for one animal's matched sample."""
    X = sample.select(cols).to_pandas()
    constant = {c for c in cols if X[c].nunique() <= 1}
    tested = [c for c in cols if c not in constant]
    results = {c: (float("nan"), False, True) for c in constant}
    y = pd.Series(sample["label"].to_numpy(), index=X.index)
    if tested and y.nunique() == 2:
        tab = calculate_relevance_table(
            X[tested], y, fdr_level=config.SCREENING.fdr_level, n_jobs=0
        )
        for c in tested:
            results[c] = (
                float(tab.loc[c, "p_value"]),
                bool(tab.loc[c, "relevant"]),
                False,
            )
    else:
        results.update({c: (float("nan"), False, False) for c in tested})
    return results


def screen_fold(
    fold: Fold | GroupFold, training_tables: dict[str, list[pl.DataFrame]]
) -> Screening:
    """Screen the candidates for one fold, from its training animals only.

    Works for an 8-fold LOAO ``Fold`` and for a search ``GroupFold`` alike.
    """
    leaked = [a for a in fold.held_out if a in training_tables]
    if leaked:
        raise ValueError(
            f"fold {fold.name}: the evaluation animal(s) {', '.join(leaked)} "
            "must not be screened"
        )
    if set(training_tables) != set(fold.training_animals):
        raise ValueError(f"fold {fold.name}: unexpected training animals")

    rows = []
    candidates: list[str] = []
    for animal in sorted(training_tables):
        tables = [t for t in training_tables[animal] if t.height]
        sample = pl.concat([matched_sample(t, config.SCREENING.seed) for t in tables])
        candidates = [c for c in tables[0].columns if c not in BASE]
        probes = [c for c in sample.columns if c.startswith(PROBE_PREFIX)]
        results = _test_animal(sample, candidates + probes)
        n_pairs = int((sample["label"] == 1).sum())
        for feature, (p, relevant, constant) in results.items():
            rows.append(
                {
                    "evaluation_animal": fold.name,
                    "training_animal": animal,
                    "feature": feature,
                    "is_probe": feature.startswith(PROBE_PREFIX),
                    "constant": constant,
                    "p_value": p,
                    "relevant": relevant,
                    "n_pairs": n_pairs,
                }
            )

    table = pl.DataFrame(
        rows,
        schema={
            "evaluation_animal": pl.String,
            "training_animal": pl.String,
            "feature": pl.String,
            "is_probe": pl.Boolean,
            "constant": pl.Boolean,
            "p_value": pl.Float64,
            "relevant": pl.Boolean,
            "n_pairs": pl.Int64,
        },
    ).sort("training_animal", "is_probe", "feature")
    votes = table.group_by("feature", "is_probe").agg(
        pl.col("relevant").sum().alias("votes")
    )
    min_votes = config.SCREENING.min_votes
    probe_failures = int(
        votes.filter(pl.col("is_probe") & (pl.col("votes") >= min_votes)).height
    )

    order = {name: i for i, name in enumerate(candidates)}
    selection = (
        votes.filter(~pl.col("is_probe"))
        .select("feature", pl.col("votes").cast(pl.Int64))
        .with_columns((pl.col("votes") >= min_votes).alias("selected"))
        .sort(pl.col("feature").replace_strict(order, return_dtype=pl.Int64))
    )
    selected = tuple(selection.filter("selected")["feature"])
    if not selected:
        raise ValueError(f"fold {fold.name}: screening selected no features")
    return Screening(table, selection, selected, probe_failures)
