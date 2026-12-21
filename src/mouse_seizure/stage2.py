"""The stage-2 search: post-processing settings chosen inside LOAO (004 spec; research R4–R10).

Stage 2 fits nothing. It reads each candidate's out-of-fold traces and searches a fixed
grid of post-processing settings (thresholds, smoothing, merge gap, minimum duration) for
the best event F1 (Principle III). Every setting is scored, but a fold may choose only
a setting that bridges gaps of at most ``config.STAGE2.bridge_cap_s`` (FR-004b).

Because the traces are already out-of-fold and post-processing has nothing to fit, a
setting's score on an animal does not depend on the fold. Each setting is therefore
scored once per animal (the **score table**), and every fold's choice is read from the
rows of its 7 training animals only (nested selection, FR-010). The evaluation animal's
result under that choice is the honest number. The same choice over all 8 animals is the
frozen setting, a selected maximum.

Then one pipeline goes forward by a fixed rule (FR-013, ``RULE``), and the comparisons
are computed, each with a paired signed-rank test (Principle VIII). The post-processing
effect and the model effect are reported separately, not reduced to one word (FR-016).
"""

import hashlib
import itertools
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl
from mlflow.tracking import MlflowClient
from scipy.stats import wilcoxon

from mouse_seizure import config, loao, tracking
from mouse_seizure.events import (
    PROVISIONAL,
    PostProcessing,
    form_events,
    grid_to_events,
    hysteresis,
    smooth,
    trace_on_grid,
)
from mouse_seizure.scoring import animal_metrics, score_recording, summarise

FIELDS = ("onset", "continuation", "smooth_s", "merge_gap_s", "min_duration_s")
"""The five ``PostProcessing`` fields, in order."""
HEADLINES = ("event_sensitivity", "false_alarms_per_hour", "event_f1")
"""The two headlines and the ranking metric."""
REPORTED = (*HEADLINES, "burden_error_eph", "abs_burden_error_eph")
"""The metrics every comparison reports: the headlines, the ranking metric, and the
seizure-count error signed (bias, which cancels across animals) and absolute (each
animal's accuracy). Event F1 cannot see either (FR-016, research R4b)."""
TIE_BREAK = "lowest setting index"
RULE = (
    "Configuration 26 (c26) goes forward unless another candidate has a higher mean "
    "nested event F1 and a paired signed-rank test against configuration 26 gives "
    "p < 0.05. If several candidates qualify, the one with the highest mean goes forward."
)
"""FR-013, as decided by the owner on 2026-12-18. ``rule_text()`` produces it for any
reference; for CatBoost it returns exactly this string."""
CONTRAST_METRICS = (
    *REPORTED,
    "event_precision",
    "sample_f1",
    "sample_precision",
    "sample_recall",
    "cohen_kappa",
)
"""Metrics of the cross-model comparison (007 FR-015): every reported metric that both
families compute on the same footing. AUPRC is not one: 0.1 s bins against 2 s windows."""


# --- what differs between model families (007 research R2) ---------------------------


@dataclass(frozen=True)
class Stage2Definition:
    """Everything one family's stage 2 needs beyond the shared machinery (007 data-model
    "Stage2Definition")."""

    params: config.Stage2Params
    candidates: tuple[config.Candidate, ...]
    feature: str
    contrasts: tuple[tuple[str, str, str], ...] = ()
    """Extra nested-versus-nested comparisons: (label, candidate a, candidate b)."""
    cross_model: str | None = None
    """The other family's stage-2 summary run, compared with the chosen pipeline."""

    def __post_init__(self) -> None:
        names = [c.name for c in self.candidates]
        if self.params.reference not in names:
            raise ValueError(f"reference {self.params.reference!r} is not a candidate")
        for label, a, b in self.contrasts:
            if a not in names or b not in names:
                raise ValueError(f"contrast {label!r} names a non-candidate")
        if sum(c.configuration is None for c in self.candidates) != 1:
            raise ValueError("exactly one candidate must be the untuned run")
        ranks = [c.auprc_rank for c in self.candidates if c.configuration is not None]
        if len(set(ranks)) != len(ranks):
            raise ValueError("tuned candidates need distinct AUPRC ranks")


def catboost_definition() -> Stage2Definition:
    """Feature 004's stage 2, read from ``config`` at call time."""
    return Stage2Definition(
        params=config.STAGE2,
        candidates=config.CANDIDATES,
        feature="004-catboost-stage2-search",
        contrasts=(("class_weights", "c26", "c21"),),
    )


def unet_definition() -> Stage2Definition:
    """Feature 007's stage 2: the U-Net candidates, the same grid and cap, configuration
    27 as the reference, compared with CatBoost's chosen pipeline."""
    return Stage2Definition(
        params=config.UNET_STAGE2,
        candidates=config.UNET_CANDIDATES,
        feature="007-unet-stage2-search",
        cross_model=config.CATBOOST_STAGE2_SUMMARY,
    )


def rule_text(
    candidates: tuple[config.Candidate, ...] | None = None,
    params: config.Stage2Params | None = None,
) -> str:
    """The selection rule (004 FR-013, 007 FR-010) for the given reference."""
    cands = candidates or config.CANDIDATES
    p = params or config.STAGE2
    ref = next(c for c in cands if c.name == p.reference)
    n = ref.configuration
    return (
        f"Configuration {n} ({ref.name}) goes forward unless another candidate has a "
        "higher mean nested event F1 and a paired signed-rank test against "
        f"configuration {n} gives p < {p.alpha:g}. If several candidates qualify, the "
        "one with the highest mean goes forward."
    )


# --- the grid (research R4) ----------------------------------------------------------


def _settings(definition: dict) -> list[PostProcessing]:
    out = []
    for onset, drop, smooth_s, gap, dur in itertools.product(
        definition["onsets"],
        definition["drops"],
        definition["smooth_s"],
        definition["merge_gap_s"],
        definition["min_duration_s"],
    ):
        continuation = round(onset - drop, 2)
        if continuation < definition["min_continuation"] - 1e-12:
            continue
        out.append(
            PostProcessing(
                float(onset), continuation, float(smooth_s), float(gap), float(dur)
            )
        )
    return out


def grid_definition(params: config.Stage2Params | None = None) -> dict:
    """The value lists, continuation floor, order and size (data-model "Setting grid")."""
    p = params or config.STAGE2
    definition = {
        "onsets": list(p.onsets),
        "drops": list(p.drops),
        "min_continuation": p.min_continuation,
        "smooth_s": list(p.smooth_s),
        "merge_gap_s": list(p.merge_gap_s),
        "min_duration_s": list(p.min_duration_s),
        "continuation": "round(onset - drop, 2)",
        "order": ["onset", "drop", "smooth_s", "merge_gap_s", "min_duration_s"],
    }
    definition["size"] = len(_settings(definition))
    return definition


def grid_hash(definition: dict | None = None) -> str:
    """SHA-256 of the grid definition, logged with every stage-2 run."""
    d = definition if definition is not None else grid_definition()
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def setting_grid(definition: dict | None = None) -> list[PostProcessing]:
    """Every setting, in grid order; the list index is the ``setting_id``."""
    return _settings(definition if definition is not None else grid_definition())


def grid_frame(grid: list[PostProcessing]) -> pl.DataFrame:
    """``setting_id`` and the five fields, one row per setting."""
    return pl.DataFrame(
        {
            "setting_id": list(range(len(grid))),
            **{f: [getattr(s, f) for s in grid] for f in FIELDS},
        },
        schema={"setting_id": pl.Int64, **dict.fromkeys(FIELDS, pl.Float64)},
    )


def bridge_s(setting: PostProcessing) -> float:
    """The longest gap the setting joins: the merge gap, or half the median-filter width
    (research R4b)."""
    return max(setting.merge_gap_s, setting.smooth_s / 2)


def selectable_ids(
    grid: list[PostProcessing], params: config.Stage2Params | None = None
) -> list[int]:
    """The ``setting_id``s a fold may choose: those within the bridge cap (FR-004b)."""
    cap = (params or config.STAGE2).bridge_cap_s
    return [sid for sid, g in enumerate(grid) if bridge_s(g) <= cap + 1e-12]


def selection_hash(
    definition: dict | None = None, params: config.Stage2Params | None = None
) -> str:
    """SHA-256 of the grid hash and the bridge cap: what a summary run's choices depend
    on. Runs with the same grid hash share score tables; runs with the same selection
    hash share choices."""
    p = params or config.STAGE2
    d = {"grid_hash": grid_hash(definition), "bridge_cap_s": p.bridge_cap_s}
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def bound_flags(
    setting: PostProcessing, params: config.Stage2Params | None = None
) -> list[str]:
    """Parameters held at their largest value by the bridge cap, not by the grid
    (research R4b): the value is the largest the cap allows, and either the grid has
    larger values or the value itself bridges exactly the cap.

    No smoothing is an "off" value and is never bound.
    """
    p = params or config.STAGE2
    cap = p.bridge_cap_s + 1e-12
    flags = []
    for field, values, bridge in (
        ("merge_gap_s", p.merge_gap_s, lambda v: v),
        ("smooth_s", p.smooth_s, lambda v: v / 2),
    ):
        value = getattr(setting, field)
        allowed = [v for v in values if bridge(v) <= cap]
        if value == 0 or not allowed or value != max(allowed):
            continue
        if max(values) > value or abs(bridge(value) - p.bridge_cap_s) < 1e-9:
            flags.append(field)
    return flags


def edge_flags(
    setting: PostProcessing, params: config.Stage2Params | None = None
) -> list[str]:
    """Parameters at an outer edge of the grid (research R7), except those held there by
    the bridge cap (``bound_flags``).

    Drop 0, no smoothing and the smallest merge gap are "off" values, not edges.
    """
    p = params or config.STAGE2
    bound = bound_flags(setting, p)
    flags = []
    if setting.onset in (min(p.onsets), max(p.onsets)):
        flags.append("onset")
    if max(p.drops) > 0 and round(setting.onset - setting.continuation, 2) == max(
        p.drops
    ):
        flags.append("continuation")
    if max(p.smooth_s) > 0 and setting.smooth_s == max(p.smooth_s):
        flags.append("smooth_s")
    if len(p.merge_gap_s) > 1 and setting.merge_gap_s == max(p.merge_gap_s):
        flags.append("merge_gap_s")
    if setting.min_duration_s in (min(p.min_duration_s), max(p.min_duration_s)):
        flags.append("min_duration_s")
    return [f for f in flags if f not in bound]


# --- candidates and the score table (research R5, R6) --------------------------------


def _usable(recordings: list) -> list:
    bad = [r.recording_id for r in recordings if r.split != "train"]
    if bad:
        raise ValueError(f"stage 2 reads training recordings only, got: {bad}")
    return [r for r in recordings if not r.excluded]


def load_candidate(candidate: config.Candidate, recordings: list) -> pl.DataFrame:
    """The candidate's out-of-fold traces, refused unless they cover exactly the usable
    training recordings."""
    traces = tracking.load_traces(candidate.run_id)
    expected = {r.recording_id for r in _usable(recordings)}
    got = set(traces["recording_id"].unique().to_list())
    if got != expected:
        missing, extra = sorted(expected - got), sorted(got - expected)
        raise ValueError(
            f"run {candidate.run_id} ({candidate.name}): traces cover {len(got)} "
            f"recordings, expected {len(expected)}; missing {missing}, extra {extra}"
        )
    return traces


def candidate_window_s(candidate: config.Candidate) -> float:
    """The candidate's trace row width (007 research R1): its run's ``trace_window_s``;
    for a CatBoost run without one, ``config.WINDOW_S`` (every CatBoost run predates the
    param); a U-Net run without one is refused."""
    params = MlflowClient().get_run(candidate.run_id).data.params
    if "trace_window_s" in params:
        return float(params["trace_window_s"])
    if candidate.model == "catboost":
        return config.WINDOW_S
    raise ValueError(
        f"run {candidate.run_id} ({candidate.name}, {candidate.model}) records no "
        "trace_window_s; refusing to guess its trace width"
    )


def _by_recording(traces: pl.DataFrame) -> dict[str, pl.DataFrame]:
    return {
        key[0]: part.sort("start_s")
        for key, part in traces.partition_by(
            "recording_id", as_dict=True, maintain_order=True
        ).items()
    }


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.full(num.shape, math.nan), where=den > 0)


def score_table(
    traces: pl.DataFrame,
    recordings: list,
    grid: list[PostProcessing],
    progress: Callable[[int, int], None] | None = None,
    *,
    window_s: float = config.WINDOW_S,
) -> pl.DataFrame:
    """Every setting scored on every animal (data-model "Score table").

    Counts are summed over each animal's recordings and the metrics use
    ``scoring.animal_metrics``' formulas, so a row equals what ``animal_metrics`` would
    report for that animal under that setting. Each recording's grid trace and smoothed
    traces are computed once, and the hysteresis mask once per (smoothing, onset,
    continuation), reused for every (merge gap, minimum duration) pair (research R6).
    ``progress(done, total)`` is called after each hysteresis group. ``window_s`` is the
    trace's row width (``candidate_window_s``; 007 research R1).
    """
    usable = _usable(recordings)
    parts = _by_recording(traces)
    base = {
        r.recording_id: trace_on_grid(
            parts[r.recording_id]["start_s"].to_numpy(),
            parts[r.recording_id]["probability"].to_numpy(),
            r.duration_s,
            window_s,
        )
        for r in usable
    }
    smoothed = {
        (rid, s): smooth(trace, s)
        for rid, trace in base.items()
        for s in sorted({g.smooth_s for g in grid})
    }
    groups: dict[tuple[float, float, float], list[tuple[float, float, int]]] = {}
    for sid, g in enumerate(grid):
        key = (g.smooth_s, g.onset, g.continuation)
        groups.setdefault(key, []).append((g.merge_gap_s, g.min_duration_s, sid))

    n_set, n_rec = len(grid), len(usable)
    tp = np.zeros((n_set, n_rec), dtype=np.int64)
    fp, ref, n_pred = np.zeros_like(tp), np.zeros_like(tp), np.zeros_like(tp)
    n_ref_annotated = np.zeros(n_rec, dtype=np.int64)
    for done, ((smooth_s, onset, continuation), members) in enumerate(
        groups.items(), 1
    ):
        for j, rec in enumerate(usable):
            mask = hysteresis(
                smoothed[(rec.recording_id, smooth_s)], onset, continuation
            )
            for gap, dur, sid in members:
                c = score_recording(
                    rec.events, grid_to_events(mask, gap, dur), rec.duration_s
                )
                tp[sid, j], fp[sid, j] = c.tp, c.fp
                ref[sid, j], n_pred[sid, j] = c.ref_true, c.n_pred
                n_ref_annotated[j] = c.n_ref_annotated
        if progress:
            progress(done, len(groups))

    animals = sorted({r.animal_id for r in usable})
    frames = []
    for animal in animals:
        cols = [j for j, r in enumerate(usable) if r.animal_id == animal]
        # Summed in recording order, exactly as animal_metrics sums them.
        hours = sum(usable[j].duration_s / 3600 for j in cols)
        a_tp, a_fp = tp[:, cols].sum(axis=1), fp[:, cols].sum(axis=1)
        a_ref, a_pred = ref[:, cols].sum(axis=1), n_pred[:, cols].sum(axis=1)
        frames.append(
            pl.DataFrame(
                {
                    "setting_id": np.arange(n_set, dtype=np.int64),
                    "animal_id": [animal] * n_set,
                    "tp": a_tp,
                    "fp": a_fp,
                    "ref_true": a_ref,
                    "n_pred": a_pred,
                    "n_ref_annotated": np.full(n_set, n_ref_annotated[cols].sum()),
                    "hours": np.full(n_set, hours),
                    "event_f1": _ratio(2 * a_tp, 2 * a_tp + a_fp + (a_ref - a_tp)),
                    "event_sensitivity": _ratio(a_tp, a_ref),
                    "false_alarms_per_hour": _ratio(a_fp, np.full(n_set, hours)),
                    "event_precision": _ratio(a_tp, a_tp + a_fp),
                }
            )
        )
    return pl.concat(frames).sort("setting_id", "animal_id")


def per_animal_at(table: pl.DataFrame, setting_id: int) -> pl.DataFrame:
    """One setting's rows as a per-animal table (``evaluation_animal`` + REPORTED).

    The seizure-count error uses ``animal_metrics``' formula: predicted minus annotated
    events per hour, and its absolute value."""
    burden = pl.col("n_pred") / pl.col("hours") - pl.col("n_ref_annotated") / pl.col(
        "hours"
    )
    return (
        table.filter(pl.col("setting_id") == setting_id)
        .sort("animal_id")
        .select(
            pl.col("animal_id").alias("evaluation_animal"),
            *HEADLINES,
            burden_error_eph=burden,
            abs_burden_error_eph=burden.abs(),
        )
    )


def check_provisional(
    table: pl.DataFrame, grid: list[PostProcessing], logged_per_animal: pl.DataFrame
) -> list[str]:
    """Mismatches between the provisional rows and the source run's logged metrics.

    An empty list means SC-002 holds: the score table reproduces the run it came from.
    """
    sid = grid.index(PROVISIONAL)
    rows = {
        r["animal_id"]: r
        for r in table.filter(pl.col("setting_id") == sid).iter_rows(named=True)
    }
    logged = {
        r["evaluation_animal"]: r for r in logged_per_animal.iter_rows(named=True)
    }
    problems = [f"{a}: no logged metrics" for a in sorted(set(rows) - set(logged))]
    problems += [f"{a}: logged but not scored" for a in sorted(set(logged) - set(rows))]
    floats = (
        "event_f1",
        "event_sensitivity",
        "false_alarms_per_hour",
        "event_precision",
    )
    counts = {
        "n_pred_events": "n_pred",
        "n_ref_events_scored": "ref_true",
        "n_ref_events_annotated": "n_ref_annotated",
    }
    for animal in sorted(set(rows) & set(logged)):
        mine, theirs = rows[animal], logged[animal]
        for m in floats:
            a, b = theirs.get(m), mine[m]
            same = (a is None or math.isnan(a)) and math.isnan(b)
            if not same and not (a is not None and math.isclose(a, b, rel_tol=1e-9)):
                problems.append(f"{animal}: {m} logged {a} vs recomputed {b}")
        for theirs_name, mine_name in counts.items():
            if theirs_name in theirs and int(theirs[theirs_name]) != mine[mine_name]:
                problems.append(
                    f"{animal}: {theirs_name} logged {theirs[theirs_name]} "
                    f"vs recomputed {mine[mine_name]}"
                )
    return problems


# --- nested selection (research R7) --------------------------------------------------


def choose(
    table: pl.DataFrame, animals: list[str], allowed: list[int] | None = None
) -> tuple[int, float, int]:
    """Best ``setting_id`` by mean event F1 over ``animals``, that mean, and the number of
    settings tied at it. The lowest index wins ties. With ``allowed``, only those
    settings compete (FR-004b).

    Reads only the rows of ``animals`` (SC-001).
    """
    sub = table.filter(pl.col("animal_id").is_in(list(animals)))
    if allowed is not None:
        sub = sub.filter(pl.col("setting_id").is_in(list(allowed)))
    sub = sub.sort("setting_id", "animal_id")
    sids = sub["setting_id"].unique(maintain_order=True).to_numpy()
    values = sub["event_f1"].to_numpy()
    if len(values) != len(sids) * len(set(animals)):
        raise ValueError("the score table is not complete for these animals")
    means = values.reshape(len(sids), -1).mean(axis=1)
    best = means.max()
    tied = np.flatnonzero(means == best)
    return int(sids[tied[0]]), float(best), len(tied)


def _setting_columns(setting: PostProcessing) -> dict[str, float]:
    return {f: getattr(setting, f) for f in FIELDS}


def fold_choices(
    table: pl.DataFrame,
    grid: list[PostProcessing],
    params: config.Stage2Params | None = None,
) -> pl.DataFrame:
    """One row per evaluation animal: the best selectable setting over the other 7
    (data-model "Fold choice")."""
    animals = sorted(table["animal_id"].unique().to_list())
    allowed = selectable_ids(grid, params)
    rows = []
    for animal in animals:
        training = [a for a in animals if a != animal]
        sid, mean, tied = choose(table, training, allowed)
        rows.append(
            {
                "evaluation_animal": animal,
                "training_animals": ",".join(training),
                "setting_id": sid,
                **_setting_columns(grid[sid]),
                "inner_mean_event_f1": mean,
                "n_tied": tied,
                "edge_flags": ",".join(edge_flags(grid[sid], params)),
                "bound_flags": ",".join(bound_flags(grid[sid], params)),
            }
        )
    return pl.DataFrame(rows)


def frozen_choice(
    table: pl.DataFrame,
    grid: list[PostProcessing],
    params: config.Stage2Params | None = None,
) -> dict:
    """The same choice over all 8 animals (data-model "Frozen setting"); a selected
    maximum."""
    animals = sorted(table["animal_id"].unique().to_list())
    sid, mean, tied = choose(table, animals, selectable_ids(grid, params))
    rows = table.filter(pl.col("setting_id") == sid)
    return {
        "setting_id": sid,
        **_setting_columns(grid[sid]),
        "mean_event_f1": mean,
        "mean_event_sensitivity": float(rows["event_sensitivity"].mean()),
        "mean_false_alarms_per_hour": float(rows["false_alarms_per_hour"].mean()),
        "n_tied": tied,
        "edge_flags": ",".join(edge_flags(grid[sid], params)),
        "bound_flags": ",".join(bound_flags(grid[sid], params)),
        "selected_maximum": True,
    }


def _events_frame(recording_id: str, pred: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "recording_id": [recording_id] * len(pred),
            "onset_s": pred[:, 0],
            "offset_s": pred[:, 1],
        },
        schema={
            "recording_id": pl.String,
            "onset_s": pl.Float64,
            "offset_s": pl.Float64,
        },
    )


def nested_result(
    traces: pl.DataFrame,
    recordings: list,
    choices: pl.DataFrame,
    grid: list[PostProcessing],
    *,
    window_s: float = config.WINDOW_S,
) -> loao.CVResult:
    """Each evaluation animal's full metrics under its fold choice, with no traces.

    Event formation is rerun on the animal's recordings with the chosen setting, so the
    events can be logged; the event metrics equal the score table's row.
    """
    usable = _usable(recordings)
    parts = _by_recording(traces)
    by_animal = {r["evaluation_animal"]: r for r in choices.iter_rows(named=True)}
    fold_list = loao.folds([r.animal_id for r in recordings])

    rows, events, params, metrics = [], {}, {}, {}
    for fold in fold_list:
        animal = fold.evaluation_animal
        choice = by_animal[animal]
        setting = grid[choice["setting_id"]]
        counts, labels, probs, event_parts = [], [], [], []
        for rec in (r for r in usable if r.animal_id == animal):
            t = parts[rec.recording_id]
            p = t["probability"].to_numpy()
            pred = form_events(
                t["start_s"].to_numpy(), p, rec.duration_s, setting, window_s
            )
            counts.append(score_recording(rec.events, pred, rec.duration_s))
            labels.append(t["label"].to_numpy())
            probs.append(p)
            event_parts.append(_events_frame(rec.recording_id, pred))
        m = animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))
        rows.append({"evaluation_animal": animal, **m})
        events[animal] = pl.concat(event_parts)
        params[animal] = {
            "pp.setting_id": str(choice["setting_id"]),
            **{f"pp.{f}": str(choice[f]) for f in FIELDS},
            "edge_flags": choice["edge_flags"] or "none",
            "bound_flags": choice["bound_flags"] or "none",
        }
        metrics[animal] = {
            "inner_mean_event_f1": choice["inner_mean_event_f1"],
            "n_tied": float(choice["n_tied"]),
        }

    per_animal = pl.DataFrame(rows)
    return loao.CVResult(
        per_animal=per_animal,
        summary=summarise(per_animal),
        traces={},
        events=events,
        folds=fold_list,
        recordings_used=sorted(r.recording_id for r in recordings),
        excluded=[r.recording_id for r in recordings if r.excluded],
        fold_params=params,
        fold_metrics=metrics,
    )


def candidate_record(
    candidate: config.Candidate,
    table: pl.DataFrame,
    choices: pl.DataFrame,
    frozen: dict,
    definition: dict,
    *,
    seconds: float,
    source_experiment: str,
    score_table_run_id: str | None = None,
    params: config.Stage2Params | None = None,
) -> tuple[dict, dict, dict, dict]:
    """Params, tags, artifacts and metrics for a candidate's stage-2 run
    (contracts/run-record.md). Pass them to ``tracking.log_cv`` with the nested result.

    ``score_table_run_id`` names the earlier run whose score table was reused, if any."""
    p = params or config.STAGE2
    grid = setting_grid(definition)
    settings = {
        "candidate": candidate.name,
        "configuration": str(candidate.configuration),
        "class_weights": candidate.class_weights,
        "auprc_rank": str(candidate.auprc_rank),
        "search_auprc": candidate.search_auprc,
        "grid_hash": grid_hash(definition),
        "grid_size": len(grid),
        "bridge_cap_s": p.bridge_cap_s,
        "n_selectable": len(selectable_ids(grid, p)),
        "selection_hash": selection_hash(definition, p),
        "tie_break": TIE_BREAK,
        "frozen.setting_id": frozen["setting_id"],
        **{f"frozen.{f}": frozen[f] for f in FIELDS},
    }
    tags = {
        "stage": "2",
        "candidate": candidate.name,
        "source_run_id": candidate.run_id,
        "source_experiment": source_experiment,
        "selected_maximum": "true",
        "score_table_run_id": score_table_run_id or "computed",
    }
    provisional = per_animal_at(table, grid.index(PROVISIONAL))
    metrics = {
        **{f"provisional_{m}_mean": float(provisional[m].mean()) for m in REPORTED},
        "frozen_mean_event_f1": frozen["mean_event_f1"],
        "frozen_mean_event_sensitivity": frozen["mean_event_sensitivity"],
        "frozen_mean_false_alarms_per_hour": frozen["mean_false_alarms_per_hour"],
        "n_edge_folds": int((choices["edge_flags"] != "").sum()),
        "n_bound_folds": int((choices["bound_flags"] != "").sum()),
        "seconds": seconds,
    }
    artifacts = {
        "score_table": table,
        "fold_choices": choices,
        "frozen_setting": frozen,
        "setting_grid": definition,
    }
    return settings, tags, artifacts, metrics


# --- the paired test and the selection rule (research R8, R9) ------------------------


def paired_test(a: Mapping[str, float], b: Mapping[str, float]) -> dict:
    """Wilcoxon signed-rank test on per-animal values matched by animal ID.

    Zero differences are dropped ("wilcox"). When every difference is zero, p is 1.0 and
    the statistic NaN, without calling scipy.
    """
    if set(a) != set(b):
        raise ValueError(
            f"a paired test needs the same animals on both sides: {sorted(a)} vs "
            f"{sorted(b)}"
        )
    keys = sorted(a)
    x = np.array([a[k] for k in keys], dtype=np.float64)
    y = np.array([b[k] for k in keys], dtype=np.float64)
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("a paired test needs a defined value for every animal")
    n_nonzero = int(np.count_nonzero(x - y))
    if n_nonzero == 0:
        statistic, p = math.nan, 1.0
    else:
        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        statistic, p = float(res.statistic), float(res.pvalue)
    mean_a, mean_b = float(x.mean()), float(y.mean())
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_a - mean_b,
        "n_nonzero": n_nonzero,
        "statistic": statistic,
        "p": p,
    }


def _values(per_animal: pl.DataFrame, metric: str) -> dict[str, float]:
    return dict(
        zip(
            per_animal["evaluation_animal"].to_list(),
            per_animal[metric].to_list(),
            strict=True,
        )
    )


def _untuned(candidates) -> str:
    return next(c.name for c in candidates if c.configuration is None)


def select_pipeline(
    nested: dict[str, pl.DataFrame],
    frozen: dict[str, dict] | None = None,
    candidates: tuple[config.Candidate, ...] | None = None,
    params: config.Stage2Params | None = None,
    rule: str | None = None,
) -> dict:
    """Apply FR-013 to the candidates' nested per-animal results (data-model "Selection").

    ``chosen_run_id`` and ``outcome`` are added by the caller.
    """
    cands = candidates or config.CANDIDATES
    p = params or config.STAGE2
    ref = p.reference
    ref_f1 = _values(nested[ref], "event_f1")
    rows = []
    for c in cands:
        f1 = _values(nested[c.name], "event_f1")
        mean = float(np.mean(list(f1.values())))
        if c.name == ref:
            rows.append(
                {
                    "name": c.name,
                    "mean_nested_event_f1": mean,
                    "p_vs_reference": None,
                    "n_nonzero": None,
                    "qualifies": False,
                }
            )
            continue
        t = paired_test(f1, ref_f1)
        rows.append(
            {
                "name": c.name,
                "mean_nested_event_f1": mean,
                "p_vs_reference": t["p"],
                "n_nonzero": t["n_nonzero"],
                "qualifies": bool(t["mean_diff"] > 0 and t["p"] < p.alpha),
            }
        )
    qualifying = [r for r in rows if r["qualifies"]]
    chosen = (
        max(qualifying, key=lambda r: r["mean_nested_event_f1"])["name"]
        if qualifying
        else ref
    )
    untuned = _untuned(cands)
    return {
        "rule": rule or rule_text(cands, p),
        "reference": ref,
        "alpha": p.alpha,
        "candidates": rows,
        "chosen": chosen,
        "frozen_setting": frozen[chosen] if frozen else None,
        "chosen_means": {m: float(nested[chosen][m].mean()) for m in REPORTED},
        "untuned_qualifies": next(r["qualifies"] for r in rows if r["name"] == untuned),
    }


def top3_outcome(
    nested: dict[str, pl.DataFrame],
    selection: dict,
    candidates: tuple[config.Candidate, ...] | None = None,
) -> str:
    """Which of the page's three outcomes occurred, over the tuned candidates (R9)."""
    cands = candidates or config.CANDIDATES
    tuned = [
        c.name
        for c in sorted(
            (c for c in cands if c.configuration is not None),
            key=lambda c: c.auprc_rank,
        )
    ]
    means = {n: float(nested[n]["event_f1"].mean()) for n in tuned}
    by_f1 = sorted(tuned, key=lambda n: -means[n])
    if by_f1 == tuned:
        return "orders_agree"
    qualifies = {r["name"]: r["qualifies"] for r in selection["candidates"]}
    if any(qualifies[n] for n in tuned):
        return "orders_differ_clearly"
    return "orders_differ_within_noise"


# --- comparisons and the 2 x 2 table (research R10) ---------------------------------


def _model_side(selection: dict, candidates) -> str:
    """The tuned model for the model comparison: the chosen one, or the reference if the
    untuned model was chosen."""
    chosen = selection["chosen"]
    return selection["reference"] if chosen == _untuned(candidates) else chosen


def comparisons(
    provisional: dict[str, pl.DataFrame],
    nested: dict[str, pl.DataFrame],
    selection: dict,
    candidates: tuple[config.Candidate, ...] | None = None,
    contrasts: tuple[tuple[str, str, str], ...] | None = None,
) -> pl.DataFrame:
    """Every paired comparison (data-model "Comparison"), on the five REPORTED metrics.

    ``contrasts`` are extra (label, a, b) nested comparisons; None means feature 004's
    class-weights contrast (the reference against the tuned unweighted candidate)."""
    cands = candidates or config.CANDIDATES
    alpha = selection["alpha"]
    ref, untuned = selection["reference"], _untuned(cands)
    model = _model_side(selection, cands)
    if contrasts is None:
        unweighted = next(
            c.name
            for c in cands
            if c.configuration is not None and c.class_weights == "None"
        )
        contrasts = (("class_weights", ref, unweighted),)
    frames = {"nested": nested, "provisional": provisional}

    pairs: list[tuple[str, str, str]] = []
    for c in cands:
        pairs.append(
            (f"postprocessing:{c.name}", f"{c.name}/nested", f"{c.name}/provisional")
        )
    pairs.append(
        ("model:provisional", f"{model}/provisional", f"{untuned}/provisional")
    )
    pairs.append(("model:nested", f"{model}/nested", f"{untuned}/nested"))
    for label, a, b in contrasts:
        pairs.append((label, f"{a}/nested", f"{b}/nested"))
    for c in cands:
        if c.name != ref:
            pairs.append((f"selection:{c.name}", f"{c.name}/nested", f"{ref}/nested"))

    def side(label: str, metric: str) -> dict[str, float]:
        name, kind = label.split("/")
        return _values(frames[kind][name], metric)

    rows = []
    for kind, a, b in pairs:
        for metric in REPORTED:
            t = paired_test(side(a, metric), side(b, metric))
            rows.append(
                {
                    "comparison": kind,
                    "metric": metric,
                    "a": a,
                    "b": b,
                    **t,
                    "inside_noise": t["p"] >= alpha,
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "comparison": pl.String,
            "metric": pl.String,
            "a": pl.String,
            "b": pl.String,
            "mean_a": pl.Float64,
            "mean_b": pl.Float64,
            "mean_diff": pl.Float64,
            "n_nonzero": pl.Int64,
            "statistic": pl.Float64,
            "p": pl.Float64,
            "inside_noise": pl.Boolean,
        },
    )


def two_by_two(
    provisional: dict[str, pl.DataFrame],
    nested: dict[str, pl.DataFrame],
    selection: dict,
    candidates: tuple[config.Candidate, ...] | None = None,
) -> pl.DataFrame:
    """{untuned, chosen} × {provisional, nested}: means and SDs over the 8 animals."""
    cands = candidates or config.CANDIDATES
    untuned, model = _untuned(cands), _model_side(selection, cands)
    frames = {"provisional": provisional, "nested": nested}
    rows = []
    for role, name in (("untuned", untuned), ("chosen", model)):
        for kind in ("provisional", "nested"):
            df = frames[kind][name]
            row = {"model": name, "role": role, "postprocessing": kind}
            for m in REPORTED:
                values = df[m].to_numpy().astype(np.float64)
                row[f"{m}_mean"] = float(values.mean())
                row[f"{m}_sd"] = float(values.std(ddof=1))
            rows.append(row)
    return pl.DataFrame(rows)


def rankings_table(
    nested: dict[str, pl.DataFrame],
    candidates: tuple[config.Candidate, ...] | None = None,
) -> pl.DataFrame:
    """The tuned candidates' AUPRC rank beside their nested event-F1 rank (004 FR-017,
    007 FR-014)."""
    tuned = [
        c for c in (candidates or config.CANDIDATES) if c.configuration is not None
    ]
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


# --- cross-model comparison (007 research R4) ----------------------------------------


def load_family_nested(summary_run_id: str) -> tuple[str, str, pl.DataFrame]:
    """The chosen candidate of a stage-2 summary run: its name, its stage-2 run ID and its
    nested per-animal table."""
    client = MlflowClient()
    run = client.get_run(summary_run_id)
    selection = json.loads(
        tracking.download_artifact(summary_run_id, "selection.json").read_text()
    )
    chosen = selection["chosen"]
    run_id = run.data.params[f"stage2.{chosen}"]
    per_animal = pl.read_parquet(
        tracking.download_artifact(run_id, "per_animal_metrics.parquet")
    )
    return chosen, run_id, per_animal


def cross_model(
    a_label: str,
    a_nested: pl.DataFrame,
    b_label: str,
    b_nested: pl.DataFrame,
    alpha: float,
) -> pl.DataFrame:
    """Paired tests of two families' chosen pipelines, both nested, on
    ``CONTRAST_METRICS`` (007 data-model "Cross-model row"). Reporting only."""
    rows = []
    for metric in CONTRAST_METRICS:
        t = paired_test(_values(a_nested, metric), _values(b_nested, metric))
        rows.append(
            {
                "comparison": "family:nested",
                "metric": metric,
                "a": a_label,
                "b": b_label,
                **t,
                "inside_noise": t["p"] >= alpha,
                "reporting_only": True,
            }
        )
    return pl.DataFrame(rows)
