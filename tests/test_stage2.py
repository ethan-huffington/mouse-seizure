"""Stage-2 search (004): grid, score table, nested selection, selection rule, comparisons."""

import dataclasses
import math
import re
from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest

from mouse_seizure import config, stage2
from mouse_seizure.events import PROVISIONAL, PostProcessing, form_events
from mouse_seizure.scoring import animal_metrics, score_recording

ANIMALS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]
NAMES = [c.name for c in config.CANDIDATES]


@dataclass(frozen=True)
class Rec:
    """The recording fields stage 2 reads."""

    recording_id: str
    animal_id: str
    duration_s: float
    events: np.ndarray
    split: str = "train"
    excluded: bool = False


def _synthetic(seed: int = 0) -> tuple[pl.DataFrame, list[Rec]]:
    """Two recordings per animal; seizures with animal-specific peaks, plus blips."""
    rng = np.random.default_rng(seed)
    recs, parts = [], []
    for k, animal in enumerate(ANIMALS):
        for day in (1, 2):
            rid = f"Day{day}_{animal[6:]}"
            duration = 240.0
            onsets = np.sort(rng.choice(np.arange(10, 220, 12), size=6, replace=False))
            lengths = rng.uniform(1.5, 8.0, size=6)
            events = np.column_stack([onsets, onsets + lengths])
            start = np.arange(0, duration - config.WINDOW_S + 1e-9, config.STEP_S)
            mid = start + config.WINDOW_S / 2
            label = np.zeros(len(start), dtype=np.int8)
            p = rng.uniform(0.0, 0.3, len(start))
            peak = 0.55 + 0.05 * k
            for on, off in events:
                inside = (mid >= on) & (mid < off)
                label[inside] = 1
                p[inside] = rng.uniform(
                    peak - 0.15, min(peak + 0.1, 0.999), inside.sum()
                )
            blips = rng.choice(len(start), size=4, replace=False)
            p[blips] = rng.uniform(0.5, 0.9, 4)
            recs.append(Rec(rid, animal, duration, events))
            parts.append(
                pl.DataFrame(
                    {
                        "recording_id": rid,
                        "animal_id": animal,
                        "start_s": start,
                        "probability": pl.Series(p, dtype=pl.Float32),
                        "label": label,
                    }
                )
            )
    return pl.concat(parts).sort("recording_id", "start_s"), recs


SMALL = dataclasses.replace(
    config.STAGE2,
    onsets=(0.3, 0.5, 0.7, 0.9),
    drops=(0.0, 0.2),
    smooth_s=(0.0, 1.0),
    merge_gap_s=(0.5, 2.0),
    min_duration_s=(0.5, 1.0),
)
"""A 64-setting grid for fast tests; it contains the provisional setting."""


def _small_grid() -> list[PostProcessing]:
    grid = stage2.setting_grid(stage2.grid_definition(SMALL))
    assert len(grid) == 64 and PROVISIONAL in grid
    return grid


@pytest.fixture(scope="module")
def synthetic() -> tuple[pl.DataFrame, list[Rec], list[PostProcessing], pl.DataFrame]:
    traces, recs = _synthetic()
    grid = _small_grid()
    return traces, recs, grid, stage2.score_table(traces, recs, grid)


def _reference_metrics(traces, recs, animal, setting) -> dict[str, float]:
    counts, labels, probs = [], [], []
    for rec in (r for r in recs if r.animal_id == animal):
        t = traces.filter(pl.col("recording_id") == rec.recording_id)
        p = t["probability"].to_numpy()
        pred = form_events(t["start_s"].to_numpy(), p, rec.duration_s, setting)
        counts.append(score_recording(rec.events, pred, rec.duration_s))
        labels.append(t["label"].to_numpy())
        probs.append(p)
    return animal_metrics(counts, np.concatenate(labels), np.concatenate(probs))


# --- the grid ------------------------------------------------------------------------


def test_grid_size_order_and_provisional() -> None:
    grid = stage2.setting_grid()
    assert len(grid) == 12720
    assert PROVISIONAL in grid
    assert grid[0] == PostProcessing(0.10, 0.10, 0.0, 0.5, 0.5)
    assert grid[-1] == PostProcessing(0.99, 0.69, 4.0, 6.0, 6.0)
    keys = [
        (s.onset, round(s.onset - s.continuation, 2), s.smooth_s, s.merge_gap_s)
        + (s.min_duration_s,)
        for s in grid
    ]
    assert keys == sorted(keys)
    assert min(s.continuation for s in grid) >= config.STAGE2.min_continuation
    assert len(set(grid)) == 12720


def test_grid_rebuilds_from_definition_and_hash_is_stable() -> None:
    definition = stage2.grid_definition()
    assert definition["size"] == 12720
    assert stage2.setting_grid(definition) == stage2.setting_grid()
    assert stage2.grid_hash() == stage2.grid_hash(definition)
    assert re.fullmatch(r"[0-9a-f]{64}", stage2.grid_hash())
    changed = {**definition, "merge_gap_s": [0.5, 1.0]}
    assert stage2.grid_hash(changed) != stage2.grid_hash()


def test_grid_frame_matches_grid() -> None:
    grid = _small_grid()
    frame = stage2.grid_frame(grid)
    assert frame["setting_id"].to_list() == list(range(len(grid)))
    assert PostProcessing(*frame.row(5)[1:]) == grid[5]


# --- the score table -----------------------------------------------------------------


def test_score_table_shape_and_columns(synthetic) -> None:
    _, _, grid, table = synthetic
    assert table.height == len(grid) * 8
    assert set(table.columns) >= {
        "setting_id",
        "animal_id",
        "tp",
        "fp",
        "ref_true",
        "n_pred",
        "n_ref_annotated",
        "hours",
        "event_f1",
        "event_sensitivity",
        "false_alarms_per_hour",
        "event_precision",
    }
    assert table.select("setting_id", "animal_id").is_unique().all()


@pytest.mark.parametrize("setting_id", [0, 7, 21, 44, 63])
def test_score_table_equals_animal_metrics(synthetic, setting_id: int) -> None:
    traces, recs, grid, table = synthetic
    for animal in ANIMALS[:3]:
        expected = _reference_metrics(traces, recs, animal, grid[setting_id])
        row = table.filter(
            (pl.col("setting_id") == setting_id) & (pl.col("animal_id") == animal)
        ).row(0, named=True)
        for metric in ("event_f1", "event_sensitivity", "false_alarms_per_hour"):
            assert row[metric] == pytest.approx(expected[metric], rel=1e-12)
        assert row["n_pred"] == expected["n_pred_events"]
        assert row["ref_true"] == expected["n_ref_events_scored"]
        assert row["n_ref_annotated"] == expected["n_ref_events_annotated"]


def test_counts_sum_over_recordings(synthetic) -> None:
    traces, recs, grid, table = synthetic
    animal, sid = ANIMALS[4], 9
    tp = 0
    for rec in (r for r in recs if r.animal_id == animal):
        t = traces.filter(pl.col("recording_id") == rec.recording_id)
        pred = form_events(
            t["start_s"].to_numpy(),
            t["probability"].to_numpy(),
            rec.duration_s,
            grid[sid],
        )
        tp += score_recording(rec.events, pred, rec.duration_s).tp
    row = table.filter((pl.col("setting_id") == sid) & (pl.col("animal_id") == animal))
    assert row["tp"].item() == tp
    assert row["hours"].item() == pytest.approx(2 * 240 / 3600)


def test_nothing_predicted_gives_f1_zero_and_precision_nan() -> None:
    traces, recs = _synthetic(1)
    traces = traces.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("probability"))
    table = stage2.score_table(traces, recs, [PROVISIONAL])
    assert (table["event_f1"] == 0.0).all()
    assert table["event_precision"].is_nan().all()
    assert (table["n_pred"] == 0).all()


# --- nested selection ----------------------------------------------------------------


def _toy_table(values: np.ndarray) -> pl.DataFrame:
    """A score table from an (n_settings, 8) array of event F1."""
    sid, animal = np.meshgrid(np.arange(values.shape[0]), ANIMALS, indexing="ij")
    f1 = values.ravel()
    return pl.DataFrame(
        {
            "setting_id": sid.ravel(),
            "animal_id": animal.ravel(),
            "event_f1": f1,
            "event_sensitivity": f1,
            "false_alarms_per_hour": 1 - f1,
        }
    )


def test_choose_maximum_and_lowest_index_tie_break() -> None:
    values = np.array([[0.5] * 8, [0.7] * 8, [0.6] * 8, [0.7] * 8])
    assert stage2.choose(_toy_table(values), ANIMALS) == (1, pytest.approx(0.7), 2)
    values[3, 0] = 0.71
    assert stage2.choose(_toy_table(values), ANIMALS)[0] == 3
    assert stage2.choose(_toy_table(values), ANIMALS[1:])[:3:2] == (1, 2)


def test_fold_choice_ignores_the_evaluation_animal(synthetic) -> None:
    _, _, grid, table = synthetic
    choices = stage2.fold_choices(table, grid)
    assert choices["evaluation_animal"].to_list() == ANIMALS
    rng = np.random.default_rng(3)
    for animal in ANIMALS:
        mask = pl.col("animal_id") == animal
        noise = pl.Series(rng.random(table.height))
        altered = table.with_columns(
            pl.when(mask).then(noise).otherwise(pl.col("event_f1")).alias("event_f1")
        )
        again = stage2.fold_choices(altered, grid)
        assert again.filter(pl.col("evaluation_animal") == animal).equals(
            choices.filter(pl.col("evaluation_animal") == animal)
        )


def test_fold_choices_fields(synthetic) -> None:
    _, _, grid, table = synthetic
    choices = stage2.fold_choices(table, grid)
    row = choices.row(0, named=True)
    assert row["training_animals"].split(",") == ANIMALS[1:]
    assert (
        PostProcessing(
            row["onset"],
            row["continuation"],
            row["smooth_s"],
            row["merge_gap_s"],
            row["min_duration_s"],
        )
        == grid[row["setting_id"]]
    )
    sid, mean, tied = stage2.choose(table, ANIMALS[1:])
    assert (row["setting_id"], row["n_tied"]) == (sid, tied)
    assert row["inner_mean_event_f1"] == pytest.approx(mean)
    assert isinstance(row["edge_flags"], str)


def test_edge_flags() -> None:
    assert stage2.edge_flags(PROVISIONAL) == []
    assert stage2.edge_flags(PostProcessing(0.5, 0.5, 0.0, 0.5, 1.0)) == []
    assert stage2.edge_flags(PostProcessing(0.1, 0.1, 0.0, 0.5, 1.0)) == ["onset"]
    assert stage2.edge_flags(PostProcessing(0.3, 0.3, 2.0, 3.0, 3.0)) == []
    # 4 s smoothing is held by the bridge cap, so it is bound, not an edge.
    assert stage2.edge_flags(PostProcessing(0.99, 0.69, 4.0, 6.0, 6.0)) == [
        "onset",
        "continuation",
        "merge_gap_s",
        "min_duration_s",
    ]
    assert stage2.edge_flags(PostProcessing(0.8, 0.7, 1.0, 2.0, 0.5)) == [
        "min_duration_s"
    ]


def test_bridge_and_selectable_settings() -> None:
    assert stage2.bridge_s(PROVISIONAL) == 0.5
    assert stage2.bridge_s(PostProcessing(0.5, 0.3, 4.0, 1.0, 1.0)) == 2.0
    assert stage2.bridge_s(PostProcessing(0.5, 0.3, 1.0, 3.0, 1.0)) == 3.0
    grid = stage2.setting_grid()
    allowed = stage2.selectable_ids(grid)
    # merge gaps 0.5, 1 and 2 of six; every smoothing value (4 s bridges exactly 2 s).
    assert len(allowed) == len(grid) // 2
    assert all(stage2.bridge_s(grid[i]) <= 2.0 for i in allowed)
    assert grid.index(PROVISIONAL) in allowed
    looser = dataclasses.replace(config.STAGE2, bridge_cap_s=6.0)
    assert len(stage2.selectable_ids(grid, looser)) == len(grid)


def test_selection_hash_tracks_the_cap() -> None:
    looser = dataclasses.replace(config.STAGE2, bridge_cap_s=6.0)
    assert stage2.selection_hash() == stage2.selection_hash()
    assert stage2.selection_hash() != stage2.selection_hash(params=looser)
    assert stage2.selection_hash() != stage2.grid_hash()


def test_bound_flags() -> None:
    assert stage2.bound_flags(PROVISIONAL) == []
    assert stage2.bound_flags(PostProcessing(0.5, 0.2, 4.0, 2.0, 4.0)) == [
        "merge_gap_s",
        "smooth_s",
    ]
    assert stage2.bound_flags(PostProcessing(0.5, 0.2, 3.0, 1.0, 4.0)) == []
    assert stage2.bound_flags(PostProcessing(0.5, 0.2, 0.0, 2.0, 4.0)) == [
        "merge_gap_s"
    ]
    # With a 1 s cap, 2 s smoothing is the largest allowed and the grid has more.
    tight = dataclasses.replace(config.STAGE2, bridge_cap_s=1.0)
    assert stage2.bound_flags(PostProcessing(0.5, 0.2, 2.0, 1.0, 4.0), tight) == [
        "merge_gap_s",
        "smooth_s",
    ]


def test_choose_respects_allowed() -> None:
    table = pl.DataFrame(
        {
            "setting_id": [0, 0, 1, 1, 2, 2],
            "animal_id": ["a", "b"] * 3,
            "event_f1": [0.5, 0.5, 0.9, 0.9, 0.7, 0.7],
        }
    )
    assert stage2.choose(table, ["a", "b"])[0] == 1
    assert stage2.choose(table, ["a", "b"], [0, 2]) == (2, pytest.approx(0.7), 1)


def test_fold_and_frozen_choices_stay_within_the_cap(synthetic) -> None:
    _, _, grid, table = synthetic
    tight = dataclasses.replace(SMALL, bridge_cap_s=0.5)
    allowed = set(stage2.selectable_ids(grid, tight))
    assert 0 < len(allowed) < len(grid)
    choices = stage2.fold_choices(table, grid, tight)
    assert set(choices["setting_id"]) <= allowed
    assert "bound_flags" in choices.columns
    frozen = stage2.frozen_choice(table, grid, tight)
    assert frozen["setting_id"] in allowed
    assert "bound_flags" in frozen


def test_per_animal_at_reports_count_error(synthetic) -> None:
    _, _, grid, table = synthetic
    sid = grid.index(PROVISIONAL)
    per = stage2.per_animal_at(table, sid)
    assert per.columns == ["evaluation_animal", *stage2.REPORTED]
    row = table.filter(
        (pl.col("setting_id") == sid) & (pl.col("animal_id") == "train_M1")
    )
    expected = (row["n_pred"].item() - row["n_ref_annotated"].item()) / row[
        "hours"
    ].item()
    got = per.filter(pl.col("evaluation_animal") == "train_M1")
    assert got["burden_error_eph"].item() == pytest.approx(expected)
    assert got["abs_burden_error_eph"].item() == pytest.approx(abs(expected))


def test_frozen_choice(synthetic) -> None:
    _, _, grid, table = synthetic
    frozen = stage2.frozen_choice(table, grid)
    sid, mean, tied = stage2.choose(table, ANIMALS)
    assert frozen["setting_id"] == sid and frozen["n_tied"] == tied
    assert frozen["mean_event_f1"] == pytest.approx(mean)
    assert PostProcessing(**{f: frozen[f] for f in stage2.FIELDS}) == grid[sid]
    rows = table.filter(pl.col("setting_id") == sid)
    assert frozen["mean_false_alarms_per_hour"] == pytest.approx(
        rows["false_alarms_per_hour"].mean()
    )


def test_nested_result_matches_score_table(synthetic) -> None:
    traces, recs, grid, table = synthetic
    choices = stage2.fold_choices(table, grid)
    result = stage2.nested_result(traces, recs, choices, grid)
    assert result.traces == {}
    assert result.per_animal["evaluation_animal"].to_list() == ANIMALS
    assert [f.evaluation_animal for f in result.folds] == ANIMALS
    for row in result.per_animal.iter_rows(named=True):
        animal = row["evaluation_animal"]
        sid = choices.filter(pl.col("evaluation_animal") == animal)["setting_id"].item()
        ref = table.filter(
            (pl.col("setting_id") == sid) & (pl.col("animal_id") == animal)
        ).row(0, named=True)
        assert row["event_f1"] == pytest.approx(ref["event_f1"], rel=1e-12)
        assert row["false_alarms_per_hour"] == pytest.approx(
            ref["false_alarms_per_hour"], rel=1e-12
        )
        assert row["n_pred_events"] == ref["n_pred"]
        assert result.fold_params[animal]["pp.setting_id"] == str(sid)
        assert "inner_mean_event_f1" in result.fold_metrics[animal]
        assert set(result.events[animal].columns) == {
            "recording_id",
            "onset_s",
            "offset_s",
        }


def _logged(traces, recs) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"evaluation_animal": a, **_reference_metrics(traces, recs, a, PROVISIONAL)}
            for a in ANIMALS
        ]
    )


def test_check_provisional(synthetic) -> None:
    traces, recs, grid, table = synthetic
    logged = _logged(traces, recs)
    assert stage2.check_provisional(table, grid, logged) == []
    bad = logged.with_columns(
        pl.when(pl.col("evaluation_animal") == "train_M3")
        .then(pl.col("event_f1") + 0.01)
        .otherwise(pl.col("event_f1"))
        .alias("event_f1")
    )
    problems = stage2.check_provisional(table, grid, bad)
    assert len(problems) == 1
    assert "train_M3" in problems[0] and "event_f1" in problems[0]
    assert stage2.check_provisional(table, grid, logged.head(7))  # an animal missing


def test_load_candidate_refuses_incomplete_traces(synthetic, monkeypatch) -> None:
    traces, recs, _, _ = synthetic
    cand = config.Candidate("cX", "run123", None, 0.7, None, "None")
    monkeypatch.setattr(stage2.tracking, "load_traces", lambda run_id: traces)
    assert stage2.load_candidate(cand, recs).equals(traces)
    short = traces.filter(pl.col("recording_id") != recs[0].recording_id)
    monkeypatch.setattr(stage2.tracking, "load_traces", lambda run_id: short)
    with pytest.raises(ValueError, match="run123"):
        stage2.load_candidate(cand, recs)


# --- the paired test and the selection rule (US2) ------------------------------------


def _per_animal(f1: np.ndarray, sens: np.ndarray | None = None) -> pl.DataFrame:
    sens = f1 if sens is None else sens
    return pl.DataFrame(
        {
            "evaluation_animal": ANIMALS,
            "event_f1": f1,
            "event_sensitivity": sens,
            "false_alarms_per_hour": 10 * (1 - f1),
            "burden_error_eph": 5 * (0.75 - f1),
            "abs_burden_error_eph": np.abs(5 * (0.75 - f1)),
        }
    )


BASE = np.array([0.70, 0.75, 0.80, 0.65, 0.72, 0.78, 0.69, 0.74])
UP = np.arange(1, 9) * 0.005  # all positive, distinct
MIXED = np.array([0.03, -0.01, 0.02, -0.02, 0.01, -0.005, 0.015, -0.012])


def _nested(**shifts: np.ndarray) -> dict[str, pl.DataFrame]:
    out = {}
    for k, name in enumerate(NAMES):
        default = BASE - 0.001 * k * np.array([1, -1, 1, -1, 1, -1, 1, -1])
        out[name] = _per_animal(BASE + shifts[name] if name in shifts else default)
    out["c26"] = _per_animal(BASE)
    return out


def test_paired_test_values() -> None:
    a = dict(zip(ANIMALS, BASE + UP, strict=True))
    b = dict(zip(ANIMALS, BASE, strict=True))
    out = stage2.paired_test(a, b)
    assert out["p"] == pytest.approx(0.0078125)
    assert out["n_nonzero"] == 8
    assert out["mean_diff"] == pytest.approx(UP.mean())
    assert out["mean_a"] - out["mean_b"] == pytest.approx(out["mean_diff"])


def test_paired_test_all_zero_differences() -> None:
    a = dict(zip(ANIMALS, BASE, strict=True))
    out = stage2.paired_test(a, dict(a))
    assert out["p"] == 1.0 and out["n_nonzero"] == 0 and out["mean_diff"] == 0.0


def test_paired_test_matches_by_animal() -> None:
    a = dict(zip(ANIMALS, BASE + UP, strict=True))
    b = dict(reversed(list(zip(ANIMALS, BASE, strict=True))))
    assert stage2.paired_test(a, b)["p"] == pytest.approx(0.0078125)
    with pytest.raises(ValueError, match="animals"):
        stage2.paired_test(a, dict(list(b.items())[:7]))


def test_counts_nonzero() -> None:
    diff = np.where(np.arange(8) < 4, 0.01 * np.arange(1, 9), 0.0)
    a = dict(zip(ANIMALS, BASE + diff, strict=True))
    out = stage2.paired_test(a, dict(zip(ANIMALS, BASE, strict=True)))
    assert out["n_nonzero"] == 4 and out["p"] >= 0.125


def test_selection_keeps_reference_when_none_qualifies() -> None:
    sel = stage2.select_pipeline(_nested())
    assert sel["chosen"] == "c26"
    assert not any(r["qualifies"] for r in sel["candidates"])
    ref = next(r for r in sel["candidates"] if r["name"] == "c26")
    assert ref["p_vs_reference"] is None and ref["qualifies"] is False
    assert sel["untuned_qualifies"] is False


def test_higher_mean_without_significance_does_not_qualify() -> None:
    sel = stage2.select_pipeline(_nested(c25=MIXED))
    c25 = next(r for r in sel["candidates"] if r["name"] == "c25")
    assert c25["mean_nested_event_f1"] > BASE.mean()
    assert c25["p_vs_reference"] >= 0.05 and not c25["qualifies"]
    assert sel["chosen"] == "c26"


def test_highest_mean_among_qualifiers_wins() -> None:
    sel = stage2.select_pipeline(_nested(c25=UP, c27=2 * UP))
    assert sel["chosen"] == "c27"
    assert {r["name"] for r in sel["candidates"] if r["qualifies"]} == {"c25", "c27"}


def test_untuned_can_win_and_frozen_setting_is_set() -> None:
    frozen = {n: {"setting_id": k} for k, n in enumerate(NAMES)}
    sel = stage2.select_pipeline(_nested(untuned=UP), frozen)
    assert sel["chosen"] == "untuned"
    assert sel["untuned_qualifies"] is True
    assert sel["frozen_setting"] == {"setting_id": NAMES.index("untuned")}
    assert sel["chosen_means"]["event_f1"] == pytest.approx((BASE + UP).mean())


# --- outcome, comparisons and the 2 x 2 table (US3) ---------------------------------


def test_top3_outcome_orders_agree() -> None:
    nested = _nested(c25=-UP, c27=-2 * UP, c21=-3 * UP)
    sel = stage2.select_pipeline(nested)
    assert stage2.top3_outcome(nested, sel) == "orders_agree"


def test_top3_outcome_within_noise() -> None:
    nested = _nested(c25=MIXED, c27=-2 * UP, c21=-3 * UP)
    sel = stage2.select_pipeline(nested)
    assert stage2.top3_outcome(nested, sel) == "orders_differ_within_noise"


def test_top3_outcome_clearly() -> None:
    nested = _nested(c25=-UP, c27=-2 * UP, c21=UP)
    sel = stage2.select_pipeline(nested)
    assert sel["chosen"] == "c21"
    assert stage2.top3_outcome(nested, sel) == "orders_differ_clearly"


def _provisional() -> dict[str, pl.DataFrame]:
    return {n: _per_animal(BASE - 0.05 - 0.002 * k) for k, n in enumerate(NAMES)}


def test_comparisons_rows_and_fields() -> None:
    nested = _nested(c25=MIXED)
    sel = stage2.select_pipeline(nested)
    comp = stage2.comparisons(_provisional(), nested, sel)
    assert set(comp.columns) == {
        "comparison",
        "metric",
        "a",
        "b",
        "mean_a",
        "mean_b",
        "mean_diff",
        "n_nonzero",
        "statistic",
        "p",
        "inside_noise",
    }
    kinds = comp["comparison"].unique().to_list()
    for name in NAMES:
        assert f"postprocessing:{name}" in kinds
    assert {"model:provisional", "model:nested", "class_weights"} <= set(kinds)
    assert {f"selection:{n}" for n in NAMES if n != "c26"} <= set(kinds)
    assert set(comp["metric"]) == {
        "event_sensitivity",
        "false_alarms_per_hour",
        "event_f1",
        "burden_error_eph",
        "abs_burden_error_eph",
    }
    assert comp.height == 12 * 5
    assert comp["p"].is_not_null().all()
    assert (comp["inside_noise"] == (comp["p"] >= 0.05)).all()
    pp = comp.filter(
        (pl.col("comparison") == "postprocessing:c26")
        & (pl.col("metric") == "event_f1")
    ).row(0, named=True)
    assert (pp["a"], pp["b"]) == ("c26/nested", "c26/provisional")
    assert pp["mean_diff"] == pytest.approx(0.05)
    cw = comp.filter(pl.col("comparison") == "class_weights").row(0, named=True)
    assert (cw["a"], cw["b"]) == ("c26/nested", "c21/nested")


def test_model_comparison_uses_c26_when_untuned_chosen() -> None:
    nested = _nested(untuned=UP)
    sel = stage2.select_pipeline(nested)
    comp = stage2.comparisons(_provisional(), nested, sel)
    row = comp.filter(pl.col("comparison") == "model:nested").row(0, named=True)
    assert (row["a"], row["b"]) == ("c26/nested", "untuned/nested")


def test_two_by_two() -> None:
    nested = _nested(c25=UP)
    sel = stage2.select_pipeline(nested)
    table = stage2.two_by_two(_provisional(), nested, sel)
    assert table.height == 4
    assert set(zip(table["model"], table["postprocessing"], strict=True)) == {
        ("untuned", "provisional"),
        ("untuned", "nested"),
        ("c25", "provisional"),
        ("c25", "nested"),
    }
    row = table.filter(
        (pl.col("model") == "c25") & (pl.col("postprocessing") == "nested")
    ).row(0, named=True)
    assert row["event_f1_mean"] == pytest.approx((BASE + UP).mean())
    assert row["event_f1_sd"] == pytest.approx((BASE + UP).std(ddof=1))
    assert row["burden_error_eph_mean"] == pytest.approx(
        (5 * (0.75 - (BASE + UP))).mean()
    )

    nested = _nested(untuned=UP)
    sel = stage2.select_pipeline(nested)
    table = stage2.two_by_two(_provisional(), nested, sel)
    assert set(table["model"]) == {"untuned", "c26"}


def test_rule_text_names_the_reference() -> None:
    assert "26" in stage2.RULE and "0.05" in stage2.RULE
    assert math.isclose(config.STAGE2.alpha, 0.05)


# --- 007: trace width, definitions, generic contrasts, cross-model ------------------

UNET_NAMES = [c.name for c in config.UNET_CANDIDATES]


def _fine(traces: pl.DataFrame, recs: list[Rec]) -> pl.DataFrame:
    """0.1 s rows holding each 2 s trace's grid value: the same grid trace, one row per
    bin, as the U-Net's traces are."""
    from mouse_seizure.events import trace_on_grid

    parts = []
    for rec in recs:
        t = traces.filter(pl.col("recording_id") == rec.recording_id)
        grid = trace_on_grid(
            t["start_s"].to_numpy(), t["probability"].to_numpy(), rec.duration_s
        )
        parts.append(
            pl.DataFrame(
                {
                    "recording_id": rec.recording_id,
                    "animal_id": rec.animal_id,
                    "start_s": np.arange(len(grid)) / config.TRACE_FS,
                    "probability": grid,
                    "label": np.zeros(len(grid), dtype=np.int8),
                }
            )
        )
    return pl.concat(parts).sort("recording_id", "start_s")


def test_score_table_reads_the_trace_width(synthetic) -> None:
    traces, recs, grid, table = synthetic
    fine = _fine(traces, recs)
    narrow = stage2.score_table(fine, recs, grid, window_s=0.1)
    cols = ["setting_id", "animal_id", "tp", "fp", "ref_true", "n_pred", "event_f1"]
    assert narrow.select(cols).equals(table.select(cols))
    smeared = stage2.score_table(fine, recs, grid)  # read at 2 s: wrong, and visibly
    assert not smeared.select(cols).equals(table.select(cols))

    choices = stage2.fold_choices(table, grid)
    a = stage2.nested_result(traces, recs, choices, grid)
    b = stage2.nested_result(fine, recs, choices, grid, window_s=0.1)
    for m in (
        "event_f1",
        "event_sensitivity",
        "false_alarms_per_hour",
        "n_pred_events",
    ):
        assert a.per_animal[m].to_list() == b.per_animal[m].to_list()


class _Run:
    def __init__(self, params: dict) -> None:
        self.data = type("D", (), {"params": params})()


def test_candidate_window_s(monkeypatch) -> None:
    params: dict[str, str] = {}

    class Client:
        def get_run(self, run_id):
            return _Run(params)

    monkeypatch.setattr(stage2, "MlflowClient", Client)
    cat = config.CANDIDATES[0]
    unet = config.UNET_CANDIDATES[0]
    assert stage2.candidate_window_s(cat) == config.WINDOW_S
    with pytest.raises(ValueError, match="trace_window_s"):
        stage2.candidate_window_s(unet)
    params["trace_window_s"] = "0.1"
    assert stage2.candidate_window_s(unet) == 0.1
    assert stage2.candidate_window_s(cat) == 0.1  # a recorded width always wins


def test_definitions_and_rule_text() -> None:
    cat, unet = stage2.catboost_definition(), stage2.unet_definition()
    assert stage2.rule_text(cat.candidates, cat.params) == stage2.RULE
    text = stage2.rule_text(unet.candidates, unet.params)
    assert "Configuration 27 (c27)" in text and "configuration 27" in text
    assert unet.contrasts == () and unet.cross_model == config.CATBOOST_STAGE2_SUMMARY
    assert {c.model for c in unet.candidates} == {"unet"}
    # same grid and cap, so same hashes (FR-004, FR-005)
    assert stage2.grid_hash(stage2.grid_definition(unet.params)) == stage2.grid_hash()
    assert (
        stage2.selection_hash(stage2.grid_definition(unet.params), unet.params)
        == stage2.selection_hash()
    )
    with pytest.raises(ValueError, match="reference"):
        dataclasses.replace(
            unet, params=dataclasses.replace(unet.params, reference="c26")
        )
    with pytest.raises(ValueError, match="contrast"):
        dataclasses.replace(unet, contrasts=(("x", "c27", "c21"),))


def _unet_nested(**shifts: np.ndarray) -> dict[str, pl.DataFrame]:
    out = {
        n: _per_animal(BASE - 0.001 * k * np.array([1, -1] * 4))
        for k, n in enumerate(UNET_NAMES)
    }
    out["c27"] = _per_animal(BASE)
    for n, s in shifts.items():
        out[n] = _per_animal(BASE + s)
    return out


def test_unet_selection_comparisons_and_rankings() -> None:
    d = stage2.unet_definition()
    nested = _unet_nested(c6=UP)
    provisional = {n: _per_animal(BASE - 0.05) for n in UNET_NAMES}
    sel = stage2.select_pipeline(nested, None, d.candidates, d.params)
    assert sel["chosen"] == "c6" and sel["reference"] == "c27"
    assert sel["rule"] == stage2.rule_text(d.candidates, d.params)
    comp = stage2.comparisons(provisional, nested, sel, d.candidates, d.contrasts)
    kinds = set(comp["comparison"])
    assert "class_weights" not in kinds
    assert kinds == {
        *(f"postprocessing:{n}" for n in UNET_NAMES),
        "model:provisional",
        "model:nested",
        *(f"selection:{n}" for n in UNET_NAMES if n != "c27"),
    }
    assert comp.height == 9 * len(stage2.REPORTED)
    assert stage2.top3_outcome(nested, sel, d.candidates) == "orders_differ_clearly"
    ranks = stage2.rankings_table(nested, d.candidates)
    assert ranks["candidate"].to_list() == ["c27", "c6", "c18"]
    assert ranks["nested_rank"].to_list()[1] == 1
    assert ranks.columns == [
        "candidate",
        "configuration",
        "class_weights",
        "search_auprc",
        "auprc_rank",
        "mean_nested_event_f1",
        "nested_rank",
    ]


def test_catboost_contrast_default_matches_explicit() -> None:
    nested = _nested(c25=MIXED)
    sel = stage2.select_pipeline(nested)
    implicit = stage2.comparisons(_provisional(), nested, sel)
    explicit = stage2.comparisons(
        _provisional(), nested, sel, contrasts=stage2.catboost_definition().contrasts
    )
    assert implicit.equals(explicit)


def test_cross_model_rows() -> None:
    def full(f1: np.ndarray) -> pl.DataFrame:
        extra = {m: f1 for m in stage2.CONTRAST_METRICS if m not in stage2.REPORTED}
        return _per_animal(f1).with_columns(
            **{m: pl.Series(v) for m, v in extra.items()}, auprc=pl.Series(f1)
        )

    cross = stage2.cross_model(
        "unet-stage2:c27/nested",
        full(BASE + UP),
        "catboost-stage2:c26/nested",
        full(BASE),
        0.05,
    )
    assert cross["metric"].to_list() == list(stage2.CONTRAST_METRICS)
    assert "auprc" not in cross["metric"].to_list()
    assert cross["reporting_only"].all()
    f1 = cross.filter(pl.col("metric") == "event_f1").row(0, named=True)
    assert f1["mean_diff"] == pytest.approx(UP.mean())
    assert f1["p"] == pytest.approx(0.0078125) and not f1["inside_noise"]
