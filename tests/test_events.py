import inspect

import numpy as np
import pytest
from scipy import ndimage

from mouse_seizure import config
from mouse_seizure.events import (
    PROVISIONAL,
    PostProcessing,
    events_from_grid,
    form_events,
    grid_to_events,
    hysteresis,
    smooth,
    trace_on_grid,
)


def _grid(*runs: tuple[float, float], seconds: float = 30.0) -> np.ndarray:
    above = np.zeros(round(seconds * config.TRACE_FS), dtype=bool)
    for on, off in runs:
        above[round(on * config.TRACE_FS) : round(off * config.TRACE_FS)] = True
    return above


def test_signature_is_trace_and_duration_only() -> None:
    # The extra arguments are post-processing configuration (004) and the trace's row
    # width (005), not model input.
    params = inspect.signature(form_events).parameters
    assert list(params) == [
        "start_s",
        "probability",
        "duration_s",
        "setting",
        "window_s",
    ]
    assert params["setting"].default is PROVISIONAL
    assert params["window_s"].default == config.WINDOW_S


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_default_window_width_is_unchanged(seed: int) -> None:
    rng = np.random.default_rng(seed)
    starts = np.arange(0.0, 118.0 + 1e-9, config.STEP_S)
    p = rng.random(len(starts))
    default = trace_on_grid(starts, p, 120.0)
    explicit = trace_on_grid(starts, p, 120.0, window_s=config.WINDOW_S)
    assert np.array_equal(default, explicit)
    assert np.array_equal(
        form_events(starts, p, 120.0), form_events(starts, p, 120.0, PROVISIONAL, 2.0)
    )


def test_bin_rows_map_one_to_one_onto_the_grid() -> None:
    # 005 research R1-R2: one 0.1 s row per grid bin, plus a partial last row that starts
    # at the grid's end and is dropped.
    rng = np.random.default_rng(0)
    duration = 12.65  # round(126.5) = 126 grid bins; ceil(126.5) = 127 rows
    starts = np.arange(127) * config.TRACE_BIN_S
    p = rng.random(127)
    grid = trace_on_grid(starts, p, duration, window_s=config.TRACE_BIN_S)
    assert len(grid) == 126
    assert np.array_equal(grid, p[:126])


def test_bin_rows_form_events_at_bin_resolution() -> None:
    p = np.zeros(300)
    p[100:117] = 0.9  # 1.7 s above threshold, starting at 10.0 s
    starts = np.arange(300) * config.TRACE_BIN_S
    pred = form_events(starts, p, 30.0, window_s=config.TRACE_BIN_S)
    assert np.allclose(pred, [[10.0, 11.7]])
    # The same rows read as 2 s windows would smear the event past its end.
    wide = form_events(starts, p, 30.0)
    assert wide[0, 1] > 12.0


def test_close_runs_merge_then_duration_filter() -> None:
    # Two 0.6 s runs 0.4 s apart: each alone is too short, merged (1.6 s) is kept.
    events = grid_to_events(_grid((5.0, 5.6), (6.0, 6.6)))
    np.testing.assert_allclose(events, [[5.0, 6.6]])


def test_gap_at_merge_limit_merges_and_wider_gap_does_not() -> None:
    merged = grid_to_events(_grid((1.0, 2.5), (3.0, 4.5)))  # gap 0.5 s
    np.testing.assert_allclose(merged, [[1.0, 4.5]])
    apart = grid_to_events(_grid((1.0, 2.5), (3.1, 4.6)))  # gap 0.6 s
    np.testing.assert_allclose(apart, [[1.0, 2.5], [3.1, 4.6]])


def test_short_run_dropped() -> None:
    assert grid_to_events(_grid((2.0, 2.9))).shape == (0, 2)
    np.testing.assert_allclose(grid_to_events(_grid((2.0, 3.0))), [[2.0, 3.0]])


def test_form_events_properties() -> None:
    rng = np.random.default_rng(0)
    duration = 600.0
    start = np.arange(0, duration - config.WINDOW_S + 1e-9, config.STEP_S)
    prob = rng.random(len(start))
    events = form_events(start, prob, duration)
    assert len(events) > 0
    dur = events[:, 1] - events[:, 0]
    gaps = events[1:, 0] - events[:-1, 1]
    assert (dur >= config.MIN_DURATION_S - 1e-9).all()
    assert (gaps > config.MERGE_GAP_S).all()
    assert events.min() >= 0 and events.max() <= duration


def test_no_events_when_below_threshold() -> None:
    start = np.arange(0, 58.5, 0.5)
    events = form_events(start, np.full(len(start), 0.2), 60.0)
    assert events.shape == (0, 2)


def test_uncovered_tail_is_zero() -> None:
    start = np.arange(0, 8.5, 0.5)  # last window starts at 8.0 s, ends at 10.0 s
    trace = trace_on_grid(start, np.ones(len(start)), 20.0)
    assert len(trace) == 200
    assert (trace[:100] == 1).all()
    assert (trace[100:] == 0).all()


def test_overlap_average() -> None:
    # Windows at 0 and 0.5 s: bins 5..19 are covered by both and average 0.5.
    trace = trace_on_grid(np.array([0.0, 0.5]), np.array([1.0, 0.0]), 5.0)
    assert (trace[:5] == 1).all()
    np.testing.assert_allclose(trace[5:20], 0.5)
    assert (trace[20:25] == 0).all()


# --- post-processing settings (004) ----------------------------------------------


def _feature_001(start_s, probability, duration_s) -> np.ndarray:
    """Feature 001's event formation, frozen here: threshold, merge, minimum duration."""
    trace = trace_on_grid(start_s, probability, duration_s)
    above = trace >= 0.5
    padded = np.concatenate(([0], above.astype(np.int8), [0]))
    diff = np.diff(padded)
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    if len(starts) == 0:
        return np.empty((0, 2))
    separate = (starts[1:] - ends[:-1]) > 5
    starts = starts[np.concatenate(([True], separate))]
    ends = ends[np.concatenate((separate, [True]))]
    keep = (ends - starts) >= 10
    return np.column_stack([starts[keep], ends[keep]]) / 10


def _label_hysteresis(trace, onset, continuation) -> np.ndarray:
    labels, n = ndimage.label(trace >= continuation)
    if n == 0:
        return np.zeros(len(trace), dtype=bool)
    peaks = ndimage.maximum(trace, labels, index=np.arange(1, n + 1))
    keep = np.concatenate(([False], np.asarray(peaks) >= onset))
    return keep[labels]


def test_provisional_is_built_from_config() -> None:
    assert PROVISIONAL == PostProcessing(0.5, 0.5, 0.0, 0.5, 1.0)
    assert PROVISIONAL.onset == config.THRESHOLD == PROVISIONAL.continuation
    assert PROVISIONAL.merge_gap_s == config.MERGE_GAP_S
    assert PROVISIONAL.min_duration_s == config.MIN_DURATION_S
    assert PROVISIONAL.smooth_s == 0


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"onset": 0.5, "continuation": 0.6}, "continuation"),
        ({"onset": 1.0, "continuation": 0.5}, "onset"),
        ({"onset": 0.5, "continuation": 0.0}, "continuation"),
        ({"smooth_s": -1.0}, "smooth_s"),
        ({"merge_gap_s": -0.5}, "merge_gap_s"),
        ({"min_duration_s": -1.0}, "min_duration_s"),
    ],
)
def test_post_processing_rejects_bad_values(kwargs: dict, field: str) -> None:
    base = {
        "onset": 0.5,
        "continuation": 0.5,
        "smooth_s": 0.0,
        "merge_gap_s": 0.5,
        "min_duration_s": 1.0,
    }
    with pytest.raises(ValueError, match=field):
        PostProcessing(**{**base, **kwargs})


@pytest.mark.parametrize("seed", range(5))
def test_provisional_reproduces_feature_001(seed: int) -> None:
    rng = np.random.default_rng(seed)
    duration = 900.0
    start = np.arange(0, duration - config.WINDOW_S + 1e-9, config.STEP_S)
    # Slowly varying probabilities so events of many lengths occur.
    prob = np.clip(np.convolve(rng.random(len(start)), np.ones(9) / 9, "same"), 0, 1)
    prob = np.clip(prob + rng.normal(0, 0.15, len(start)), 0, 1)
    expected = _feature_001(start, prob, duration)
    assert len(expected) > 0
    np.testing.assert_array_equal(form_events(start, prob, duration), expected)
    np.testing.assert_array_equal(
        form_events(start, prob, duration, PROVISIONAL), expected
    )


def test_hysteresis_keeps_runs_that_reach_onset() -> None:
    trace = np.array([0.0, 0.6, 0.95, 0.6, 0.0, 0.6, 0.7, 0.6, 0.0])
    out = hysteresis(trace, onset=0.9, continuation=0.5)
    np.testing.assert_array_equal(out, [0, 1, 1, 1, 0, 0, 0, 0, 0])


def test_hysteresis_with_equal_thresholds_is_a_plain_threshold() -> None:
    trace = np.random.default_rng(1).random(500)
    np.testing.assert_array_equal(hysteresis(trace, 0.6, 0.6), trace >= 0.6)


@pytest.mark.parametrize("seed", range(10))
def test_hysteresis_matches_labelling(seed: int) -> None:
    rng = np.random.default_rng(seed)
    trace = np.convolve(rng.random(2_000), np.ones(7) / 7, "same")
    trace[:3] = 0.9  # runs touching both ends
    trace[-3:] = 0.9
    for onset, continuation in [(0.6, 0.4), (0.55, 0.55), (0.7, 0.5), (0.99, 0.1)]:
        np.testing.assert_array_equal(
            hysteresis(trace, onset, continuation),
            _label_hysteresis(trace, onset, continuation),
        )


def test_hysteresis_empty_and_all_above() -> None:
    assert not hysteresis(np.zeros(10), 0.5, 0.3).any()
    assert hysteresis(np.ones(10), 0.5, 0.3).all()
    assert hysteresis(np.array([]), 0.5, 0.3).shape == (0,)


def test_smooth_zero_is_identity() -> None:
    trace = np.random.default_rng(2).random(100)
    assert smooth(trace, 0.0) is trace


def test_smooth_removes_a_spike_and_keeps_plateau_edges() -> None:
    trace = np.zeros(300)
    trace[50] = 1.0  # one-bin spike
    trace[100:200] = 1.0  # 10 s plateau
    out = smooth(trace, 1.0)  # 11 bins
    assert out[50] == 0.0
    np.testing.assert_array_equal(out[100:200], 1.0)
    assert out[99] == 0.0 and out[200] == 0.0


def test_smooth_width_is_odd() -> None:
    # 2 s is 20 bins, forced to 21: a 10-bin spike survives, an 11-bin one too.
    trace = np.zeros(200)
    trace[50:60] = 1.0
    assert smooth(trace, 2.0)[50:60].max() == 0.0
    trace[100:111] = 1.0
    assert smooth(trace, 2.0)[105] == 1.0


def test_grid_to_events_explicit_defaults_match() -> None:
    above = _grid((1.0, 2.5), (3.0, 4.5), (8.0, 8.8), (10.0, 13.0))
    np.testing.assert_array_equal(
        grid_to_events(above),
        grid_to_events(above, config.MERGE_GAP_S, config.MIN_DURATION_S),
    )


def test_grid_to_events_with_wider_merge_and_longer_minimum() -> None:
    above = _grid((1.0, 2.0), (3.5, 4.0), (10.0, 11.5))
    np.testing.assert_allclose(
        grid_to_events(above, 2.0, 0.5), [[1.0, 4.0], [10.0, 11.5]]
    )
    np.testing.assert_allclose(grid_to_events(above, 0.5, 1.5), [[10.0, 11.5]])


def test_events_from_grid_pipeline() -> None:
    trace = np.zeros(300)
    trace[100:140] = 0.7  # continuation-only run around a peak
    trace[120] = 0.95
    trace[200:240] = 0.7  # never reaches onset
    setting = PostProcessing(0.9, 0.6, 0.0, 0.5, 1.0)
    np.testing.assert_allclose(events_from_grid(trace, setting), [[10.0, 14.0]])
