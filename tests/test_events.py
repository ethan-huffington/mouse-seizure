import inspect

import numpy as np

from mouse_seizure import config
from mouse_seizure.events import form_events, grid_to_events, trace_on_grid


def _grid(*runs: tuple[float, float], seconds: float = 30.0) -> np.ndarray:
    above = np.zeros(round(seconds * config.TRACE_FS), dtype=bool)
    for on, off in runs:
        above[round(on * config.TRACE_FS) : round(off * config.TRACE_FS)] = True
    return above


def test_signature_is_trace_and_duration_only() -> None:
    assert list(inspect.signature(form_events).parameters) == [
        "start_s",
        "probability",
        "duration_s",
    ]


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
