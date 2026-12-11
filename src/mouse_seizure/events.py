"""Event formation: turn a trace into predicted events (research R5; FR-011, FR-012).

A separate stage that sees only window start times, window probabilities and the recording
duration, so any model that produces a trace can use it. Window probabilities are averaged
onto a ``TRACE_FS`` grid where windows overlap, thresholded, merged across short gaps,
then filtered by duration. Merging comes first, so fragments of one event are judged on
their combined length.
"""

import numpy as np

from mouse_seizure import config


def trace_on_grid(
    start_s: np.ndarray, probability: np.ndarray, duration_s: float
) -> np.ndarray:
    """Mean probability of the windows covering each grid bin; 0 where none covers it."""
    n = round(duration_s * config.TRACE_FS)
    width = round(config.WINDOW_S * config.TRACE_FS)
    starts = np.round(np.asarray(start_s) * config.TRACE_FS).astype(np.int64)
    ends = np.minimum(starts + width, n)
    prob = np.asarray(probability, dtype=np.float64)

    total = np.zeros(n + 1)
    cover = np.zeros(n + 1)
    np.add.at(total, starts, prob)
    np.add.at(total, ends, -prob)
    np.add.at(cover, starts, 1.0)
    np.add.at(cover, ends, -1.0)
    total, cover = np.cumsum(total)[:n], np.cumsum(cover)[:n]
    return np.divide(total, cover, out=np.zeros(n), where=cover > 0.5)


def grid_to_events(above: np.ndarray) -> np.ndarray:
    """``(k, 2)`` events in seconds from a boolean grid: merge gaps, then drop short runs."""
    padded = np.concatenate(([0], np.asarray(above, dtype=np.int8), [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if len(starts) == 0:
        return np.empty((0, 2))

    merge_bins = round(config.MERGE_GAP_S * config.TRACE_FS)
    separate = (starts[1:] - ends[:-1]) > merge_bins
    starts = starts[np.concatenate(([True], separate))]
    ends = ends[np.concatenate((separate, [True]))]

    min_bins = round(config.MIN_DURATION_S * config.TRACE_FS)
    keep = (ends - starts) >= min_bins
    return np.column_stack([starts[keep], ends[keep]]) / config.TRACE_FS


def form_events(
    start_s: np.ndarray, probability: np.ndarray, duration_s: float
) -> np.ndarray:
    """Predicted events for one recording, from its trace."""
    trace = trace_on_grid(start_s, probability, duration_s)
    return grid_to_events(trace >= config.THRESHOLD)
