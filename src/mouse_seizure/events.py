"""Event formation: turn a trace into predicted events (001 research R5; 004 research R1).

A separate stage that sees only trace-row start times, their probabilities, the row width,
the recording duration and a post-processing setting, so any model that produces a trace
can use it:

1. Row probabilities are averaged onto a ``TRACE_FS`` grid where rows overlap. A row is a
   2 s window for the feature models and one 0.1 s bin for the U-Net (005 research R1),
   whose rows therefore map one-to-one onto the grid.
2. The grid trace is median-filtered (skipped when the setting has no smoothing).
3. Hysteresis: each run of bins at or above the continuation threshold is kept if it
   reaches the onset threshold somewhere.
4. Runs closer than the merge gap are merged, then events shorter than the minimum
   duration are dropped. Merging comes first, so fragments of one event are judged on
   their combined length.

The default setting, ``PROVISIONAL``, has no smoothing and equal thresholds, so step 3 is
a plain threshold and the output is exactly feature 001's.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from mouse_seizure import config


@dataclass(frozen=True)
class PostProcessing:
    """One post-processing setting (004 data-model "PostProcessing")."""

    onset: float
    """A run of bins becomes an event only if it reaches this probability."""
    continuation: float
    """An event lasts while the trace stays at or above this; equal to ``onset`` means a
    single threshold."""
    smooth_s: float = 0.0
    """Median-filter width in seconds; 0 means no smoothing."""
    merge_gap_s: float = config.MERGE_GAP_S
    """Gaps of at most this length are merged."""
    min_duration_s: float = config.MIN_DURATION_S
    """Events shorter than this are dropped, after merging."""

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if not 0 < self.onset < 1:
            raise ValueError(f"onset must be in (0, 1), got {self.onset}")
        if not 0 < self.continuation <= self.onset:
            raise ValueError(
                f"continuation must be in (0, onset = {self.onset}], "
                f"got {self.continuation}"
            )
        for name in ("smooth_s", "merge_gap_s", "min_duration_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


PROVISIONAL = PostProcessing(
    onset=config.THRESHOLD,
    continuation=config.THRESHOLD,
    smooth_s=0.0,
    merge_gap_s=config.MERGE_GAP_S,
    min_duration_s=config.MIN_DURATION_S,
)
"""Feature 001's event formation: one 0.5 threshold, 0.5 s merge gap, 1 s minimum."""


def trace_on_grid(
    start_s: np.ndarray,
    probability: np.ndarray,
    duration_s: float,
    window_s: float = config.WINDOW_S,
) -> np.ndarray:
    """Mean probability of the rows covering each grid bin; 0 where none covers it.

    Each row covers ``window_s`` from its start. Rows starting at or past the grid's end
    are ignored.
    """
    n = round(duration_s * config.TRACE_FS)
    width = round(window_s * config.TRACE_FS)
    starts = np.round(np.asarray(start_s) * config.TRACE_FS).astype(np.int64)
    prob = np.asarray(probability, dtype=np.float64)
    inside = starts < n
    if not inside.all():
        starts, prob = starts[inside], prob[inside]
    ends = np.minimum(starts + width, n)

    total = np.zeros(n + 1)
    cover = np.zeros(n + 1)
    np.add.at(total, starts, prob)
    np.add.at(total, ends, -prob)
    np.add.at(cover, starts, 1.0)
    np.add.at(cover, ends, -1.0)
    total, cover = np.cumsum(total)[:n], np.cumsum(cover)[:n]
    return np.divide(total, cover, out=np.zeros(n), where=cover > 0.5)


def smooth(trace: np.ndarray, smooth_s: float) -> np.ndarray:
    """Median filter ``round(smooth_s × TRACE_FS)`` bins wide, forced odd (research R2).

    Returns ``trace`` itself when ``smooth_s`` is 0.
    """
    width = round(smooth_s * config.TRACE_FS)
    if width <= 1:
        return trace
    width += 1 - width % 2
    return ndimage.median_filter(trace, size=width, mode="nearest")


def hysteresis(trace: np.ndarray, onset: float, continuation: float) -> np.ndarray:
    """Bins in runs at or above ``continuation`` that reach ``onset`` (research R3)."""
    above = np.asarray(trace) >= continuation
    diff = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
    starts = np.flatnonzero(diff == 1)
    if len(starts) == 0:
        return above
    ends = np.flatnonzero(diff == -1)
    peaks = np.maximum.reduceat(trace, starts)
    # reduceat over [start_i, start_{i+1}) includes the gap after each run, but the gap
    # holds values below continuation <= onset, so it never lifts a run's peak to onset.
    keep = peaks >= onset
    delta = np.zeros(len(above) + 1, dtype=np.int32)
    delta[starts[keep]] += 1
    delta[ends[keep]] -= 1
    return np.cumsum(delta[:-1]) > 0


def grid_to_events(
    above: np.ndarray,
    merge_gap_s: float = config.MERGE_GAP_S,
    min_duration_s: float = config.MIN_DURATION_S,
) -> np.ndarray:
    """``(k, 2)`` events in seconds from a boolean grid: merge gaps, then drop short runs."""
    padded = np.concatenate(([0], np.asarray(above, dtype=np.int8), [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if len(starts) == 0:
        return np.empty((0, 2))

    merge_bins = round(merge_gap_s * config.TRACE_FS)
    separate = (starts[1:] - ends[:-1]) > merge_bins
    starts = starts[np.concatenate(([True], separate))]
    ends = ends[np.concatenate((separate, [True]))]

    min_bins = round(min_duration_s * config.TRACE_FS)
    keep = (ends - starts) >= min_bins
    return np.column_stack([starts[keep], ends[keep]]) / config.TRACE_FS


def events_from_grid(trace: np.ndarray, setting: PostProcessing) -> np.ndarray:
    """Steps 2–4 on a grid trace: smooth, hysteresis, merge and minimum duration."""
    smoothed = smooth(trace, setting.smooth_s)
    mask = hysteresis(smoothed, setting.onset, setting.continuation)
    return grid_to_events(mask, setting.merge_gap_s, setting.min_duration_s)


def form_events(
    start_s: np.ndarray,
    probability: np.ndarray,
    duration_s: float,
    setting: PostProcessing = PROVISIONAL,
    window_s: float = config.WINDOW_S,
) -> np.ndarray:
    """Predicted events for one recording, from its trace of rows ``window_s`` wide."""
    trace = trace_on_grid(start_s, probability, duration_s, window_s)
    return events_from_grid(trace, setting)
