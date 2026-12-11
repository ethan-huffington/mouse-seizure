import inspect
import math

import numpy as np
import polars as pl
import pytest

from mouse_seizure import config, scoring
from mouse_seizure.scoring import (
    METRIC_JOBS,
    active_parameters,
    animal_metrics,
    score_recording,
    summarise,
)

FORBIDDEN = ("param", "tolerance", "overlap", "duration_between", "max_event")


def test_active_parameters_are_rodent_scale() -> None:
    assert active_parameters() == config.SCORING.as_dict()
    assert active_parameters()["toleranceStart"] == 0.5
    assert active_parameters()["minDurationBetweenEvents"] == 0.5


def test_no_public_function_accepts_scoring_parameters() -> None:
    funcs = [
        f
        for name, f in inspect.getmembers(scoring, inspect.isfunction)
        if f.__module__ == scoring.__name__ and not name.startswith("_")
    ]
    assert funcs
    for f in funcs:
        for p in inspect.signature(f).parameters:
            assert not any(word in p.lower() for word in FORBIDDEN), (f.__name__, p)


def _ev(*pairs: tuple[float, float]) -> np.ndarray:
    return np.array(pairs, dtype=float).reshape(-1, 2)


def _labels(n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros(n, dtype=np.int8)
    labels[:3] = 1
    return labels, np.linspace(1, 0, n)


def test_no_predictions_gives_zero_sensitivity_and_false_alarms() -> None:
    counts = score_recording(_ev((10, 15), (100, 104)), _ev(), duration_s=3600.0)
    m = animal_metrics([counts], *_labels())
    assert m["event_sensitivity"] == 0.0
    assert m["false_alarms_per_hour"] == 0.0
    assert math.isnan(m["event_precision"])


def test_perfect_prediction() -> None:
    ref = _ev((10, 15), (100, 104))
    m = animal_metrics([score_recording(ref, ref, 3600.0)], *_labels())
    assert m["event_sensitivity"] == 1.0
    assert m["event_precision"] == 1.0
    assert m["event_f1"] == 1.0
    assert m["sample_f1"] == pytest.approx(1.0)
    assert m["cohen_kappa"] == pytest.approx(1.0)
    assert m["burden_error_eph"] == 0.0


def test_false_alarm_rate_per_hour() -> None:
    counts = score_recording(
        _ev((10, 15)), _ev((10, 15), (500, 502), (900, 903)), 7200.0
    )
    m = animal_metrics([counts], *_labels())
    assert m["false_alarms_per_hour"] == pytest.approx(1.0)
    assert m["burden_error_eph"] == pytest.approx(3 / 2 - 1 / 2)
    assert m["abs_burden_error_eph"] == pytest.approx(1.0)


def test_pooling_sums_counts_without_concatenating() -> None:
    # Ref events at the end of A and the start of B would merge if concatenated.
    a = score_recording(_ev((9.0, 10.0)), _ev((9.0, 10.0)), 10.0)
    b = score_recording(_ev((0.0, 1.0)), _ev(), 10.0)
    m = animal_metrics([a, b], *_labels())
    assert m["n_ref_events_scored"] == 2
    assert m["event_sensitivity"] == 0.5
    assert m["n_recordings"] == 2
    assert m["hours"] == pytest.approx(20 / 3600)


def test_scorer_merges_close_reference_events() -> None:
    counts = score_recording(_ev((10, 12), (12.3, 14)), _ev(), 60.0)
    assert counts.n_ref_annotated == 2
    assert counts.ref_true == 1


def test_auprc_and_prevalence() -> None:
    labels, probs = _labels()
    m = animal_metrics([score_recording(_ev(), _ev(), 60.0)], labels, probs)
    assert m["auprc"] == pytest.approx(1.0)
    assert m["prevalence"] == pytest.approx(0.3)
    assert m["auprc_beats_prevalence"] is True


def test_every_metric_has_a_job() -> None:
    m = animal_metrics([score_recording(_ev((1, 3)), _ev((1, 3)), 60.0)], *_labels())
    assert set(METRIC_JOBS) <= set(m)


def test_summarise_ddof1_and_n_excludes_nan() -> None:
    per_animal = pl.DataFrame(
        {
            "evaluation_animal": ["a", "b", "c"],
            "event_sensitivity": [0.2, 0.4, 0.9],
            "event_precision": [0.5, float("nan"), 0.7],
        }
    )
    summary = summarise(per_animal).filter(pl.col("metric") == "event_sensitivity")
    assert summary["mean"][0] == pytest.approx(0.5)
    assert summary["sd"][0] == pytest.approx(np.std([0.2, 0.4, 0.9], ddof=1))
    assert summary["n"][0] == 3
    prec = summarise(per_animal).filter(pl.col("metric") == "event_precision")
    assert prec["n"][0] == 2
    assert prec["mean"][0] == pytest.approx(0.6)
