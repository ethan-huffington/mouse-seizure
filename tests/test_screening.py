import numpy as np
import pandas as pd
import polars as pl
import pytest
from tsfresh.feature_selection.relevance import calculate_relevance_table

from mouse_seizure import config
from mouse_seizure.loao import Fold, GroupFold
from mouse_seizure.screening import matched_sample, screen_fold

ANIMALS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8)]
FOLD = Fold("train_M9", tuple(ANIMALS))


def _table(animal: str, seed: int, separating: bool = True) -> pl.DataFrame:
    """3 h of windows; 30 six-second events clustered in the first 80 min.

    - ``good`` separates seizure from non-seizure windows (if ``separating``).
    - ``drift`` follows event density over hours: irrelevant locally, but correlated
      with the label when windows are compared across the whole recording.
    - ``noise`` is independent of everything; ``flat`` is constant.
    """
    rng = np.random.default_rng(seed)
    n = 3 * 3600 * 2
    start = np.arange(n) * config.STEP_S
    label = np.zeros(n, dtype=np.int8)
    for k in range(30):
        on = 200 + k * 300  # one event every 150 s, all in the first ~80 min
        label[on : on + 12] = 1
    drift = np.where(start < 80 * 60, 1.0, -1.0) + 0.05 * rng.normal(size=n)
    good = rng.normal(size=n) + (3.0 * label if separating else 0.0)
    return pl.DataFrame(
        {
            "recording_id": [f"Day1_{animal[6:]}"] * n,
            "animal_id": [animal] * n,
            "start_s": start,
            "label": label,
            "good": good.astype(np.float32),
            "drift": drift.astype(np.float32),
            "noise": rng.normal(size=n).astype(np.float32),
            "flat": np.zeros(n, dtype=np.float32),
        }
    )


def _training(n_separating: int = 7) -> dict[str, list[pl.DataFrame]]:
    return {
        a: [_table(a, seed=k, separating=k < n_separating)]
        for k, a in enumerate(ANIMALS)
    }


def test_matched_sample_pairs() -> None:
    table = _table("train_M1", 0)
    sample = matched_sample(table, seed=0)
    pos, neg = sample.filter(pl.col("label") == 1), sample.filter(pl.col("label") == 0)
    assert pos.height == neg.height == 30
    # Each positive is the middle window of its run (runs start at 200 + 300k, 12 long).
    expected = (200 + 300 * np.arange(30) + 5) * config.STEP_S
    np.testing.assert_allclose(np.sort(pos["start_s"].to_numpy()), expected)
    # Each negative starts 10-60 s before the run's first window or after its last.
    lo, hi = config.SCREENING.match_window_s
    for on_s, neg_s in zip(
        np.sort(expected) - 5 * config.STEP_S, np.sort(neg["start_s"].to_numpy())
    ):
        last_s = on_s + 11 * config.STEP_S
        before = lo <= on_s - neg_s <= hi
        after = lo <= neg_s - last_s <= hi
        assert before or after
    assert {f"probe_drift_{i}" for i in range(config.SCREENING.n_probes)} <= set(
        sample.columns
    )


def test_matched_sample_deterministic() -> None:
    table = _table("train_M1", 0)
    assert matched_sample(table, seed=0).equals(matched_sample(table, seed=0))


def test_run_without_eligible_negative_is_skipped() -> None:
    n = 200
    label = np.ones(n, dtype=np.int8)
    label[:5] = 0  # negatives exist, but none 10-60 s from the run
    table = pl.DataFrame(
        {
            "recording_id": ["Day1_M1"] * n,
            "animal_id": ["train_M1"] * n,
            "start_s": np.arange(n) * config.STEP_S,
            "label": label,
            "good": np.zeros(n, dtype=np.float32),
        }
    )
    assert matched_sample(table, seed=0).height == 0


def test_naive_pooled_test_would_accept_drift() -> None:
    """Guard for the next test: without matching, drift looks relevant."""
    t = _table("train_M1", 0)
    tab = calculate_relevance_table(
        t.select("good", "drift").to_pandas(),
        pd.Series(t["label"].to_numpy()),
        n_jobs=0,
    )
    assert bool(tab.loc["drift", "relevant"])


def test_screen_selects_separating_and_rejects_drift_noise_flat() -> None:
    s = screen_fold(FOLD, _training())
    sel = dict(zip(s.selection["feature"], s.selection["votes"]))
    assert s.selected == ("good",)
    assert sel["good"] == 7
    assert sel["drift"] < config.SCREENING.min_votes
    assert sel["noise"] < config.SCREENING.min_votes
    assert sel["flat"] == 0
    assert s.probe_failures == 0


def test_feature_relevant_in_only_three_animals_is_rejected() -> None:
    training = _training(n_separating=3)
    for k, a in enumerate(
        ANIMALS
    ):  # keep one always-relevant feature so a fold succeeds
        training[a] = [
            t.with_columns((pl.col("label") * 4.0 + pl.col("noise")).alias("strong"))
            for t in training[a]
        ]
    s = screen_fold(FOLD, training)
    votes = dict(zip(s.selection["feature"], s.selection["votes"]))
    assert votes["good"] == 3
    assert "good" not in s.selected
    assert "strong" in s.selected


def test_constant_feature_recorded() -> None:
    s = screen_fold(FOLD, _training())
    flat = s.table.filter(pl.col("feature") == "flat")
    assert flat["constant"].all()
    assert flat["p_value"].is_nan().all()
    assert not flat["relevant"].any()


def test_no_selection_raises_naming_fold() -> None:
    training = {a: [t.drop("good")] for a, ts in _training().items() for t in ts}
    with pytest.raises(ValueError, match="train_M9"):
        screen_fold(FOLD, training)


def test_screening_table_schema() -> None:
    s = screen_fold(FOLD, _training())
    assert s.table.schema == {
        "evaluation_animal": pl.String,
        "training_animal": pl.String,
        "feature": pl.String,
        "is_probe": pl.Boolean,
        "constant": pl.Boolean,
        "p_value": pl.Float64,
        "relevant": pl.Boolean,
        "n_pairs": pl.Int64,
    }
    n_cols = 4 + config.SCREENING.n_probes
    assert s.table.height == len(ANIMALS) * n_cols
    assert set(s.table["training_animal"]) == set(ANIMALS)
    assert not s.selection["feature"].str.starts_with("probe_").any()


def test_evaluation_animal_is_refused() -> None:
    training = _training()
    training["train_M9"] = [_table("train_M9", 99)]
    with pytest.raises(ValueError, match="evaluation animal"):
        screen_fold(FOLD, training)


GROUP = GroupFold(
    ("train_M1", "train_M2"),
    tuple(a for a in ANIMALS if a not in ("train_M1", "train_M2")) + ("train_M9",),
)


def _group_training() -> dict[str, list[pl.DataFrame]]:
    return {a: [_table(a, seed=k)] for k, a in enumerate(GROUP.training_animals)}


def test_screen_group_fold() -> None:
    s = screen_fold(GROUP, _group_training())
    assert s.selected == ("good",)
    assert set(s.table["evaluation_animal"]) == {"train_M1+train_M2"}
    assert s.table["training_animal"].n_unique() == 6


def test_group_fold_refuses_held_out_animals() -> None:
    training = _group_training()
    training["train_M2"] = [_table("train_M2", 99)]
    with pytest.raises(ValueError, match="train_M1\\+train_M2"):
        screen_fold(GROUP, training)
