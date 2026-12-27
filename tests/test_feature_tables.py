"""Dataset totals against the real feature-table cache. Skips until compute_features.py has run."""

import numpy as np
import polars as pl
import pytest

from mouse_seizure import config
from mouse_seizure.features import FEATURE_NAMES

TABLES = sorted(config.FEATURE_TABLES_DIR.glob("*.parquet"))

pytestmark = pytest.mark.skipif(
    not TABLES, reason="no feature tables: run experiments/compute_features.py"
)


def test_forty_training_tables_and_no_test_split() -> None:
    names = [p.stem for p in TABLES]
    assert len(names) == 40
    assert all(n.startswith("Day") for n in names)


@pytest.mark.parametrize("path", TABLES, ids=lambda p: p.stem)
def test_table_aligns_and_is_finite(path) -> None:
    table = pl.read_parquet(path)
    windows = pl.read_parquet(config.WINDOWS_DIR / path.name)
    base = ["recording_id", "animal_id", "start_s", "label"]
    assert table.select(base).equals(windows.select(base))
    values = table.select(FEATURE_NAMES).to_numpy()
    assert np.isfinite(values).all()


def test_screening_on_every_real_fold() -> None:
    """Every fold selects features and no drift probe reaches the vote (002 T015)."""
    from mouse_seizure import loao, screening

    tables = [pl.read_parquet(p) for p in TABLES]
    by_animal: dict[str, list[pl.DataFrame]] = {}
    for t in tables:
        by_animal.setdefault(t["animal_id"][0], []).append(t)
    for fold in loao.folds(list(by_animal)):
        training = {a: by_animal[a] for a in fold.training_animals}
        s = screening.screen_fold(fold, training)
        assert s.selected
        assert s.probe_failures == 0
