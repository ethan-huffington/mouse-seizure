"""Dataset totals against the real prepared cache. Skips until experiments/prepare_data.py has run."""

import json

import pytest

from mouse_seizure import config, prepare

MANIFEST = config.PREPARED_DIR / "manifest.json"

pytestmark = pytest.mark.skipif(
    not MANIFEST.is_file(),
    reason="no prepared cache: run experiments/prepare_data.py",
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def test_training_totals(manifest) -> None:
    totals = prepare.dataset_totals(manifest, "train")
    assert totals["recordings"] == 40
    assert totals["animals"] == 8
    assert totals["events"] == 22_570
    assert totals["hours"] == pytest.approx(962.2, abs=0.1)
    assert totals["excluded"] == 0


def test_training_animals(manifest) -> None:
    animals = {r["animal_id"] for r in manifest["recordings"] if r["split"] == "train"}
    assert animals == {f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)}


def test_test_split(manifest) -> None:
    test = [r for r in manifest["recordings"] if r["split"] == "test"]
    assert len(test) == 10
    assert len({r["animal_id"] for r in test}) == 10
    assert all(r["animal_id"].startswith("test_") for r in test)
    assert not any(r["excluded"] for r in test)
