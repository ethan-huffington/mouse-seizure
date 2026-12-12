import numpy as np
import polars as pl
import pytest
from test_screening import ANIMALS, FOLD, _training

from mouse_seizure import catboost_model, config


@pytest.fixture
def small_catboost(monkeypatch):
    monkeypatch.setattr(config, "CATBOOST", {**config.CATBOOST, "iterations": 50})


def _xy(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(2000) < 0.2).astype(np.int8)
    X = rng.normal(size=(2000, 3)) + np.outer(y, [2.0, 0.0, 0.5])
    return X, y


def test_fit_writes_no_files(small_catboost, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    catboost_model.fit(*_xy())
    assert list(tmp_path.iterdir()) == []


def test_fit_is_deterministic_and_bounded(small_catboost) -> None:
    X, y = _xy()
    p1 = catboost_model.predict_proba(catboost_model.fit(X, y), X)
    p2 = catboost_model.predict_proba(catboost_model.fit(X, y), X)
    np.testing.assert_array_equal(p1, p2)
    assert p1.shape == (len(y),)
    assert ((p1 >= 0) & (p1 <= 1)).all()


def test_importances_sum_to_100(small_catboost) -> None:
    X, y = _xy()
    imp = catboost_model.importances(catboost_model.fit(X, y), ["a", "b", "c"])
    assert imp.schema == {"feature": pl.String, "importance": pl.Float64}
    assert imp["feature"].to_list() == ["a", "b", "c"]
    assert imp["importance"].sum() == pytest.approx(100.0)
    assert imp["importance"][0] > imp["importance"][1]


def test_fit_fold_uses_selected_columns(small_catboost) -> None:
    fit = catboost_model.fit_fold(FOLD, _training())
    assert set(fit.artifacts) == {"screening", "importances"}
    assert fit.params["n_selected"] == "1"
    assert fit.params["selected_features"] == "good"
    assert fit.metrics == {"probe_failures": 0.0}
    assert fit.artifacts["importances"]["feature"].to_list() == ["good"]

    table = _training()[ANIMALS[0]][0]
    p = fit.predict(table)
    # Only the selected column matters: scrambling the others changes nothing.
    scrambled = table.with_columns(
        pl.col("drift").shuffle(seed=1), pl.col("noise").shuffle(seed=2)
    )
    np.testing.assert_array_equal(p, fit.predict(scrambled))
    labels = table["label"].to_numpy()
    assert p[labels == 1].mean() > p[labels == 0].mean()


def test_fit_overlays_params_on_config() -> None:
    model = catboost_model.fit(*_xy(), {"depth": 2, "iterations": 10})
    p = model.get_all_params()
    assert p["depth"] == 2
    assert p["random_seed"] == config.CATBOOST["random_seed"]
    assert model.tree_count_ == 10


def test_make_fit_fold_uses_params(small_catboost) -> None:
    fit = catboost_model.make_fit_fold({"iterations": 30})(FOLD, _training())
    assert fit.params["tree_count"] == "30"
    assert float(fit.params["learning_rate"]) > 0


def test_default_make_fit_fold_matches_fit_fold(small_catboost) -> None:
    table = _training()[ANIMALS[0]][0]
    a = catboost_model.make_fit_fold()(FOLD, _training()).predict(table)
    b = catboost_model.fit_fold(FOLD, _training()).predict(table)
    np.testing.assert_array_equal(a, b)
