import numpy as np

from mouse_seizure.baseline import fit, predict_proba


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(np.int8)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    X[y == 1] += 2.0
    return X, y


def test_probabilities_in_unit_interval() -> None:
    X, y = _data()
    p = predict_proba(fit(X, y), X)
    assert p.shape == (2000,)
    assert ((p >= 0) & (p <= 1)).all()
    assert p[y == 1].mean() > p[y == 0].mean()


def test_deterministic() -> None:
    X, y = _data()
    np.testing.assert_array_equal(
        predict_proba(fit(X, y), X), predict_proba(fit(X, y), X)
    )
