"""The feature model: per-fold screening, then CatBoost on the selected features (R5).

CatBoost runs with library defaults, unweighted, with a fixed seed (``config.CATBOOST``).
"""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from mouse_seizure import config
from mouse_seizure.loao import Fold, FoldFit, training_frame
from mouse_seizure.screening import screen_fold


def fit(X: np.ndarray, y: np.ndarray) -> CatBoostClassifier:
    """Fit CatBoost with the fixed settings."""
    model = CatBoostClassifier(**config.CATBOOST)
    return model.fit(X, y)


def predict_proba(model: CatBoostClassifier, X: np.ndarray) -> np.ndarray:
    """Seizure probability per window."""
    return model.predict_proba(X)[:, 1]


def importances(model: CatBoostClassifier, names: list[str]) -> pl.DataFrame:
    """PredictionValuesChange per feature; sums to 100."""
    return pl.DataFrame(
        {
            "feature": names,
            "importance": model.get_feature_importance().astype(np.float64),
        },
        schema={"feature": pl.String, "importance": pl.Float64},
    )


def fit_fold(fold: Fold, training_tables: dict[str, list[pl.DataFrame]]) -> FoldFit:
    """Screen the fold's candidates, then fit on the selected ones (``loao.run`` callable)."""
    screening = screen_fold(fold, training_tables)
    selected = list(screening.selected)
    train = training_frame(training_tables)
    model = fit(train.select(selected).to_numpy(), train["label"].to_numpy())
    return FoldFit(
        predict=lambda table: predict_proba(model, table.select(selected).to_numpy()),
        artifacts={
            "screening": screening.table,
            "importances": importances(model, selected),
        },
        params={
            "n_selected": str(len(selected)),
            "selected_features": ",".join(selected),
            "tree_count": str(model.tree_count_),
        },
        metrics={"probe_failures": float(screening.probe_failures)},
    )
