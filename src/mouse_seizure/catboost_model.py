"""The feature model: per-fold screening, then CatBoost on the selected features (R5).

CatBoost runs with library defaults, unweighted, with a fixed seed (``config.CATBOOST``).
"""

import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from mouse_seizure import config
from mouse_seizure.loao import FitFold, Fold, FoldFit, GroupFold, training_frame
from mouse_seizure.screening import screen_fold


def fit(X: np.ndarray, y: np.ndarray, params: dict | None = None) -> CatBoostClassifier:
    """Fit CatBoost: ``config.CATBOOST`` with ``params`` overlaid (003 research R11)."""
    model = CatBoostClassifier(**{**config.CATBOOST, **(params or {})})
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


def make_fit_fold(params: dict | None = None) -> FitFold:
    """A ``loao.run`` callable that screens each fold, then fits with these settings."""

    def fit_fold(
        fold: Fold | GroupFold, training_tables: dict[str, list[pl.DataFrame]]
    ) -> FoldFit:
        screening = screen_fold(fold, training_tables)
        selected = list(screening.selected)
        train = training_frame(training_tables)
        model = fit(
            train.select(selected).to_numpy(), train["label"].to_numpy(), params
        )
        return FoldFit(
            predict=lambda table: predict_proba(
                model, table.select(selected).to_numpy()
            ),
            artifacts={
                "screening": screening.table,
                "importances": importances(model, selected),
            },
            params={
                "n_selected": str(len(selected)),
                "selected_features": ",".join(selected),
                "tree_count": str(model.tree_count_),
                "learning_rate": str(model.get_all_params()["learning_rate"]),
            },
            metrics={"probe_failures": float(screening.probe_failures)},
            model=model,
        )

    return fit_fold


fit_fold = make_fit_fold()
"""Feature 002's model: library defaults, unweighted, fixed seed."""
