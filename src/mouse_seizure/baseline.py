"""The untuned logistic-regression baseline (research R3).

Scaffolding for feature 001: it carries real numbers through every stage. It is not one of
the compared models.
"""

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from mouse_seizure import config
from mouse_seizure.loao import Fold, FoldFit, training_frame


def fit(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Standardise the descriptors, then fit a logistic regression with fixed settings."""
    model = make_pipeline(StandardScaler(), LogisticRegression(**config.BASELINE))
    return model.fit(X, y)


def predict_proba(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Seizure probability per window."""
    return model.predict_proba(X)[:, 1]


def fit_fold(fold: Fold, training_tables: dict[str, list[pl.DataFrame]]) -> FoldFit:
    """Fit on the training animals' window tables (the ``loao.run`` model callable)."""
    train = training_frame(training_tables)
    model = fit(train.select(config.DESCRIPTORS).to_numpy(), train["label"].to_numpy())
    return FoldFit(
        predict=lambda table: predict_proba(
            model, table.select(config.DESCRIPTORS).to_numpy()
        )
    )
