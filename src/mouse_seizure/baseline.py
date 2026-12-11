"""The untuned logistic-regression baseline (research R3).

Scaffolding for feature 001: it carries real numbers through every stage. It is not one of
the compared models.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from mouse_seizure import config


def fit(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """Standardise the descriptors, then fit a logistic regression with fixed settings."""
    model = make_pipeline(StandardScaler(), LogisticRegression(**config.BASELINE))
    return model.fit(X, y)


def predict_proba(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Seizure probability per window."""
    return model.predict_proba(X)[:, 1]
