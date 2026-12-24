"""xG model: a thin, serialisable wrapper around scikit-learn classifiers."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .features import FEATURE_COLUMNS, build_feature_frame

ALGORITHMS = ("logistic", "gbm")


def _make_estimator(algorithm: str, seed: int):
    if algorithm == "logistic":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ])
    if algorithm == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")


class XGModel:
    """Expected goals model. ``fit`` takes raw shots with an ``is_goal`` column."""

    def __init__(self, algorithm: str = "logistic", seed: int = 0):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")
        self.algorithm = algorithm
        self.seed = seed
        self.estimator = None
        self.n_train_ = 0
        self.train_goal_rate_ = None

    @property
    def is_fitted(self) -> bool:
        return self.estimator is not None

    def fit(self, shots: pd.DataFrame) -> "XGModel":
        if "is_goal" not in shots.columns:
            raise ValueError("training data needs an 'is_goal' column")
        y = shots["is_goal"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            raise ValueError("training data must contain both goals and non-goals")
        X = build_feature_frame(shots)
        est = _make_estimator(self.algorithm, self.seed)
        est.fit(X.to_numpy(), y)
        self.estimator = est
        self.n_train_ = len(y)
        self.train_goal_rate_ = float(y.mean())
        return self

    def predict_xg(self, shots: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("model is not fitted")
        X = build_feature_frame(shots)
        return self.estimator.predict_proba(X.to_numpy())[:, 1]

    def coefficients(self) -> pd.Series:
        """Standardised logistic coefficients (logistic only)."""
        if self.algorithm != "logistic" or not self.is_fitted:
            raise RuntimeError("coefficients are only available for a fitted logistic model")
        coefs = self.estimator.named_steps["clf"].coef_[0]
        return pd.Series(coefs, index=FEATURE_COLUMNS).sort_values()

    def save(self, path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("cannot save an unfitted model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"version": __version__, "model": self}, fh)
        return path

    @staticmethod
    def load(path) -> "XGModel":
        with Path(path).open("rb") as fh:
            blob = pickle.load(fh)
        if not isinstance(blob, dict) or "model" not in blob:
            raise ValueError("file is not an xgmodel artefact")
        return blob["model"]
