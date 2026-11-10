"""One regression contract; target scaling is learned on training rows only."""
from __future__ import annotations
import numpy as np


class ScaledRegressor:
    def __init__(self, seed=11, **params):
        self.seed = seed
        self.params = dict(params)

    def fit(self, X, y, environments):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        environments = np.asarray(environments).astype(str)
        if X.ndim != 2 or y.ndim != 1 or environments.ndim != 1 or not len(y) or len(X) != len(y) or len(y) != len(environments):
            raise ValueError("Expected aligned, nonempty X, y, environments")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Preprocessing must produce finite training values")
        self.mean_ = float(np.mean(y))
        self.scale_ = max(float(np.std(y)), 1e-8)
        self.backend_ = self.fit_backend(X, (y - self.mean_) / self.scale_, environments)
        return self

    def predict(self, X):
        result = np.asarray(self.backend_.predict(np.asarray(X, dtype=np.float64))).reshape(-1)
        result = result * self.scale_ + self.mean_
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite model predictions")
        return result
