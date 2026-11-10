"""CatBoost regression with native categorical features and source-only scaling."""
import numpy as np
from catboost import CatBoostRegressor


class CatBoostModel:
    def __init__(self, seed=11, threads=2, **parameters):
        self.seed, self.threads, self.parameters = seed, threads, parameters

    def fit(self, X, y, environments):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all() or len(y) != len(X):
            raise ValueError("Invalid CatBoost training response")
        self.mean_, self.scale_ = float(y.mean()), max(float(y.std()), 1e-8)
        categorical = [c for c in X if not np.issubdtype(X[c].dtype, np.number)]
        self.backend_ = CatBoostRegressor(
            **self.parameters, loss_function="RMSE", random_seed=self.seed,
            thread_count=self.threads, verbose=False, allow_writing_files=False,
            use_best_model=False,
        ).fit(X, (y - self.mean_) / self.scale_, cat_features=categorical)
        return self

    def predict(self, X):
        result = np.asarray(self.backend_.predict(X)) * self.scale_ + self.mean_
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite CatBoost predictions")
        return result
