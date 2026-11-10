"""Ordinary LightGBM reference, with explicit deterministic execution."""
from lightgbm import LGBMRegressor
from .base import ScaledRegressor


class LightGBM(ScaledRegressor):
    def fit_backend(self, X, y, environments):
        return LGBMRegressor(objective="regression", verbosity=-1, n_jobs=1,
                             random_state=self.seed, deterministic=True, force_col_wise=True,
                             **self.params).fit(X, y)
