"""Unmodified author erasplit package; adapter follows the checked NIR v4 path.

strength=0 is the author's domain-restricted pooled-gain paired control.
It must not be described as universally identical to sklearn HistGBDT.
"""
import numpy as np
from erasplit.ensemble import EraHistGradientBoostingRegressor
from .base import ScaledRegressor


class Era(ScaledRegressor):
    directional = False

    def fit_backend(self, X, y, environments):
        p = dict(self.params)
        strength = p.pop("strength", 1.)
        if not 0 <= strength <= 1:
            raise ValueError("Era strength must be in [0, 1]")
        _, codes = np.unique(environments, return_inverse=True)
        if len(np.unique(codes)) < 2:
            raise ValueError("Era requires multiple source environments")
        return EraHistGradientBoostingRegressor(
            gamma=0. if self.directional else strength,
            blama=strength if self.directional else 0., vanna=1. - strength,
            early_stopping=False, n_jobs=1, random_state=self.seed, **p,
        ).fit(X, y, codes.astype(np.int32))
