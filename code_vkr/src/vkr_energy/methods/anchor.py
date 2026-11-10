"""Author AnchorBooster in regression/source-only mode; alpha_cvar=1.

One-hot anchors are constructed only from source environment IDs at fit.
gamma=1 is the same-package paired control. No target refit is performed.
"""
import numpy as np
from anchorboosting import AnchorBooster
from .base import ScaledRegressor


class Anchor(ScaledRegressor):
    def fit_backend(self, X, y, environments):
        _, codes = np.unique(environments, return_inverse=True)
        p = dict(self.params)
        return AnchorBooster(objective="regression", alpha_cvar=1., min_gain_to_split=1e-8,
                             verbosity=-1, num_threads=1, seed=self.seed, deterministic=True,
                             force_col_wise=True, **p).fit(X, y, Z=np.eye(codes.max() + 1)[codes])
