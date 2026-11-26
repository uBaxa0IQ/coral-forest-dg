import numpy as np
import pandas as pd
from ..scenarios.models import ScenarioModel


class RichTemporalModel(ScenarioModel):
    """Ordinary LightGBM with native source-fitted static categories."""
    def __init__(self, specification, features, seed=11, threads=4, categorical_features=()):
        super().__init__(specification, features, seed, threads)
        self.categorical_features = list(categorical_features)

    def matrix(self, frame, fit=False):
        result = frame[self.features].copy()
        if fit:
            self.category_levels_ = {c: sorted(result[c].dropna().astype(str).unique()) for c in self.categorical_features}
        for column in self.features:
            if column in self.categorical_features:
                # Unknown target categories become missing; no target-fitted vocabulary.
                result[column] = result[column].astype("string").astype(pd.CategoricalDtype(self.category_levels_[column]))
            else:
                result[column] = pd.to_numeric(result[column], errors="raise").astype(np.float32)
        return result
