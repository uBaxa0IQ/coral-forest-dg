"""Ordinary sklearn HistGBDT reference."""
from sklearn.ensemble import HistGradientBoostingRegressor
from .base import ScaledRegressor


class HistGBDT(ScaledRegressor):
    def fit_backend(self, X, y, environments):
        return HistGradientBoostingRegressor(early_stopping=False, random_state=self.seed, **self.params).fit(X, y)
