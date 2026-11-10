import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from ..methods import make_method
from ..methods.catboost import CatBoostModel


class ForecastModel:
    def __init__(self, method, parameters, seed, numeric, categorical, threads=2):
        self.method, self.parameters, self.seed = method, parameters, seed
        self.numeric, self.categorical, self.threads = numeric, categorical, threads

    def _cat_frame(self, frame, fit=False):
        if fit:
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(frame[self.numeric])
        result = pd.DataFrame(self.imputer_.transform(frame[self.numeric]), columns=self.numeric)
        for c in self.categorical: result[c] = frame[c].fillna("missing").astype(str).to_numpy()
        return result

    def fit(self, frame):
        if self.method == "catboost":
            X = self._cat_frame(frame, True)
            self.model_ = CatBoostModel(self.seed, self.threads, **self.parameters)
        else:
            self.preprocessor_ = ColumnTransformer([
                ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), self.numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical),
            ], sparse_threshold=0)
            X = self.preprocessor_.fit_transform(frame[self.numeric + self.categorical])
            self.model_ = make_method(self.method, self.seed, self.parameters)
        self.model_.fit(X, np.log1p(frame.y.to_numpy()), frame.site_id.to_numpy())
        return self

    def predict(self, frame):
        X = self._cat_frame(frame) if self.method == "catboost" else self.preprocessor_.transform(frame[self.numeric + self.categorical])
        log_prediction = self.model_.predict(X)
        prediction = np.expm1(np.maximum(log_prediction, 0.))
        if not np.isfinite(prediction).all(): raise FloatingPointError("Nonfinite energy prediction")
        return prediction, int(np.sum(log_prediction < 0))
