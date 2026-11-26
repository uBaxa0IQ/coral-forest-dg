"""Ordinary boosting implementations with common causal targets and inputs."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from .features import target, invert


def candidates(method):
    result = []
    for mode in ("direct", "residual"):
        for loss in ("squared", "absolute"):
            for profile in ("compact", "window168"):
                result.append(dict(target=mode, loss=loss, profile=profile,
                                   leaves=31 if profile == "compact" else 63,
                                   learning_rate=.05, minimum=40, regularization=.1))
    for leaves, rate, loss, profile in ((15, .1, "absolute", "compact"),
                                        (63, .03, "absolute", "compact"),
                                        (127, .05, "squared", "compact"),
                                        (31, .1, "absolute", "window168")):
        result.append(dict(target="residual", loss=loss, profile=profile, leaves=leaves,
                           learning_rate=rate, minimum=20 if leaves == 127 else 80, regularization=1.))
    for i, item in enumerate(result):
        item["candidate"] = i
        item["rounds"] = (600 if i >= 8 else 300) if method == "hist_gbdt" else (600 if method == "catboost" else 1200)
    return result


class Bundle:
    def __init__(self, method, specification, features, seed, threads, normalize_inputs=True, normalize_target=True):
        self.method, self.specification, self.features = method, specification, list(features)
        self.seed, self.threads = seed, threads
        self.normalize_inputs, self.normalize_target = normalize_inputs, normalize_target

    def matrix(self, frame, fit=False):
        numeric = [c for c in self.features if c != "usage"]
        values = frame[numeric].to_numpy(dtype=np.float32).copy()
        # Cache contains float32 normalized histories. Restore physical load
        # values without rebuilding or resampling data. Ratios are fixed
        # engineered inputs in both conditions, not scaled physical values.
        if not getattr(self, "normalize_inputs", True):
            scale = frame.scale.to_numpy(dtype=np.float64)
            for i, name in enumerate(numeric):
                if name.startswith("scaled_") and "ratio" not in name:
                    values[:, i] = values[:, i].astype(np.float64) * scale
        if self.method == "catboost":
            output = pd.DataFrame(values, columns=numeric, index=frame.index)
            output["usage"] = frame.usage.fillna("missing").astype(str).to_numpy()
            return output
        category = frame[["usage"]].fillna("missing").astype(str)
        if fit:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32).fit(category)
        return np.concatenate([values, self.encoder_.transform(category)], axis=1)

    def fit(self, train, validation=None, fixed_rounds=None):
        X = self.matrix(train, fit=True)
        y = target(train, self.specification["target"], getattr(self, "normalize_target", True))
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite training target")
        p = self.specification
        rounds = int(fixed_rounds or p["rounds"])
        use_validation = validation is not None and self.method != "hist_gbdt"
        valid_X = self.matrix(validation) if use_validation else None
        valid_y = target(validation, p["target"], getattr(self, "normalize_target", True)) if use_validation else None
        with threadpool_limits(limits=self.threads):
            if self.method == "lightgbm":
                self.estimator_ = LGBMRegressor(
                    n_estimators=rounds, objective="regression_l1" if p["loss"] == "absolute" else "regression",
                    learning_rate=p["learning_rate"], num_leaves=p["leaves"], min_child_samples=p["minimum"],
                    metric="l1",
                    reg_lambda=p["regularization"], max_bin=128, n_jobs=self.threads,
                    deterministic=True, force_col_wise=True, random_state=self.seed, verbosity=-1)
                kwargs = dict(eval_set=[(valid_X, valid_y)], eval_metric="l1",
                              callbacks=[early_stopping(50, first_metric_only=True, verbose=False), log_evaluation(0)]) if use_validation else {}
                self.estimator_.fit(X, y, **kwargs)
                self.rounds_ = int(self.estimator_.best_iteration_ or rounds)
            elif self.method == "catboost":
                self.estimator_ = CatBoostRegressor(
                    iterations=rounds, loss_function="MAE" if p["loss"] == "absolute" else "RMSE",
                    eval_metric="MAE", learning_rate=p["learning_rate"],
                    depth=min(7, max(4, int(np.ceil(np.log2(p["leaves"] + 1))))),
                    l2_leaf_reg=max(p["regularization"], 1.), random_seed=self.seed,
                    thread_count=self.threads, verbose=False, allow_writing_files=False)
                kwargs = dict(eval_set=(valid_X, valid_y), early_stopping_rounds=50, use_best_model=True) if use_validation else {}
                self.estimator_.fit(X, y, cat_features=["usage"], **kwargs)
                self.rounds_ = int(self.estimator_.tree_count_)
            elif self.method == "hist_gbdt":
                self.estimator_ = HistGradientBoostingRegressor(
                    loss="absolute_error" if p["loss"] == "absolute" else "squared_error",
                    learning_rate=p["learning_rate"], max_iter=rounds, max_leaf_nodes=p["leaves"],
                    min_samples_leaf=p["minimum"], l2_regularization=p["regularization"],
                    max_bins=128, early_stopping=False, random_state=self.seed)
                self.estimator_.fit(X, y)
                self.rounds_ = rounds
            else:
                raise ValueError(self.method)
        return self

    def predict(self, frame):
        with threadpool_limits(limits=self.threads):
            prediction = self.estimator_.predict(self.matrix(frame))
        return invert(prediction, frame, self.specification["target"], getattr(self, "normalize_target", True))
