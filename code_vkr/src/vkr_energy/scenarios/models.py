"""A conventional pooled direct LightGBM with source-selected residual target."""
import numpy as np
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from threadpoolctl import threadpool_limits
from ..baselines.models import Bundle
from .features import target, invert


def candidates():
    return [dict(candidate=i, target=target_mode, loss=loss, leaves=leaves, rate=rate, minimum=minimum)
            for i, (target_mode, loss, leaves, rate, minimum) in enumerate([
                ("last", "absolute", 63, .05, 40),
                ("day", "absolute", 63, .05, 40),
                ("direct", "absolute", 63, .05, 40),
                ("day", "squared", 63, .05, 40),
                ("last", "squared", 63, .05, 40),
                ("day", "absolute", 31, .1, 80),
            ])]


class ScenarioModel(Bundle):
    def __init__(self, specification, features, seed=11, threads=4):
        super().__init__("lightgbm", specification, features, seed, threads)

    def fit(self, train, validation=None, rounds=1000, stopping=50):
        p = self.specification
        X = self.matrix(train, fit=True)
        y = target(train, p["target"])
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite model target")
        kwargs = {}
        if validation is not None:
            kwargs = dict(eval_set=[(self.matrix(validation), target(validation, p["target"]))],
                          callbacks=[early_stopping(stopping, first_metric_only=True, verbose=False), log_evaluation(0)])
        self.estimator_ = LGBMRegressor(n_estimators=int(rounds), objective="regression_l1" if p["loss"] == "absolute" else "regression",
                                      metric="l1", learning_rate=p["rate"], num_leaves=p["leaves"],
                                      min_child_samples=p["minimum"], reg_lambda=1., max_bin=128,
                                      deterministic=True, force_col_wise=True, n_jobs=self.threads,
                                      random_state=self.seed, verbosity=-1)
        with threadpool_limits(limits=self.threads):
            self.estimator_.fit(X, y, **kwargs)
        self.rounds_ = int(self.estimator_.best_iteration_ or rounds)
        return self

    def predict(self, frame):
        with threadpool_limits(limits=self.threads):
            values = self.estimator_.predict(self.matrix(frame))
        result = invert(values, frame, self.specification["target"])
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite model forecast")
        return result
