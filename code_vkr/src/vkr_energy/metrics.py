import numpy as np


def regression_metrics(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != prediction.shape or y.ndim != 1 or not len(y) or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require aligned finite nonempty vectors")
    if np.min(y) < 0 or np.min(prediction) < 0:
        raise ValueError("Energy/log metrics require nonnegative values")
    error = prediction - y
    rmse = float(np.sqrt(np.mean(error ** 2)))
    return dict(rmse_kwh=rmse, mae_kwh=float(np.mean(np.abs(error))),
                rmsle=float(np.sqrt(np.mean((np.log1p(prediction) - np.log1p(y)) ** 2))),
                nrmse_by_observed_mean=rmse / max(float(np.mean(y)), 1e-12))
