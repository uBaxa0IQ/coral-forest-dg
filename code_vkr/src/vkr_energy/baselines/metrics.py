"""Per-building sufficient statistics; zero means are explicit, never floored silently."""
import numpy as np
import pandas as pd


SUMS = ["n", "sum_y", "sum_abs", "sum_sq", "sum_log_sq", "sum_smape"]


def statistics(frame, prediction):
    y, prediction = frame.y.to_numpy(dtype=float), np.asarray(prediction, dtype=float)
    if not len(y) or y.shape != prediction.shape or not np.isfinite(y).all() or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("Invalid metric inputs")
    error = prediction - y
    denom = np.abs(y) + np.abs(prediction)
    smape = np.divide(2 * np.abs(error), denom, out=np.zeros_like(error), where=denom > 0)
    rows = pd.DataFrame(dict(building_id=frame.building_id.astype(str).to_numpy(), n=1,
                              sum_y=y, sum_abs=np.abs(error), sum_sq=error ** 2,
                              sum_log_sq=(np.log1p(prediction) - np.log1p(y)) ** 2, sum_smape=smape))
    return rows.groupby("building_id", observed=True, sort=True)[SUMS].sum().reset_index()


def derive(stats):
    result = stats.copy()
    result["mean_kwh"] = result.sum_y / result.n
    result["mae_kwh"] = result.sum_abs / result.n
    result["rmse_kwh"] = np.sqrt(result.sum_sq / result.n)
    result["rmsle"] = np.sqrt(result.sum_log_sq / result.n)
    result["smape_pct"] = 100 * result.sum_smape / result.n
    result["nmae_pct"] = 100 * result.sum_abs / result.sum_y.where(result.sum_y > 1e-6)
    return result


def score(frame, prediction):
    buildings = derive(statistics(frame, prediction))
    defined = buildings.nmae_pct.notna()
    if not defined.any():
        raise ValueError("No defined NMAE buildings")
    return dict(nmae_pct=float(buildings.loc[defined, "nmae_pct"].mean()),
                wape_pct=float(100 * buildings.sum_abs.sum() / buildings.sum_y.sum()),
                mae_kwh=float(buildings.sum_abs.sum() / buildings.n.sum()),
                zero_mean_buildings=int((~defined).sum()), buildings=len(buildings))
