"""Causal features indexed by the TARGET hour; every observation is older.

HEEW's generated list of 76 column names is not in its public repository.
The 76 columns below are our documented BDG2 adaptation, not that missing list.
"""
import numpy as np
import pandas as pd


LOAD_LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
WEATHER_ROLL = ("airTemperature", "dewTemperature", "relativeHumidity",
                "windSpeed", "seaLvlPressure", "precipDepth1HR")
EPS = 1e-6


def calendar_features(index):
    period = np.where(index.is_leap_year, 366, 365)
    values = dict(hour=index.hour, dow=index.dayofweek, month=index.month,
                  doy=index.dayofyear - 1)
    out = {"target_" + k: np.asarray(v, dtype=float) for k, v in values.items()}
    out["target_is_weekend"] = (index.dayofweek >= 5).astype(float)
    for name, cycle in (("hour", 24), ("dow", 7), ("month", 12), ("doy", period)):
        value = values[name] - (1 if name == "month" else 0)
        out[name + "_sin"] = np.sin(2 * np.pi * value / cycle)
        out[name + "_cos"] = np.cos(2 * np.pi * value / cycle)
    out["target_is_month_start"] = index.is_month_start.astype(float)
    out["target_is_month_end"] = index.is_month_end.astype(float)
    return pd.DataFrame(out, index=index)


def weather_features(weather, index, calendar):
    """Current means current at ISSUE time, i.e. target hour minus one."""
    if weather.index.has_duplicates:
        raise ValueError("Duplicate weather timestamps")
    raw = weather.reindex(index).copy()
    names = ("airTemperature", "dewTemperature", "windSpeed", "seaLvlPressure",
             "windDirection", "cloudCoverage", "precipDepth1HR")
    raw = raw.reindex(columns=names).astype(float)
    for name in ("windSpeed", "seaLvlPressure", "cloudCoverage", "precipDepth1HR"):
        raw.loc[raw[name] < 0, name] = np.nan
    raw.loc[~raw.windDirection.between(0, 360), "windDirection"] = np.nan
    origin = raw.shift(1)
    temp, dew = origin.airTemperature, origin.dewTemperature
    origin["relativeHumidity"] = (100 * np.exp(
        17.625 * dew / (243.04 + dew) - 17.625 * temp / (243.04 + temp))).clip(0, 100)
    out = {name + "_origin": origin[name] for name in origin}
    out["heating_degree_hours"] = (18 - temp).clip(lower=0)
    out["cooling_degree_hours"] = (temp - 18).clip(lower=0)
    out["wind_direction_sin"] = np.sin(2 * np.pi * origin.windDirection / 360)
    out["wind_direction_cos"] = np.cos(2 * np.pi * origin.windDirection / 360)
    out["dewpoint_depression"] = temp - dew
    for name in WEATHER_ROLL:
        for window in (3, 24):
            out[f"{name}_origin_mean_{window}"] = origin[name].rolling(window, min_periods=max(1, window // 2)).mean()
        out[f"{name}_origin_lag24"] = origin[name].shift(24)
    for lag in (3, 6, 168):
        out[f"airTemperature_origin_lag{lag}"] = temp.shift(lag)
    for lag in (1, 24):
        out[f"airTemperature_origin_diff{lag}"] = temp - temp.shift(lag)
    for term in ("hour_sin", "hour_cos", "target_is_weekend"):
        out["temperature_x_" + term] = temp * calendar[term]
    assert len(out) == 39
    return pd.DataFrame(out, index=index), origin


def load_features(load):
    past = load.shift(1)
    out = {f"load_lag_{lag}": load.shift(lag) for lag in LOAD_LAGS}
    for window in (3, 24, 168):
        roll = past.rolling(window, min_periods=max(1, window * 3 // 4))
        out[f"load_mean_{window}"] = roll.mean()
        out[f"load_std_{window}"] = roll.std(ddof=0)
    for window in (3, 24):
        out[f"load_median_{window}"] = past.rolling(window, min_periods=max(1, window * 3 // 4)).median()
    out["load_min_24"] = past.rolling(24, min_periods=18).min()
    out["load_max_24"] = past.rolling(24, min_periods=18).max()
    out["load_diff_1"] = past - load.shift(2)
    out["load_diff_24"] = past - load.shift(25)
    out["load_ratio_24"] = past / load.shift(25).where(load.shift(25).abs() > EPS)
    out["load_ratio_scale168"] = past / out["load_mean_168"].where(out["load_mean_168"] > EPS)
    assert len(out) == 22
    return pd.DataFrame(out, index=load.index)


def build_features(load, weather, metadata, minimum_history=126, weather_context=None):
    """One building at a time: no shift across buildings, years, or gaps.

    Missing hours are reinserted. A year boundary does not reset history.
    Eligibility is shared by BOTH new models and all persistence references.
    """
    if load.index.has_duplicates or not load.index.is_monotonic_increasing:
        raise ValueError("Load timestamps must be unique and sorted")
    index = pd.date_range(load.index.min(), load.index.max(), freq="h")
    load = load.reindex(index).astype(float)
    load = load.where(np.isfinite(load) & (load >= 0))
    calendar = calendar_features(index) if weather_context is None else weather_context[0]
    if not calendar.index.equals(index):
        raise ValueError("Weather context time grid differs from load")
    loads = load_features(load)
    meteo, origin = weather_features(weather, index, calendar) if weather_context is None else weather_context[1:]
    heew = list(loads) + list(calendar) + list(meteo)
    lags = pd.DataFrame({f"bb_load_lag_{lag:03d}": load.shift(lag)
                         for lag in range(1, 169)}, index=index)
    extra = pd.DataFrame(index=index)
    extra["latitude"] = metadata.get("lat", np.nan)
    extra["longitude"] = metadata.get("lng", np.nan)
    extra["is_commercial"] = 1.
    bb = list(lags) + [f"{k}_{f}" for k in ("hour", "dow", "doy") for f in ("sin", "cos")] + list(extra)
    # Old model's features, for paired evaluation of its SAVED prediction rule.
    extra["log_sqm"] = np.log(float(metadata["sqm"]))
    for name in ("airTemperature", "dewTemperature", "windSpeed"):
        extra[name + "_past1h"] = origin[name]
        extra[name + "_past24h_mean"] = origin[name].rolling(24, min_periods=6).mean()
    frame = pd.concat([loads, calendar, meteo, lags, extra], axis=1).astype(np.float32)
    usage = metadata.get("primaryspaceusage", "missing")
    frame["primaryspaceusage"] = "missing" if pd.isna(usage) else str(usage)
    frame["y"] = load.to_numpy()
    frame["scale168"] = loads.load_mean_168.to_numpy()
    frame["history_observations"] = load.shift(1).rolling(168, min_periods=1).count().to_numpy()
    eligible = (load.notna() & loads[["load_lag_1", "load_lag_24", "load_lag_168"]].notna().all(axis=1)
                & (frame.history_observations >= minimum_history)
                & (frame.scale168 > EPS)
                & (index >= index[0] + pd.Timedelta(hours=168)))
    frame["eligible"] = eligible.to_numpy()
    assert len(heew) == 76 and len(bb) == 177
    assert not set(heew + bb) & {"y", "site_id", "building_id"}
    return frame, {"heew76_residual": heew, "buildingsbench168_direct": bb}


def transform_target(frame, recipe):
    if recipe == "heew76_residual":
        return (frame.y.to_numpy() - frame.load_lag_1.to_numpy()) / frame.scale168.to_numpy()
    if recipe == "buildingsbench168_direct":
        return frame.y.to_numpy()
    raise ValueError(recipe)


def inverse_target(values, frame, recipe):
    prediction = np.asarray(values, dtype=float)
    if recipe == "heew76_residual":
        prediction = frame.load_lag_1.to_numpy() + prediction * frame.scale168.to_numpy()
    elif recipe != "buildingsbench168_direct":
        raise ValueError(recipe)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite prediction")
    return np.maximum(prediction, 0.)
