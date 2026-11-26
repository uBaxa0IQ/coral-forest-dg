"""Scale-normalized history and a compact, explicitly enumerated feature set."""
import numpy as np
import pandas as pd
from ..history.features import load_features, EPS


def build(load, metadata, context, minimum_history=126):
    index = pd.date_range(load.index.min(), load.index.max(), freq="h")
    if load.index.has_duplicates or not load.index.is_monotonic_increasing:
        raise ValueError("Nonunique/unsorted load time grid")
    load = load.reindex(index).astype(float)
    load = load.where(np.isfinite(load) & (load >= 0))
    calendar, meteo, origin = context
    if not calendar.index.equals(index):
        raise ValueError("Weather/load grid mismatch")
    history = load_features(load)
    scale = history.load_mean_168
    valid_scale = scale.where(scale > EPS)
    features = {}
    for column in history:
        if column == "load_mean_168":
            continue
        features["scaled_" + column] = history[column] if "ratio" in column else history[column] / valid_scale
    features["log_scale168"] = np.log1p(scale)
    for name in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "target_is_weekend"):
        features[name] = calendar[name]
    for name in ("airTemperature", "dewTemperature", "windSpeed", "seaLvlPressure", "relativeHumidity"):
        features[name + "_origin"] = origin[name]
    for name in ("airTemperature", "dewTemperature", "windSpeed"):
        features[name + "_mean24"] = origin[name].rolling(24, min_periods=6).mean()
    for name in ("heating_degree_hours", "cooling_degree_hours"):
        features[name] = meteo[name]
    features["log_sqm"] = np.log(float(metadata["sqm"]))
    compact = list(features)
    for lag in range(1, 169):
        name = f"scaled_load_lag_{lag}"
        if name not in features:
            features[name] = load.shift(lag) / valid_scale
    frame = pd.DataFrame(features, index=index).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    usage = metadata.get("primaryspaceusage", "missing")
    frame["usage"] = "missing" if pd.isna(usage) else str(usage)
    columns = {"compact": compact + ["usage"], "window168": list(features) + ["usage"]}
    frame["y"] = load.to_numpy()
    frame["scale"] = scale.to_numpy()
    for lag in (1, 24, 168):
        frame[f"last{lag}"] = history[f"load_lag_{lag}"].to_numpy()
    count = load.shift(1).rolling(168, min_periods=1).count()
    frame["eligible"] = (load.notna() & (scale > EPS) & (count >= minimum_history)
                         & history[["load_lag_1", "load_lag_24", "load_lag_168"]].notna().all(axis=1)
                         & (index >= index[0] + pd.Timedelta(hours=168))).to_numpy()
    return frame, columns


def target(frame, mode, normalize=True):
    offset = frame.last1.to_numpy() if mode == "residual" else 0.
    if mode not in {"residual", "direct"}:
        raise ValueError(mode)
    scale = frame.scale.to_numpy() if normalize else 1.
    return (frame.y.to_numpy() - offset) / scale


def invert(prediction, frame, mode, normalize=True):
    offset = frame.last1.to_numpy() if mode == "residual" else 0.
    if mode not in {"residual", "direct"}:
        raise ValueError(mode)
    scale = frame.scale.to_numpy() if normalize else 1.
    values = offset + np.asarray(prediction) * scale
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite forecast")
    return np.maximum(values, 0.)
