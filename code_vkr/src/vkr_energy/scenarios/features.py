"""Fixed-origin direct forecasts: never update inputs inside a forecast block."""
import numpy as np
import pandas as pd
from ..history.features import calendar_features


def catalog(base_columns):
    return list(base_columns) + ["lead_hour", "scaled_day_anchor", "scaled_week_anchor",
                                 "issue_hour_sin", "issue_hour_cos", "issue_dow_sin", "issue_dow_cos"]


def decorate(frame, day_anchor, week_anchor, lead):
    result = frame.copy()
    result["lead_hour"] = np.asarray(lead, dtype=np.float32)
    result["day_anchor"] = np.asarray(day_anchor, dtype=float)
    result["week_anchor"] = np.asarray(week_anchor, dtype=float)
    result["scaled_day_anchor"] = (result.day_anchor / result.scale).astype(np.float32)
    result["scaled_week_anchor"] = (result.week_anchor / result.scale).astype(np.float32)
    issue = pd.DatetimeIndex(result.issue_time)
    for name, value, period in (("hour", issue.hour, 24), ("dow", issue.dayofweek, 7)):
        result[f"issue_{name}_sin"] = np.sin(2 * np.pi * value / period).astype(np.float32)
        result[f"issue_{name}_cos"] = np.cos(2 * np.pi * value / period).astype(np.float32)
    return result


def one_hour(frame):
    result = frame.copy()
    result["issue_time"] = result.timestamp - pd.Timedelta(hours=1)
    return decorate(result, result.last24, result.last168, np.ones(len(result)))


def day_blocks(origins, load, base_columns):
    """origins: cached baseline rows at midnight, whose history ends at 23:00."""
    if not (origins.timestamp.dt.hour == 0).all() or origins.timestamp.duplicated().any():
        raise ValueError("Expected unique midnight forecast origins")
    if len(origins) == 0:
        return pd.DataFrame()
    target = pd.DatetimeIndex(origins.timestamp.repeat(24)) + pd.to_timedelta(np.tile(np.arange(24), len(origins)), unit="h")
    y = load.reindex(target).to_numpy(dtype=float).reshape(-1, 24)
    day = load.reindex(target - pd.Timedelta(hours=24)).to_numpy(dtype=float).reshape(-1, 24)
    week = load.reindex(target - pd.Timedelta(hours=168)).to_numpy(dtype=float).reshape(-1, 24)
    valid = (np.isfinite(y).all(axis=1) & (y >= 0).all(axis=1)
             & np.isfinite(day).all(axis=1) & (day >= 0).all(axis=1)
             & np.isfinite(week).all(axis=1) & (week >= 0).all(axis=1))
    origins = origins.iloc[np.flatnonzero(valid)]
    if origins.empty:
        return pd.DataFrame()
    keep = list(dict.fromkeys(base_columns + ["building_id", "site_id", "timestamp", "scale", "last1"]))
    expanded = origins[keep].iloc[np.repeat(np.arange(len(origins)), 24)].reset_index(drop=True)
    lead = np.tile(np.arange(1, 25), len(origins))
    expanded["issue_time"] = expanded.timestamp - pd.Timedelta(hours=1)
    expanded["timestamp"] = expanded.timestamp + pd.to_timedelta(lead - 1, unit="h")
    expanded["y"] = y[valid].reshape(-1)
    calendar = calendar_features(pd.DatetimeIndex(expanded.timestamp))
    for name in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "target_is_weekend"):
        expanded[name] = calendar[name].to_numpy(dtype=np.float32)
    result = decorate(expanded, day[valid].reshape(-1), week[valid].reshape(-1), lead)
    if not ((result.timestamp > result.issue_time) & (result.timestamp - pd.Timedelta(hours=24) <= result.issue_time)).all():
        raise ValueError("Forecast anchors reach the future")
    return result


def offset(frame, mode):
    if mode == "direct":
        return np.zeros(len(frame))
    if mode == "last":
        return frame.last1.to_numpy(dtype=float)
    if mode == "day":
        return frame.day_anchor.to_numpy(dtype=float)
    raise ValueError(mode)


def target(frame, mode):
    return (frame.y.to_numpy(dtype=float) - offset(frame, mode)) / frame.scale.to_numpy(dtype=float)


def invert(prediction, frame, mode):
    return np.maximum(0., offset(frame, mode) + np.asarray(prediction) * frame.scale.to_numpy(dtype=float))
