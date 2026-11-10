"""Reproducible, small development panel; no permanent research split chosen."""
from __future__ import annotations
from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .audit import read_meter


def seed_for(*parts):
    return int(sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def prepare_panel(root, quality_file, config):
    quality = pd.read_csv(quality_file)
    good = quality[(quality.meter == config["meter"]) & (quality.sqm > 0) &
                   (quality.clean_negative_count == 0) &
                   (quality[f"clean_coverage_{config['year']}"] >= config["minimum_annual_coverage"])].copy()
    counts = good.groupby("site_id").size().sort_index().sort_values(ascending=False, kind="stable")
    counts = counts[counts >= config["buildings_per_site"]]
    sites = list(counts.index[:config["site_count"]])
    if len(sites) != config["site_count"]:
        raise ValueError("Insufficient eligible development sites")
    buildings = []
    for site in sites:
        choices = good.loc[good.site_id == site, "building_id"].tolist()
        choices.sort(key=lambda b: seed_for(config["selection_seed"], "building", b))
        buildings.extend(choices[:config["buildings_per_site"]])
    readings = read_meter(root, config["meter"], config["version"] == "cleaned")
    readings = readings.loc[readings.index.year == config["year"], buildings]
    parts = []
    for building in buildings:
        series = readings[building].dropna()
        series = series[series >= 0]
        n = min(config["rows_per_building"], len(series))
        rng = np.random.default_rng(seed_for(config["selection_seed"], "hours", building))
        chosen = np.sort(rng.choice(len(series), size=n, replace=False))
        parts.append(pd.DataFrame(dict(timestamp=series.index[chosen], building_id=building,
                                       y=series.iloc[chosen].to_numpy())))
    frame = pd.concat(parts, ignore_index=True)
    metadata = pd.read_csv(root / "metadata/metadata.csv")
    frame = frame.merge(metadata[["building_id", "site_id", "sqm", "primaryspaceusage"]], on="building_id", validate="many_to_one")
    weather = pd.read_csv(root / "weather/weather.csv", parse_dates=["timestamp"])
    frame = frame.merge(weather[["timestamp", "site_id", "airTemperature", "dewTemperature", "windSpeed"]],
                        on=["timestamp", "site_id"], how="left", validate="many_to_one")
    frame.loc[frame.windSpeed < 0, "windSpeed"] = np.nan
    frame["log_sqm"] = np.log(frame.sqm)
    for name, value, period in [("hour", frame.timestamp.dt.hour, 24),
                                 ("dow", frame.timestamp.dt.dayofweek, 7),
                                 ("doy", frame.timestamp.dt.dayofyear - 1, 366 if config["year"] % 4 == 0 else 365)]:
        frame[name + "_sin"] = np.sin(2 * np.pi * value / period)
        frame[name + "_cos"] = np.cos(2 * np.pi * value / period)
    frame["primaryspaceusage"] = frame.primaryspaceusage.fillna("missing").astype(str)
    frame["row_id"] = frame.building_id + ":" + frame.timestamp.astype(str)
    if frame.row_id.duplicated().any():
        raise ValueError("Duplicate pilot observations")
    return frame.sort_values(["site_id", "building_id", "timestamp"]).reset_index(drop=True), sites, buildings


def preprocessing(config):
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), config["numeric_features"]),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)), config["categorical_features"]),
    ], sparse_threshold=0)


def validate_site_split(train, validation):
    for field in ["site_id", "building_id", "row_id"]:
        if set(train[field]) & set(validation[field]):
            raise ValueError(f"Train/validation overlap: {field}")
    if train.site_id.nunique() < 2 or validation.site_id.nunique() != 1:
        raise ValueError("Expected multiple source sites and one unseen validation site")
