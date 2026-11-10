"""Hourly-grid weather lags; no consumption-derived predictor is constructed."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..audit import read_meter
from ..data import seed_for
from .common import read, write, digest, digest_file


def weather_features(weather, config):
    columns = config["weather"]["columns"]
    pieces = []
    for site, group in weather.groupby("site_id"):
        if group.timestamp.duplicated().any(): raise ValueError("Duplicate weather keys")
        hourly = group.set_index("timestamp")[columns].sort_index()
        hourly = hourly.reindex(pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h"))
        hourly.loc[hourly.windSpeed < 0, "windSpeed"] = np.nan
        # Shift on the complete time grid, never on the observed-row order.
        past = hourly.shift(config["weather"]["lag_hours"])
        rolled = past.rolling(config["weather"]["rolling_hours"],
                              min_periods=config["weather"]["minimum_rolling_observations"]).mean()
        features = past.rename(columns=lambda c: c + "_past1h")
        for c in columns: features[c + "_past24h_mean"] = rolled[c]
        features["site_id"], features["timestamp"] = site, features.index
        pieces.append(features.reset_index(drop=True))
    return pd.concat(pieces, ignore_index=True)


def feature_names(config):
    return (config["metadata_numeric"] + [f"{c}_{trig}" for c in config["calendar"] for trig in ["sin", "cos"]] +
            [f"{c}_{suffix}" for suffix in ["past1h", "past24h_mean"] for c in config["weather"]["columns"]],
            config["metadata_categorical"])


def balanced_sample(frame, cap, seed):
    if cap is None or len(frame) <= cap: return frame
    groups = list(frame.groupby("building_id", observed=True, sort=True))
    per_building, remainder = divmod(cap, len(groups))
    pieces = []
    for i, (building, g) in enumerate(groups):
        n = min(len(g), per_building + (i < remainder))
        order = np.random.default_rng(seed_for(seed, building)).permutation(len(g))
        pieces.append(g.iloc[order[:n]])
    return pd.concat(pieces, ignore_index=True)


def sample_sites(parts, total_cap, seed):
    """Bound total fit size while retaining buildings in every source site."""
    if total_cap is None: return pd.concat(parts, ignore_index=True)
    quota, remainder = divmod(total_cap, len(parts))
    return pd.concat([balanced_sample(f, quota + (i < remainder), seed_for(seed, str(f.site_id.iloc[0])))
                      for i, f in enumerate(parts)], ignore_index=True)


def prepare(workspace, run, report, config, log=print):
    workspace, run, report = Path(workspace), Path(run), Path(report)
    receipt = run / "prepared/manifest.json"
    if receipt.exists():
        info = read(receipt)
        if info["config_sha256"] != digest(config): raise ValueError("Prepared data/config mismatch")
        for item in info["files"]:
            if digest_file(run / item["path"]) != item["sha256"]: raise ValueError("Prepared file changed")
        return info
    root = workspace / "data/bdg2"
    manifest = read(root / "manifest.json")
    # Recheck the exact source files used, not just the old download receipt.
    for item in manifest["files"]:
        if item["path"] in {"metadata/metadata.csv", "weather/weather.csv", "meters/cleaned/electricity_cleaned.csv"}:
            if digest_file(root / item["path"]) != item["sha256"]: raise ValueError("BDG2 source hash mismatch")
    q = pd.read_csv(workspace.parent / "vkr/results/bdg2_survey/building_quality.csv")
    c = config["cohort"]
    cohort = q[(q.meter == c["meter"]) & (q.sqm > 0) & (q.clean_negative_count == 0) &
               (q.clean_coverage_2016 >= c["minimum_annual_coverage"]) &
               (q.clean_coverage_2017 >= c["minimum_annual_coverage"])].copy()
    sites = sorted(cohort.site_id.unique())
    if len(cohort) != c["expected_buildings"] or len(sites) != c["expected_sites"]:
        raise ValueError("Unexpected agreed cohort size")
    report.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(report / "cohort.csv", index=False)
    metadata = pd.read_csv(root / "metadata/metadata.csv").set_index("building_id")
    readings = read_meter(root, "electricity", True)
    weather = weather_features(pd.read_csv(root / "weather/weather.csv", parse_dates=["timestamp"]), config)
    files, counts = [], {}
    numeric, categorical = feature_names(config)
    def save(frame, relative):
        destination = run / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".partial")
        frame.to_parquet(temp, index=False)
        temp.replace(destination)
        files.append(dict(path=relative, sha256=digest_file(destination), rows=len(frame)))
    for site in sites:
        buildings = sorted(cohort.loc[cohort.site_id == site, "building_id"])
        for year in [2016, 2017]:
            wide = readings.loc[readings.index.year == year, buildings]
            frame = wide.rename_axis("timestamp").reset_index().melt(id_vars="timestamp", var_name="building_id", value_name="y").dropna(subset=["y"])
            if not np.isfinite(frame.y).all() or (frame.y < 0).any(): raise ValueError("Invalid target values")
            frame["site_id"] = site
            frame = frame.merge(metadata[["sqm", "primaryspaceusage"]], left_on="building_id", right_index=True, validate="many_to_one")
            frame = frame.merge(weather[weather.site_id == site], on=["site_id", "timestamp"], how="left", validate="many_to_one")
            frame["log_sqm"] = np.log(frame.sqm)
            frame["issue_time"] = frame.timestamp - pd.Timedelta(hours=config["horizon_hours"])
            for name, value, period in [("hour", frame.timestamp.dt.hour, 24), ("dow", frame.timestamp.dt.dayofweek, 7),
                                         ("doy", frame.timestamp.dt.dayofyear - 1, 366 if year == 2016 else 365)]:
                for suffix, fun in [("sin", np.sin), ("cos", np.cos)]: frame[f"{name}_{suffix}"] = fun(2 * np.pi * value / period)
            frame["primaryspaceusage"] = frame.primaryspaceusage.fillna("missing").astype(str)
            frame["building_id"] = frame.building_id.astype("category")
            frame = frame[["timestamp", "issue_time", "building_id", "site_id", "y"] + numeric + categorical].reset_index(drop=True)
            if frame.duplicated(["building_id", "timestamp"]).any(): raise ValueError("Duplicate energy rows")
            counts[f"{site}_{year}"] = len(frame)
            save(frame, f"prepared/full/{site}_{year}.parquet")
            if year == 2016:
                budget = config.get('budget', {})
                if budget.get('final_pool_rows_per_site'):
                    interval = config['outer_train']
                    subset = frame[(frame.timestamp >= interval['start']) & (frame.timestamp < interval['end_exclusive'])]
                    sample = balanced_sample(subset, budget['final_pool_rows_per_site'], seed_for(config['search']['seed'], site, 'final'))
                    save(sample, f'prepared/final_pool/{site}.parquet')
                for wi, window in enumerate(config["inner_windows"]):
                    for role in ["train", "validation"]:
                        start = window["train_start" if role == "train" else "validation_start"]
                        end = window["train_end_exclusive" if role == "train" else "validation_end_exclusive"]
                        subset = frame[(frame.timestamp >= start) & (frame.timestamp < end)]
                        for si, stage in enumerate(config["search"]["stages"]):
                            cap = stage["train_rows_per_site" if role == "train" else "validation_rows_per_site"]
                            sample = balanced_sample(subset, cap, seed_for(config["search"]["seed"], site, wi, role))
                            save(sample, f"prepared/search/s{si}_w{wi}_{role}_{site}.parquet")
                        if budget.get('calibration_pool_rows_per_site'):
                            calibration_cap = budget['calibration_pool_rows_per_site'] if role == 'train' else budget['calibration_validation_rows']
                            sample = balanced_sample(subset, calibration_cap, seed_for(config['search']['seed'], site, wi, role))
                            save(sample, f'prepared/calibration/w{wi}_{role}_{site}.parquet')
            log(f"prepared {site} {year}: {len(frame):,} rows", flush=True)
    info = dict(config_sha256=digest(config), sites=sites, buildings=len(cohort), counts=counts,
                numeric_features=numeric, categorical_features=categorical, files=files,
                bdg2_commit=manifest["commit"], cohort_sha256=digest_file(report / "cohort.csv"),
                expected_issue_rule="target timestamp - 1 hour; observations timestamped at issue time assumed available without extra reporting latency",
                quality_caveat="Official cleaned and 95% two-year cohort selected retrospectively; no population-wide or blind-test claim")
    write(receipt, info)
    write(report / "data_manifest.json", info)
    return info
