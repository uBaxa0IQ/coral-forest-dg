"""Pinned ResCast pilot with raw-ID joins, interval-end resampling and climate blocks."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ..data import seed_for
from ..study.common import read, write, digest, digest_file, now
from ..scenarios.data import plans, log
from ..scenarios.features import day_blocks, decorate, catalog
from ..baselines.features import build
from ..history.features import calendar_features, weather_features


PREFIX = "build_existing_model."
CLIMATES = {
    "cold": {"5A", "5B", "6A", "6B", "7", "7A", "8", "8A"},
    "dry": {"2B", "3B", "4B"},
    "hot_humid": {"1A", "2A"},
    "marine": {"3C", "4C"},
    "mixed_humid": {"3A", "4A"},
}


def climate_group(code):
    found = [group for group, codes in CLIMATES.items() if str(code) in codes]
    return found[0] if found else None


def read_static_inputs(path, requested):
    header = set(pd.read_csv(path, nrows=0).columns)
    unavailable = sorted(set(requested) - header)
    if set(unavailable) - {PREFIX + "county_metro_status"}:
        raise ValueError("Unhandled static-schema mismatch: " + repr(unavailable))
    frame = pd.read_csv(path, usecols=["building_id"] + [c for c in requested if c in header])
    for column in unavailable:
        frame[column] = np.nan
    return frame, unavailable


def hourly_series(quarter):
    if quarter.Time.duplicated().any() or not quarter.Time.is_monotonic_increasing:
        raise ValueError("Unsorted/duplicate quarter-hour timestamps")
    q = quarter.set_index("Time")
    if not q.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Nonuniform source grid")
    energy = q["Fuel Use: Electricity: Total"].resample("h", closed="right", label="right").sum(min_count=4)
    # Each source value is energy per 15-minute interval, not power.
    numeric = q.select_dtypes(include=[np.number]).resample("h", closed="right", label="right").mean()
    numeric["y"] = energy
    if len(energy) != len(q) // 4 or not np.isclose(energy.sum(), q["Fuel Use: Electricity: Total"].sum()):
        raise ValueError("Energy-conserving hourly aggregation failed")
    return numeric


def midnight_blocks(base, load, columns):
    origins = base[(base.index.hour == 1) & base.eligible].copy()
    origins["timestamp"] = origins.index - pd.Timedelta(hours=1)
    shifted = load.copy()
    shifted.index = shifted.index - pd.Timedelta(hours=1)
    result = day_blocks(origins, shifted, columns)
    if result.empty:
        return result
    # Restore physical interval ends and the actual midnight issue time.
    # Target calendar from day_blocks describes the start of each interval.
    result["timestamp"] += pd.Timedelta(hours=1)
    result["issue_time"] += pd.Timedelta(hours=1)
    result = decorate(result, result.day_anchor, result.week_anchor, result.lead_hour)
    if not (result.issue_time.dt.hour == 0).all() or not (result.timestamp > result.issue_time).all():
        raise ValueError("Incorrect midnight forecast clock")
    return result


def sample_months(frame, per_month, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    issues = frame.issue_time.drop_duplicates().sort_values()
    for month in sorted(issues.dt.month.unique()):
        available = issues[issues.dt.month == month].to_numpy()
        chosen.extend(rng.choice(available, min(per_month, len(available)), replace=False))
    return frame[frame.issue_time.isin(chosen)].reset_index(drop=True)


def prepare(workspace, run, report, config):
    root = workspace / "data/rescast"
    path = run / "prepared/manifest.json"
    if path.exists():
        manifest = read(path)
        if manifest["config_sha256"] != digest(config) or manifest["feature_code_sha256"] != digest_file(__file__):
            raise ValueError("ResCast protocol changed")
        for item in manifest["files"]:
            if digest_file(run / item["path"]) != item["sha256"]:
                raise ValueError("Prepared ResCast data changed")
        return manifest
    encoded = pd.read_parquet(root / "house_features_rescast-100k.parquet")
    static_columns = [c for c in encoded if c.startswith(PREFIX)]
    raw, unavailable = read_static_inputs(root / "results-Baseline-100k.csv", static_columns)
    if raw.building_id.duplicated().any():
        raise ValueError("Duplicate authoritative raw building ID")
    # The encoded release has bldg_id=raw building_id-1. Never silently join it
    # to time-series IDs: verify the discrepancy and use the raw table directly.
    check = raw.set_index("building_id").reindex(encoded.bldg_id.to_numpy() + 1)
    mapping_checks = {}
    for suffix in ("weather_file_latitude", "weather_file_longitude"):
        column = PREFIX + suffix
        a, b = check[column].to_numpy(dtype=float), encoded[column].to_numpy(dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        np.testing.assert_allclose(a[valid], b[valid], rtol=0, atol=1e-4)
        mapping_checks[suffix] = dict(compared=int(valid.sum()), max_error=float(np.max(np.abs(a[valid] - b[valid]))))
    index = pd.read_parquet(root / "manifest.parquet")
    first = index[index.shard_id == 0].copy()
    eligible = raw[raw.building_id.isin(first.building_id)].copy()
    eligible["site_id"] = eligible[PREFIX + "ashrae_iecc_climate_zone_2004"].map(climate_group)
    chosen = []
    for group, frame in eligible.dropna(subset=["site_id"]).groupby("site_id", sort=True):
        order = np.random.default_rng(seed_for(config["seed"], group, "cohort")).permutation(len(frame))
        chosen.append(frame.iloc[order[:config["maximum_buildings_per_climate"]]])
    cohort = pd.concat(chosen, ignore_index=True)
    if set(cohort.site_id) != set(CLIMATES):
        raise ValueError("The pilot does not represent every declared climate")
    cohort["raw_building_id"] = cohort.building_id
    cohort["building_id"] = cohort.building_id.map(lambda value: f"rescast_{value}")
    cohort["primaryspaceusage"] = "Residential"
    plan = plans(cohort, config)
    targets = set(plan["site"]["target_buildings"])
    write(report / "domain_plan.json", plan)
    cohort.to_csv(report / "cohort.csv", index=False)
    write(report / "id_mapping_audit.json", dict(encoded_id_offset=-1, authoritative_join="raw.building_id == timeseries.building_id", checks=mapping_checks))
    source_files = ["revision.json", "manifest.parquet", "house_features_rescast-100k.parquet", "results-Baseline-100k.csv", "timeseries/shard-00000.parquet"]
    manifest = dict(config_sha256=digest(config), feature_code_sha256=digest_file(__file__), unavailable_static_fields=unavailable,
                    revision=read(root / "revision.json"), sites=sorted(CLIMATES), plan=plan,
                    original_files=[dict(path=str(root / name), sha256=digest_file(root / name)) for name in source_files], files=[])
    parquet = pq.ParquetFile(root / "timeseries/shard-00000.parquet")
    row_groups = first.set_index("building_id").row_group_index.to_dict()
    pools, tests = {c: [] for c in CLIMATES}, {c: [] for c in CLIMATES}
    coverage = []
    for i, meta in enumerate(cohort.to_dict("records"), 1):
        building = meta["building_id"]
        quarter = parquet.read_row_group(int(row_groups[meta["raw_building_id"]])).to_pandas()
        if set(quarter.building_id) != {meta["raw_building_id"]}:
            raise ValueError("Manifest row group points to a different building")
        hourly = hourly_series(quarter)
        load = hourly.y
        temperature = (hourly["Weather: Drybulb Temperature"] - 32) * 5 / 9
        humidity = hourly["Weather: Relative Humidity"].clip(1, 100)
        alpha = np.log(humidity / 100) + 17.625 * temperature / (243.04 + temperature)
        weather = pd.DataFrame(dict(airTemperature=temperature, dewTemperature=243.04 * alpha / (17.625 - alpha),
                                    windSpeed=hourly["Weather: Wind Speed"], seaLvlPressure=np.nan,
                                    windDirection=np.nan, cloudCoverage=np.nan, precipDepth1HR=np.nan), index=hourly.index)
        calendar = calendar_features(hourly.index)
        context = (calendar, *weather_features(weather, hourly.index, calendar))
        base, columns = build(load, dict(sqm=1., primaryspaceusage="Residential"), context)
        features = [c for c in columns["window168"] if c != "log_sqm"]
        # Optional sensors are observed only through the preceding completed hour.
        for name, source_column in (("solar_diffuse_origin", "Weather: Diffuse Solar Radiation"),
                                     ("solar_direct_origin", "Weather: Direct Solar Radiation"),
                                     ("heating_setpoint_origin", "Temperature: Heating Setpoint"),
                                     ("cooling_setpoint_origin", "Temperature: Cooling Setpoint"),
                                     ("indoor_temperature_origin", "Temperature: Conditioned Space")):
            base[name] = hourly[source_column].shift(1).astype(np.float32)
            features.append(name)
        categorical = ["usage"]
        for si, column in enumerate(static_columns):
            name = f"static_{si:02d}"
            value = meta[column]
            if column.endswith(("weather_file_latitude", "weather_file_longitude")):
                base[name] = np.float32(value)
            else:
                base[name] = None if pd.isna(value) else str(value)
                categorical.append(name)
            features.append(name)
        base["building_id"], base["site_id"] = building, meta["site_id"]
        blocks = midnight_blocks(base, load, features)
        if blocks.empty:
            raise ValueError("No complete physical forecast blocks")
        train = blocks[blocks.issue_time < config["train_end"]]
        test = blocks[blocks.issue_time >= config["test_start"]]
        train = sample_months(train, config["train_days_per_month"], seed_for(config["seed"], building, "source_days"))
        test = sample_months(test, config["test_days_per_month"], seed_for(config["seed"], building, "test_days"))
        pools[meta["site_id"]].append(train)
        if building in targets:
            tests[meta["site_id"]].append(test)
        coverage.append(dict(building_id=building, site_id=meta["site_id"], train_rows=len(train), test_rows=len(test) if building in targets else 0))
        if i % 40 == 0:
            log(f"Prepared ResCast homes {i}/{len(cohort)}")
            write(report / "status.json", dict(state="running", phase="preparation", complete=i, total=len(cohort), updated_at_utc=now()))
    manifest["feature_columns"] = catalog(features)
    manifest["categorical_features"] = categorical
    manifest["static_feature_map"] = {f"static_{i:02d}": column for i, column in enumerate(static_columns)}
    for site in manifest["sites"]:
        for kind, collection in (("pool", pools), ("test", tests)):
            destination = run / f"prepared/h24_{kind}_{site}.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.concat(collection[site], ignore_index=True)
            frame.to_parquet(destination, index=False)
            manifest["files"].append(dict(path=destination.relative_to(run).as_posix(), rows=len(frame), sha256=digest_file(destination)))
    pd.DataFrame(coverage).to_csv(report / "coverage.csv", index=False)
    pd.DataFrame(dict(feature=manifest["feature_columns"])).to_csv(report / "features.csv", index=False)
    write(path, manifest)
    write(report / "data_manifest.json", manifest)
    return manifest
