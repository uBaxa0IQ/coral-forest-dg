"""Bounded training pools and full external evaluation, streamed by building."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from ..audit import read_meter
from ..data import seed_for
from ..history.features import calendar_features, weather_features
from ..study.common import digest, digest_file, read, write, now
from ..study.data import balanced_sample
from .features import build


def prepared_dir(run_path):
    run = Path(run_path)
    config = read(run / "config.json")
    source = config.get("prepared_source_run")
    if source is None:
        return run / "prepared"
    if not source.replace("_", "").replace("-", "").isalnum() or source == run.name:
        raise ValueError("Invalid shared prepared run")
    return run.parent / source / "prepared"


def log(message):
    print(f"[{now()}] {message}", flush=True)


def prepare(workspace, run, report, config):
    manifest_path = run / "prepared/manifest.json"
    data_config = {key: config[key] for key in ["seed", "minimum_history", "pool_per_building", "paired_hours_per_building", "final_train_end", "test_start"]}
    if config.get("prepared_source_run"):
        source_folder = prepared_dir(run)
        source_manifest = source_folder / "manifest.json"
        manifest = read(source_manifest)
        if manifest["data_config_sha256"] != digest(data_config):
            raise ValueError("Shared cache has different rows or sampling rules")
        status = read(workspace.parent / "vkr/results" / config["prepared_source_run"] / "status.json")
        if status["state"] != "complete":
            raise ValueError("Only a completed immutable run can supply the cache")
        reference = dict(source_run=config["prepared_source_run"], source_manifest_sha256=digest_file(source_manifest),
                         cache_root=str(source_folder.parent), input_normalization=config.get("normalize_inputs", True),
                         target_normalization=config.get("normalize_target", True))
        if (run / "cache_reference.json").exists() and read(run / "cache_reference.json") != reference:
            raise ValueError("Shared cache reference changed")
        manifest = dict(manifest, shared_cache=reference)
        write(run / "cache_reference.json", reference)
        write(report / "data_manifest.json", manifest)
        pd.read_csv(workspace.parent / "vkr/results" / config["prepared_source_run"] / "cohort.csv").to_csv(report / "cohort.csv", index=False)
        feature_rows = []
        for profile, columns in manifest["feature_sets"].items():
            for name in columns:
                raw_load = name.startswith("scaled_") and "ratio" not in name and not config.get("normalize_inputs", True)
                feature_rows.append(dict(profile=profile, cache_feature=name,
                                         effective_feature=name.removeprefix("scaled_") if raw_load else name,
                                         load_scaling="physical_kwh" if raw_load else "unchanged"))
        pd.DataFrame(feature_rows).to_csv(report / "features.csv", index=False)
        return manifest
    if manifest_path.exists():
        manifest = read(manifest_path)
        if "data_config_sha256" not in manifest:
            if manifest["config_sha256"] != digest(config):
                raise ValueError("Legacy dataset configuration differs")
            manifest["data_config_sha256"] = digest(data_config)
            write(manifest_path, manifest)
            write(report / "data_manifest.json", manifest)
        if manifest["data_config_sha256"] != digest(data_config) or manifest["feature_code_sha256"] != digest_file(Path(__file__).with_name("features.py")):
            raise ValueError("Prepared configuration/features changed")
        for item in manifest["files"]:
            if not (run / item["path"]).exists():
                raise ValueError("Missing prepared file")
        return manifest
    root = workspace / "data/bdg2"
    source = workspace.parent / "vkr/results/forecast_1h_budget_v2/cohort.csv"
    cohort = pd.read_csv(source)
    if len(cohort) != 983 or cohort.building_id.nunique() != 983 or cohort.site_id.nunique() != 12:
        raise ValueError("Cohort differs from agreement")
    metadata = pd.read_csv(root / "metadata/metadata.csv").set_index("building_id")
    download = read(root / "manifest.json")
    inputs = []
    for item in download["files"]:
        if item["path"] in {"metadata/metadata.csv", "weather/weather.csv", "meters/cleaned/electricity_cleaned.csv"}:
            if digest_file(root / item["path"]) != item["sha256"]:
                raise ValueError("BDG2 input changed")
            inputs.append(item)
    readings = read_meter(root, "electricity", True)
    weather = pd.read_csv(root / "weather/weather.csv", parse_dates=["timestamp"])
    calendar = calendar_features(readings.index)
    contexts = {site: (calendar, *weather_features(group.set_index("timestamp").drop(columns="site_id"), readings.index, calendar))
                for site, group in weather.groupby("site_id")}
    cohort.to_csv(report / "cohort.csv", index=False)
    files, coverage, catalogs = [], [], None
    for site, group in cohort.groupby("site_id", sort=True):
        pools, pairs = [], []
        folder = run / "prepared/test" / site
        folder.mkdir(parents=True, exist_ok=True)
        for building in sorted(group.building_id):
            frame, catalogs = build(readings[building], metadata.loc[building], contexts[site], config["minimum_history"])
            frame = frame.loc[frame.eligible].drop(columns="eligible")
            frame["building_id"], frame["site_id"], frame["timestamp"] = building, site, frame.index
            past = frame[frame.timestamp < config["final_train_end"]]
            test = frame[frame.timestamp >= config["test_start"]].copy()
            rng = np.random.default_rng(seed_for(config["seed"], building, "source_pool"))
            sample = np.sort(rng.choice(len(past), min(config["pool_per_building"], len(past)), replace=False))
            pools.append(past.iloc[sample].reset_index(drop=True))
            rng = np.random.default_rng(seed_for(config["seed"], building, "paired_test"))
            sample = np.sort(rng.choice(len(test), min(config["paired_hours_per_building"], len(test)), replace=False))
            test["paired"] = False
            test.iloc[sample, test.columns.get_loc("paired")] = True
            pairs.append(test.iloc[sample].reset_index(drop=True))
            test = test.reset_index(drop=True)
            path = folder / f"{building}.parquet"
            test.to_parquet(path, index=False)
            files.append(dict(path=path.relative_to(run).as_posix(), rows=len(test), sha256=digest_file(path)))
            coverage.append(dict(site_id=site, building_id=building, available_train=len(past), train_pool=len(pools[-1]),
                                 test_rows=len(test), paired_rows=len(sample)))
        for name, pieces in (("pool", pools), ("paired", pairs)):
            path = run / f"prepared/{name}_{site}.parquet"
            frame = pd.concat(pieces, ignore_index=True)
            frame.to_parquet(path, index=False)
            files.append(dict(path=path.relative_to(run).as_posix(), rows=len(frame), sha256=digest_file(path)))
        log(f"prepared full 2017 {site}: {len(group)} buildings")
        write(report / "status.json", dict(state="preparing", site=site, updated_at_utc=now()))
    pd.DataFrame(coverage).to_csv(report / "coverage.csv", index=False)
    pd.DataFrame([dict(profile=profile, feature=column) for profile, columns in catalogs.items() for column in columns]).to_csv(report / "features.csv", index=False)
    manifest = dict(config_sha256=digest(config), feature_code_sha256=digest_file(Path(__file__).with_name("features.py")),
                    data_config_sha256=digest(data_config),
                    cohort_sha256=digest_file(source), inputs=inputs, files=files, feature_sets=catalogs,
                    sites=sorted(cohort.site_id.unique()), buildings=983,
                    full_test_rows=int(sum(item["test_rows"] for item in coverage)), paired_rows=int(sum(item["paired_rows"] for item in coverage)))
    write(manifest_path, manifest)
    write(report / "data_manifest.json", manifest)
    return manifest


@lru_cache(maxsize=2)
def all_pool(run_path, profile):
    run = Path(run_path)
    folder = prepared_dir(run)
    manifest = read(folder / "manifest.json")
    columns = list(dict.fromkeys(manifest["feature_sets"][profile] + ["y", "scale", "last1", "last24", "last168", "building_id", "site_id", "timestamp"]))
    return pd.concat([pd.read_parquet(folder / f"pool_{s}.parquet", columns=columns) for s in manifest["sites"]], ignore_index=True)


def inner_folds(sites, outer, windows):
    if len(sites) < 4:
        raise ValueError("At least four sites required")
    # Every site participates once in each validation season across outer folds.
    position = sites.index(outer)
    offsets = (1, len(sites) // 2)
    return [(sites[(position + offset) % len(sites)], windows[i]) for i, offset in enumerate(offsets)]


def split(run_path, profile, outer, config, inner=None, window=None, final=False):
    pool = all_pool(str(run_path), profile)
    if final:
        train = pool[(pool.site_id != outer) & (pool.timestamp < config["final_train_end"])]
        train = balanced_sample(train, config["final_rows"], seed_for(config["seed"], outer, "final"))
        return train, None
    train = pool[(~pool.site_id.isin([outer, inner])) & (pool.timestamp < window["train_end"])]
    validation = pool[(pool.site_id == inner) & (pool.timestamp >= window["start"]) & (pool.timestamp < window["end"])]
    train = balanced_sample(train, config["tuning_rows"], seed_for(config["seed"], outer, inner, "train"))
    validation = balanced_sample(validation, config["validation_rows"], seed_for(config["seed"], outer, inner, "validation"))
    if set(train.site_id) & {outer, inner} or outer in set(validation.site_id):
        raise ValueError("Domain overlap")
    if train.timestamp.max() >= validation.timestamp.min() - pd.Timedelta(hours=1):
        raise ValueError("Training reaches validation forecast issue time")
    return train, validation
