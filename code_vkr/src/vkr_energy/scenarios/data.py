"""Reuse causal baseline caches; derive day blocks only at fixed forecast origins."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from ..audit import read_meter
from ..data import seed_for
from ..study.common import read, write, digest, digest_file, now
from ..study.data import balanced_sample
from .features import catalog, day_blocks, one_hour


def log(message):
    print(f"[{now()}] {message}", flush=True)


def plans(cohort, config):
    result = {}
    for axis in config["axes"]:
        field = "site_id" if axis == "site" else "primaryspaceusage"
        counts = cohort.groupby(field).agg(buildings=("building_id", "size"), sites=("site_id", "nunique"))
        if axis == "usage":
            counts = counts[(counts.buildings >= config["minimum_usage_buildings"]) & (counts.sites >= config["minimum_usage_sites"])]
        domains = sorted(counts.index.astype(str))
        targets, domain_targets = [], {}
        for domain in domains:
            buildings = np.array(sorted(cohort.loc[cohort[field] == domain, "building_id"]))
            n = max(config["minimum_target_buildings"], int(np.ceil(config["target_building_fraction"] * len(buildings))))
            if n >= len(buildings):
                raise ValueError("Domain has no known-control training buildings")
            chosen = sorted(np.random.default_rng(seed_for(config["seed"], axis, domain, "target_buildings")).choice(buildings, n, replace=False))
            domain_targets[domain] = chosen
            targets.extend(chosen)
        if len(domains) < 4:
            raise ValueError("Too few domains for source-only nested selection")
        result[axis] = dict(field=field, domains=domains, target_buildings=sorted(targets), targets=domain_targets)
    return result


def choose_days(blocks, count, seed):
    if blocks.empty:
        return blocks
    blocks = blocks.copy()
    days = blocks.issue_time.drop_duplicates().sort_values()
    chosen = []
    rng = np.random.default_rng(seed)
    for month in range(1, 13):
        # Forecast target midnight follows the issue time; stratify by target month.
        available = days[(days + pd.Timedelta(hours=1)).dt.month == month].to_numpy()
        chosen.extend(rng.choice(available, min(count, len(available)), replace=False))
    return blocks[blocks.issue_time.isin(chosen)].reset_index(drop=True)


def prepare(workspace, run, report, config):
    source = workspace / "runs/baseline_source_v1"
    base = read(source / "prepared/manifest.json")
    cohort_path = workspace.parent / "vkr/results/baseline_source_v1/cohort.csv"
    cohort = pd.read_csv(cohort_path)
    plan = plans(cohort, config)
    saved = run / "prepared/manifest.json"
    if saved.exists():
        manifest = read(saved)
        if manifest["config_sha256"] != digest(config) or manifest["plan"] != plan:
            raise ValueError("Scenario preparation changed")
        for item in manifest["files"]:
            if digest_file(run / item["path"]) != item["sha256"]:
                raise ValueError("Scenario cache changed")
        return manifest
    columns = base["feature_sets"]["window168"]
    expected = {item["path"]: item["sha256"] for item in base["files"]}
    for site in base["sites"]:
        for kind in ("pool", "paired"):
            relative = f"prepared/{kind}_{site}.parquet"
            if digest_file(source / relative) != expected[relative]:
                raise ValueError("Original causal cache changed")
    root = workspace / "data/bdg2"
    for item in base["inputs"]:
        if digest_file(root / item["path"]) != item["sha256"]:
            raise ValueError("Original BDG2 input changed")
    cohort.to_csv(report / "cohort.csv", index=False)
    write(report / "domain_plan.json", plan)
    target_union = set().union(*(set(p["target_buildings"]) for p in plan.values()))
    target_rows = []
    for axis, p in plan.items():
        for domain, buildings in p["targets"].items():
            target_rows.extend(dict(axis=axis, domain=domain, building_id=b) for b in buildings)
    pd.DataFrame(target_rows).to_csv(report / "target_buildings.csv", index=False)
    manifest = dict(config_sha256=digest(config), base_manifest_sha256=digest_file(source / "prepared/manifest.json"),
                    plan=plan, sites=base["sites"], feature_columns=catalog(columns), base_columns=columns,
                    original_files=[dict(path=str(source / f"prepared/{kind}_{site}.parquet"), sha256=expected[f"prepared/{kind}_{site}.parquet"])
                                    for site in base["sites"] for kind in ("pool", "paired")],
                    files=[], coverage=[])
    readings = read_meter(root, "electricity", True)
    for site in base["sites"]:
        pools, tests = [], []
        pool = pd.read_parquet(source / f"prepared/pool_{site}.parquet")
        for building, group in pool.groupby("building_id", observed=True, sort=True):
            origins = group[group.timestamp.dt.hour == 0].sort_values("timestamp")
            blocks = day_blocks(origins, readings[str(building)], columns)
            if blocks.empty:
                raise ValueError("No training day blocks for " + str(building))
            pools.append(blocks)
            n_test = 0
            if building in target_union:
                relative = f"prepared/test/{site}/{building}.parquet"
                if digest_file(source / relative) != expected[relative]:
                    raise ValueError("Original test feature cache changed")
                full = pd.read_parquet(source / relative)
                test_blocks = day_blocks(full[full.timestamp.dt.hour == 0], readings[str(building)], columns)
                test_blocks = choose_days(test_blocks, config["test_days_per_month"], seed_for(config["seed"], str(building), "test_days"))
                if test_blocks.empty:
                    raise ValueError("No complete test days for " + str(building))
                tests.append(test_blocks)
                n_test = len(test_blocks)
            manifest["coverage"].append(dict(site_id=site, building_id=str(building), train_h24_rows=len(blocks), test_h24_rows=n_test))
        for name, parts in (("pool", pools), ("test", tests)):
            path = run / f"prepared/h24_{name}_{site}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.concat(parts, ignore_index=True)
            frame.to_parquet(path, index=False)
            manifest["files"].append(dict(path=path.relative_to(run).as_posix(), rows=len(frame), sha256=digest_file(path)))
        write(report / "status.json", dict(state="running", phase="preparation", site=site, updated_at_utc=now()))
        log(f"Prepared {site}: {len(pools)} buildings, {sum(len(p) for p in pools)} day-ahead source rows")
    pd.DataFrame(manifest.pop("coverage")).to_csv(report / "coverage.csv", index=False)
    pd.DataFrame(dict(feature=manifest["feature_columns"])).to_csv(report / "features.csv", index=False)
    write(saved, manifest)
    write(report / "data_manifest.json", manifest)
    return manifest


@lru_cache(maxsize=1)
def load_pool(run_string, horizon):
    run = Path(run_string)
    manifest = read(run / "prepared/manifest.json")
    pools = []
    for site in manifest["sites"]:
        if horizon == 1:
            source = run.parent / "baseline_source_v1/prepared"
            pools.append(one_hour(pd.read_parquet(source / f"pool_{site}.parquet")))
        else:
            pools.append(pd.read_parquet(run / f"prepared/h24_pool_{site}.parquet"))
    return pd.concat(pools, ignore_index=True)


@lru_cache(maxsize=1)
def load_test(run_string, horizon):
    run = Path(run_string)
    manifest = read(run / "prepared/manifest.json")
    if horizon == 1:
        source = run.parent / "baseline_source_v1/prepared"
        pieces = [one_hour(pd.read_parquet(source / f"paired_{site}.parquet")) for site in manifest["sites"]]
    else:
        pieces = [pd.read_parquet(run / f"prepared/h24_test_{site}.parquet") for site in manifest["sites"]]
    return pd.concat(pieces, ignore_index=True)


def domain_values(frame, axis):
    return frame.site_id if axis == "site" else frame.usage


def inner_folds(plan, outer, config):
    domains = plan["domains"]
    pos = domains.index(outer)
    return [(domains[(pos + offset) % len(domains)], config["inner_windows"][i])
            for i, offset in enumerate((1, len(domains) // 2))]


def source_split(pool, axis, plan, outer, config, inner=None, window=None):
    excluded_buildings = set(plan["target_buildings"])
    source = pool[~pool.building_id.isin(excluded_buildings)]
    domains = domain_values(source, axis)
    if inner is None:
        return source[(domains != outer) & (source.timestamp < config["train_end"])]
    train = source[(~domains.isin([outer, inner])) & (source.timestamp < window["train_end"])]
    valid = source[(domains == inner) & (source.timestamp >= window["start"]) & (source.timestamp < window["end"])]
    if train.empty or valid.empty or train.timestamp.max() >= valid.issue_time.min():
        raise ValueError("Empty or overlapping source validation")
    if set(train.building_id) & set(valid.building_id) or set(domain_values(train, axis)) & {outer, inner}:
        raise ValueError("Source domain/building leakage")
    return train, valid


def final_pair(pool, axis, plan, outer, config, seed):
    unknown = source_split(pool, axis, plan, outer, config)
    known = pool[(~pool.building_id.isin(plan["target_buildings"])) & (pool.timestamp < config["train_end"])]
    cap = min(config["final_rows"], len(unknown), len(known))
    unknown = balanced_exact(unknown, cap, seed_for(seed, axis, outer, "final"))
    known = balanced_exact(known, cap, seed_for(seed, axis, outer, "final"))
    if len(unknown) != len(known):
        raise ValueError("Known/unseen training budgets differ")
    if set(unknown.building_id) & set(plan["target_buildings"]) or set(known.building_id) & set(plan["target_buildings"]):
        raise ValueError("Target building reached training")
    if outer in set(domain_values(unknown, axis)) or outer not in set(domain_values(known, axis)):
        raise ValueError("Incorrect domain control")
    return known, unknown


def balanced_exact(frame, cap, seed):
    """Equal building quotas, redistributing unused quotas for an exact budget."""
    if len(frame) <= cap:
        return frame
    groups = list(frame.groupby("building_id", observed=True, sort=True))
    capacity = np.array([len(g) for _, g in groups])
    allocation = np.minimum(capacity, cap // len(groups))
    remaining = int(cap - allocation.sum())
    while remaining:
        active = np.flatnonzero(allocation < capacity)
        step = max(1, remaining // len(active))
        increments = np.minimum(capacity[active] - allocation[active], step)
        if increments.sum() > remaining:
            increments[:] = 0
            increments[:remaining] = 1
        allocation[active] += increments
        remaining -= int(increments.sum())
    parts = []
    for (building, group), n in zip(groups, allocation):
        if n:
            order = np.random.default_rng(seed_for(seed, str(building))).permutation(len(group))
            parts.append(group.iloc[order[:n]])
    return pd.concat(parts, ignore_index=True)
