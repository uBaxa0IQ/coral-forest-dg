from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from ..data import seed_for
from ..scenarios.data import balanced_exact, log
from ..study.common import read, write, digest, digest_file


def partitions_of_three(sites):
    """Enumerate unlabelled partitions, never using outcomes or model scores."""
    sites = tuple(sorted(sites))
    if not sites:
        yield ()
        return
    for pair in combinations(sites[1:], 2):
        group = (sites[0],) + pair
        remaining = tuple(s for s in sites if s not in group)
        for tail in partitions_of_three(remaining):
            yield (group,) + tail


def choose_partitions(counts, config):
    if len(counts) != 12 or config["sites_per_group"] != 3 or config["partitions"] != 2:
        raise ValueError("This protocol requires two partitions of twelve sites into triples")
    options = []
    for partition in partitions_of_three(counts):
        sizes = [sum(counts[s] for s in group) for group in partition]
        if min(sizes) < config["final_buildings"]:
            continue
        cost = sum((4 * n - sum(counts.values())) ** 2 for n in sizes)
        tie = seed_for(config["seed"], repr(partition), "metadata_partition")
        options.append((cost, tie, partition))
    options.sort(key=lambda row: row[:2])
    if not options:
        raise ValueError("Not enough buildings for matched triples")
    first = options[0][2]
    for _, _, second in options[1:]:
        if not set(first) & set(second):
            return [first, second]
    raise ValueError("No second partition without repeated triples")


def select_buildings(cohort, sources, targets, number, seed):
    allowed = cohort[cohort.site_id.isin(sources) & (~cohort.building_id.isin(targets))]
    capacities = allowed.groupby("site_id").size().reindex(sorted(sources))
    if capacities.isna().any() or int(capacities.sum()) < number:
        raise ValueError("Not enough source buildings")
    # Apply the same capped equal-site allocation to narrow and broad portfolios.
    quota = balanced_exact(pd.DataFrame(dict(building_id=allowed.site_id.to_numpy(), row=np.arange(len(allowed)))), number, seed)
    allocation = quota.groupby("building_id").size()
    chosen = []
    for site, count in allocation.items():
        ids = np.array(sorted(allowed.loc[allowed.site_id == site, "building_id"]))
        chosen.extend(np.random.default_rng(seed_for(seed, str(site), "source_buildings")).choice(ids, int(count), replace=False).tolist())
    if len(set(chosen)) != number or set(chosen) & set(targets):
        raise ValueError("Invalid source-building selection")
    return sorted(chosen)


def make_cases(cohort, target_plan, config):
    sites = sorted(target_plan["domains"])
    targets = target_plan["target_buildings"]
    counts = cohort[~cohort.building_id.isin(targets)].groupby("site_id").size().to_dict()
    partitions = choose_partitions(counts, config)
    cases = []
    for pi, groups in enumerate(partitions):
        for gi, group in enumerate(groups):
            cases.append(dict(key=f"three_p{pi}_g{gi}", source_count=3, partition=pi, sources=list(group),
                              test_sites=sites, excluded_site=None))
    for i, site in enumerate(sites):
        cases.append(dict(key=f"eleven_d{i:02d}", source_count=11, partition=-1,
                          sources=[s for s in sites if s != site], test_sites=[site], excluded_site=site))
    for index, case in enumerate(cases):
        case["buildings"] = select_buildings(cohort, case["sources"], targets, config["final_buildings"], seed_for(config["seed"], case["key"]))
        sources = case["sources"]
        offsets = (index % len(sources), (index + len(sources) // 2) % len(sources))
        case["inner_sites"] = [sources[o] for o in offsets]
    return cases, partitions


def prepare(workspace, run, report, config):
    source = workspace / "runs" / config["reference_run"]
    source_report = workspace.parent / "vkr/results" / config["reference_run"]
    if read(source_report / "status.json")["state"] != "complete":
        raise ValueError("A completed scenario survey is required")
    original = read(source / "prepared/manifest.json")
    cohort = pd.read_csv(source_report / "cohort.csv")
    plan = original["plan"]["site"]
    cases, partitions = make_cases(cohort, plan, config)
    # Verify and reference the existing immutable day-ahead data; do not copy it.
    files = [dict(path=str(source / item["path"]), sha256=item["sha256"]) for item in original["files"]]
    for item in files:
        if digest_file(item["path"]) != item["sha256"]:
            raise ValueError("Original day-ahead cache changed")
    counts = []
    for site in plan["domains"]:
        frame = pd.read_parquet(source / f"prepared/h24_pool_{site}.parquet", columns=["building_id", "timestamp"])
        counts.append(frame[frame.timestamp < config["train_end"]].groupby("building_id").size())
    counts = pd.concat(counts)
    for case in cases:
        if not set(case["buildings"]).issubset(counts.index):
            raise ValueError("A selected building has no source rows")
        case["available_rows"] = int(counts.loc[case["buildings"]].sum())
    budget = min(config["final_rows"], min(case["available_rows"] for case in cases))
    manifest = dict(config_sha256=digest(config), reference_manifest_sha256=digest_file(source / "prepared/manifest.json"),
                    reference_root=str(source), sites=plan["domains"], target_plan=plan, cases=cases,
                    partitions=[[list(g) for g in p] for p in partitions], final_rows=budget,
                    final_buildings=config["final_buildings"], features=original["feature_columns"], files=files, original_files=files,
                    reference_gate_sha256=digest_file(source / "final_protocol.json"))
    target_hashes = {}
    for site in plan["domains"]:
        frame = pd.read_parquet(source / f"prepared/h24_test_{site}.parquet", columns=["building_id", "timestamp", "y"])
        frame = frame[frame.building_id.isin(plan["targets"][site])]
        target_hashes[site] = digest(frame.astype(str).values.tolist())
    manifest["target_hashes"] = target_hashes
    # Fail before expensive training if the old strong reference is incompatible.
    from .report import reference_statistics
    reference_statistics(manifest, target_hashes)
    path = run / "prepared/manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Diversity dataset or metadata plan changed")
    write(path, manifest)
    write(report / "data_manifest.json", manifest)
    write(report / "source_plan.json", dict(partitions=manifest["partitions"], cases=cases))
    cohort.to_csv(report / "cohort.csv", index=False)
    pd.DataFrame([dict(case=c["key"], source_count=c["source_count"], partition=c["partition"], building_id=b)
                  for c in cases for b in c["buildings"]]).to_csv(report / "source_buildings.csv", index=False)
    pd.DataFrame(dict(feature=manifest["features"])).to_csv(report / "features.csv", index=False)
    log(f"Frozen {len(cases)} source portfolios; {manifest['final_buildings']} buildings and {budget} rows per final fit")
    return manifest


@lru_cache(maxsize=1)
def load_pool(run_string, case_key):
    run = Path(run_string)
    manifest = read(run / "prepared/manifest.json")
    case = next(c for c in manifest["cases"] if c["key"] == case_key)
    source = Path(manifest["reference_root"])
    parts = []
    for site in case["sources"]:
        frame = pd.read_parquet(source / f"prepared/h24_pool_{site}.parquet")
        parts.append(frame[frame.building_id.isin(case["buildings"])])
    result = pd.concat(parts, ignore_index=True)
    if set(result.building_id) != set(case["buildings"]) or set(result.site_id) != set(case["sources"]):
        raise ValueError("Portfolio does not match source-building plan")
    if set(result.building_id) & set(manifest["target_plan"]["target_buildings"]):
        raise ValueError("Target building reached source pool")
    return result


def split(pool, inner, window):
    train = pool[(pool.site_id != inner) & (pool.timestamp < window["train_end"])]
    valid = pool[(pool.site_id == inner) & (pool.timestamp >= window["start"]) & (pool.timestamp < window["end"])]
    if train.empty or valid.empty or train.timestamp.max() >= valid.issue_time.min():
        raise ValueError("Empty or temporally overlapping portfolio split")
    if set(train.site_id) & set(valid.site_id) or set(train.building_id) & set(valid.building_id):
        raise ValueError("Validation domain reached training")
    return train, valid


@lru_cache(maxsize=1)
def load_test(run_string):
    manifest = read(Path(run_string) / "prepared/manifest.json")
    source = Path(manifest["reference_root"])
    parts = []
    for site in manifest["sites"]:
        frame = pd.read_parquet(source / f"prepared/h24_test_{site}.parquet")
        parts.append(frame[frame.building_id.isin(manifest["target_plan"]["targets"][site])])
    return pd.concat(parts, ignore_index=True)
