from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from vkr_energy.diversity import data, engine, report
from vkr_energy.study.common import write, read, digest
from vkr_energy.scenarios.models import candidates


def small_plan():
    cohort = pd.DataFrame([dict(site_id=f"s{s:02d}", building_id=f"b{s:02d}_{b}") for s in range(12) for b in range(8)])
    targets = [f"b{s:02d}_0" for s in range(12)]
    plan = dict(domains=[f"s{s:02d}" for s in range(12)], target_buildings=targets,
                targets={f"s{s:02d}": [f"b{s:02d}_0"] for s in range(12)})
    config = dict(seed=11, final_seeds=[11, 29], sites_per_group=3, partitions=2, final_buildings=12,
                  final_rows=2400, screen_rows=100, screen_rounds=3, refine_rows=200, maximum_rounds=3,
                  retain_candidates=1, workers=1, threads=1, early_stopping=2, train_end="2016-12-31",
                  large_gap_pp=1., large_gap_relative_pct=10.,
                  inner_windows=[dict(train_end="2016-06-30", start="2016-07-01", end="2016-10-01"),
                                 dict(train_end="2016-09-30", start="2016-10-01", end="2016-12-31")])
    return cohort, plan, config


def test_metadata_only_portfolios_cover_each_site_once_per_partition_without_repeated_triples():
    cohort, target, config = small_plan()
    cases, partitions = data.make_cases(cohort, target, config)
    assert len(cases) == 20
    assert set(partitions[0]).isdisjoint(partitions[1])
    for partition in partitions:
        assert sorted(s for group in partition for s in group) == target["domains"]
    for case in cases:
        assert len(case["buildings"]) == 12
        assert not set(case["buildings"]) & set(target["target_buildings"])
        selected = cohort[cohort.building_id.isin(case["buildings"])]
        assert set(selected.site_id) == set(case["sources"])
        assert len(set(case["inner_sites"])) == 2
        if case["source_count"] == 11:
            assert case["excluded_site"] not in case["sources"]
    repeated, groups = data.make_cases(cohort.sample(frac=1, random_state=7), target, config)
    assert cases == repeated and partitions == groups


def test_source_validation_is_domain_and_time_disjoint():
    frame = pd.DataFrame([dict(site_id=f"s{s}", building_id=f"b{s}_{b}", timestamp=pd.Timestamp(date),
                               issue_time=pd.Timestamp(date) - pd.Timedelta(hours=24))
                          for s in range(3) for b in range(2) for date in ("2016-02-01", "2016-07-15")])
    train, valid = data.split(frame, "s1", dict(train_end="2016-06-30", start="2016-07-01", end="2016-10-01"))
    assert set(train.site_id) == {"s0", "s2"} and set(valid.site_id) == {"s1"}
    assert train.timestamp.max() < valid.issue_time.min()
    assert not set(train.building_id) & set(valid.building_id)


def test_matched_comparison_rejects_changed_target_values():
    frame = pd.DataFrame(dict(scope=["a", "b"], site_id=["s", "s"], n=[10, 10],
                              sum_y=[100., 100.], wape_pct=[12., 10.], mae_kwh=[1.2, 1.]))
    result = report.matched_comparison(frame, "a", "b", ["site_id"], dict(large_gap_pp=1., large_gap_relative_pct=10.))
    assert result.large_gap.iloc[0] and result.difference_pp.iloc[0] == 2
    frame.loc[1, "sum_y"] = 101
    with pytest.raises(AssertionError):
        report.matched_comparison(frame, "a", "b", ["site_id"], dict(large_gap_pp=1., large_gap_relative_pct=10.))


def test_source_only_search_gate_replay_and_all_portfolio_memberships(tmp_path, monkeypatch):
    cohort, target, config = small_plan()
    cases, partitions = data.make_cases(cohort, target, config)
    run, source, output = tmp_path / "run", tmp_path / "source", tmp_path / "report"
    run.mkdir()
    source.mkdir()
    output.mkdir()
    features = ["usage", "scaled_load_lag_1", "lead_hour"]
    manifest = dict(cases=cases, sites=target["domains"], target_plan=target, final_rows=2400, final_buildings=12,
                    reference_root=str(source), features=features)
    write(run / "config.json", config)
    write(run / "prepared/manifest.json", manifest)
    target_hashes = {}
    for site, group in cohort.groupby("site_id"):
        pieces = []
        for building in group.building_id:
            times = pd.DatetimeIndex([pd.Timestamp(2016, month, 15) + pd.Timedelta(hours=h) for month in range(1, 13) for h in range(24)])
            frame = pd.DataFrame(dict(building_id=building, site_id=site, usage="Office", timestamp=times,
                                      issue_time=times.normalize() - pd.Timedelta(hours=1), scale=10., last1=10.,
                                      day_anchor=11., week_anchor=12., lead_hour=np.tile(np.arange(1, 25), 12),
                                      scaled_load_lag_1=1., y=10 + np.sin(np.arange(len(times)) / 3)))
            pieces.append(frame)
        pool = pd.concat(pieces, ignore_index=True)
        folder = source / "prepared"
        folder.mkdir(exist_ok=True)
        pool.to_parquet(folder / f"h24_pool_{site}.parquet", index=False)
        test = pool[(pool.building_id.isin(target["targets"][site])) & (pool.timestamp.dt.month == 1)].copy()
        test.timestamp += pd.Timedelta(days=366)
        test.issue_time += pd.Timedelta(days=366)
        test.to_parquet(folder / f"h24_test_{site}.parquet", index=False)
        target_hashes[site] = digest(test[["building_id", "timestamp", "y"]].astype(str).values.tolist())
    manifest["target_hashes"] = target_hashes
    write(run / "prepared/manifest.json", manifest)
    def sequential(tasks, *unused):
        for task in tasks:
            engine.execute(task)
    monkeypatch.setattr(engine, "batch", sequential)
    monkeypatch.setattr(engine, "candidates", lambda: candidates()[:2])
    gate = engine.search(run, output, config, manifest)
    assert gate["final_fits"] == 40
    assert engine.search(run, output, config, manifest) == gate
    for task in gate["jobs"]:
        fitted = engine.execute(task)
        assert fitted["training_buildings"] == 12 and fitted["training_rows"] == 2400
        assert engine.execute(task) == fitted
        assert engine.evaluate_job(task) == engine.evaluate_job(task)
    def existing_reference(manifest, target_keys):
        frames = []
        for task in gate["jobs"]:
            if not task["case"].startswith("eleven_"):
                continue
            frame = pd.read_csv(run / "evaluations" / (task["key"] + ".csv"))
            frame = frame[frame.method == "lightgbm"].copy()
            frame["scope"] = "eleven_unseen_500k_reference"
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)
    monkeypatch.setattr(report, "reference_statistics", existing_reference)
    summary = report.summarize(run, output, manifest, gate)
    assert len(summary) == 16
    assert set(summary.scope) == {"three_known", "three_unseen", "eleven_unseen", "eleven_unseen_500k_reference"}
    assert (summary.n == 288).all()
    assert read(output / "integrity.json")["complete_portfolio_memberships"]
    assert len(pd.read_csv(output / "diversity_per_partition_seed.csv")) == 48
    rogue = dict(gate["jobs"][0], key="not_registered")
    with pytest.raises(ValueError, match="Unregistered"):
        engine.execute(rogue)
    data.load_pool.cache_clear()
    data.load_test.cache_clear()
