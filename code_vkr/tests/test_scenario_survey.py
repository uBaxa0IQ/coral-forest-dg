import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from vkr_energy.scenarios import data, engine
from vkr_energy.scenarios.features import day_blocks, catalog, one_hour, target, invert
from vkr_energy.scenarios.models import ScenarioModel, candidates
from vkr_energy.scenarios.report import summarize
from vkr_energy.study.common import write


def test_day_forecasts_freeze_history_and_do_not_read_future_weather_or_load():
    index = pd.date_range("2016-12-01", "2017-01-04 23:00", freq="h")
    load = pd.Series(20 + np.sin(np.arange(len(index)) / 5), index=index)
    midnight = pd.Timestamp("2017-01-01")
    columns = ["scaled_load_lag_1", "usage", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "target_is_weekend", "airTemperature_origin"]
    row = dict(timestamp=midnight, building_id="a", site_id="s", scale=20., last1=load.loc[midnight - pd.Timedelta(hours=1)],
               scaled_load_lag_1=1., usage="Office", airTemperature_origin=5.)
    row.update({name: 0. for name in columns if name not in row})
    origins = pd.DataFrame([row])
    first = day_blocks(origins, load, columns)
    changed = load.copy()
    changed.loc[midnight:] += 10000
    other = day_blocks(origins, changed, columns)
    assert len(first) == 24 and first.issue_time.nunique() == 1
    assert first.issue_time.iloc[0] == midnight - pd.Timedelta(hours=1)
    np.testing.assert_allclose(first.lead_hour, np.arange(1, 25))
    pd.testing.assert_frame_equal(first[catalog(columns)], other[catalog(columns)])
    np.testing.assert_allclose(first.last1, first.last1.iloc[0])
    assert first.airTemperature_origin.nunique() == 1
    assert first.hour_sin.nunique() > 10
    for mode in ("direct", "last", "day"):
        np.testing.assert_allclose(invert(target(first, mode), first, mode), first.y)
    load.loc[midnight + pd.Timedelta(hours=3)] = np.nan
    assert day_blocks(origins, load, columns).empty


def test_domain_plans_use_metadata_only_and_hold_target_buildings_out_of_both_controls():
    cohort = pd.DataFrame([dict(site_id=f"s{s}", building_id=f"b{s}_{b}", primaryspaceusage=f"u{b % 4}") for s in range(4) for b in range(16)])
    config = dict(axes=["site", "usage"], seed=11, target_building_fraction=.25, minimum_target_buildings=1,
                  minimum_usage_buildings=4, minimum_usage_sites=4, final_rows=100, train_end="2016-12-31")
    plan = data.plans(cohort, config)
    repeated = data.plans(cohort.sample(frac=1, random_state=9), config)
    assert plan == repeated
    pool = pd.concat([cohort.assign(timestamp=pd.Timestamp("2016-01-01") + pd.Timedelta(hours=i)) for i in range(5)], ignore_index=True)
    pool["usage"] = pool.primaryspaceusage
    for axis in ("site", "usage"):
        for outer in plan[axis]["domains"]:
            known, unseen = data.final_pair(pool, axis, plan[axis], outer, config, 11)
            assert len(known) == len(unseen) == 100
            assert not set(known.building_id) & set(plan[axis]["target_buildings"])
            assert not set(unseen.building_id) & set(plan[axis]["target_buildings"])
            assert outer in set(data.domain_values(known, axis))
            assert outer not in set(data.domain_values(unseen, axis))


def test_exact_balancing_redistributes_short_building_quotas():
    frame = pd.DataFrame(dict(building_id=["short"] + ["long"] * 100, value=np.arange(101)))
    chosen = data.balanced_exact(frame, 60, 11)
    assert len(chosen) == 60 and chosen.building_id.nunique() == 2
    assert len(chosen.drop_duplicates()) == 60
    pd.testing.assert_frame_equal(chosen, data.balanced_exact(frame, 60, 11))


def test_inner_source_validation_excludes_both_domains_and_target_buildings():
    frame = pd.DataFrame([dict(building_id=f"b{s}_{b}", site_id=f"s{s}", usage="Office", timestamp=pd.Timestamp(date),
                               issue_time=pd.Timestamp(date) - pd.Timedelta(hours=24))
                          for s in range(4) for b in range(3) for date in ("2016-01-01", "2016-07-10")])
    plan = dict(target_buildings=[f"b{s}_0" for s in range(4)])
    train, valid = data.source_split(frame, "site", plan, "s0", {}, "s1", dict(train_end="2016-06-30", start="2016-07-01", end="2016-10-01"))
    assert set(train.site_id) == {"s2", "s3"} and set(valid.site_id) == {"s1"}
    assert not set(train.building_id) & set(valid.building_id)
    assert train.timestamp.max() < valid.issue_time.min()


@pytest.mark.parametrize("mode", ["direct", "last", "day"])
def test_model_prediction_does_not_read_targets(mode):
    frame = pd.DataFrame(dict(usage=["Office"] * 120, scaled_load_lag_1=np.linspace(0, 2, 120),
                              scale=10., last1=10., day_anchor=11., y=np.linspace(8, 18, 120)))
    model = ScenarioModel(dict(candidates()[0], target=mode), ["usage", "scaled_load_lag_1"], threads=1)
    model.fit(frame.iloc[:100], rounds=3)
    valid = frame.iloc[100:].copy()
    before = model.predict(valid)
    valid.y = 1e9
    np.testing.assert_array_equal(before, model.predict(valid))


def test_resumable_source_selection_final_gate_and_paired_reporting(tmp_path, monkeypatch):
    run, report = tmp_path / "runs/scenario", tmp_path / "report"
    run.mkdir(parents=True)
    report.mkdir()
    source = tmp_path / "runs/baseline_source_v1/prepared"
    source.mkdir(parents=True)
    config = dict(seed=11, axes=["site"], horizons=[1], final_seeds=[11, 29], workers=1, threads=1,
                  target_building_fraction=.25, minimum_target_buildings=1, screen_rows=100, screen_rounds=3,
                  refine_rows=100, retain_candidates=1, maximum_rounds=3, final_rows=200, early_stopping=2,
                  train_end="2016-12-31", inner_windows=[dict(train_end="2016-06-30", start="2016-07-01", end="2016-10-01"),
                                                       dict(train_end="2016-09-30", start="2016-10-01", end="2016-12-31")])
    cohort = pd.DataFrame([dict(building_id=f"b{s}_{b}", site_id=f"s{s}", primaryspaceusage="Office") for s in range(4) for b in range(4)])
    plan = data.plans(cohort, config)
    base_columns = ["scaled_load_lag_1", "usage"]
    manifest = dict(plan=plan, sites=[f"s{s}" for s in range(4)], feature_columns=catalog(base_columns))
    write(run / "config.json", config)
    write(run / "prepared/manifest.json", manifest)
    for site, group in cohort.groupby("site_id"):
        pieces = []
        for building in group.building_id:
            timestamps = pd.date_range("2016-01-01", "2016-12-01", freq="7D")
            frame = pd.DataFrame(dict(timestamp=timestamps, building_id=building, site_id=site, usage="Office", scale=10.,
                                      y=10 + np.sin(np.arange(len(timestamps))), last1=10., last24=10., last168=10., scaled_load_lag_1=1.))
            pieces.append(frame)
        pool = pd.concat(pieces, ignore_index=True)
        pool.to_parquet(source / f"pool_{site}.parquet", index=False)
        test = pool.iloc[:8].copy()
        # Keep the same targets at new timestamps, covering every held-out building.
        test = pool.groupby("building_id").head(4).copy()
        test.timestamp = test.timestamp + pd.Timedelta(days=366)
        test.to_parquet(source / f"paired_{site}.parquet", index=False)
    def sequential(tasks, *unused):
        for task in tasks:
            engine.execute(task)
    monkeypatch.setattr(engine, "batch", sequential)
    gate = engine.search(run, report, config, manifest)
    assert gate["final_fits"] == 16
    assert engine.search(run, report, config, manifest) == gate
    for task in gate["jobs"]:
        receipt = engine.execute(task)
        assert engine.execute(task) == receipt
        engine.evaluate_job(task)
        engine.evaluate_job(task)
    summary = summarize(run, report, manifest, gate)
    assert len(summary) == 10
    assert set(summary.condition) == {"known", "unseen"}
    assert (report / "results_brief.md").exists()
    assert json.loads((report / "integrity.json").read_text())["equal_known_unseen_training_budgets"]
    rogue = dict(gate["jobs"][0], key="not_registered")
    with pytest.raises(ValueError, match="Unregistered"):
        engine.execute(rogue)
    data.load_pool.cache_clear()
    data.load_test.cache_clear()


def test_day_ahead_evaluation_reports_all_leads_and_same_reference_targets(tmp_path):
    run, report = tmp_path / "run", tmp_path / "report"
    run.mkdir()
    report.mkdir()
    source = pd.DataFrame(dict(building_id=["b"] * 48, site_id=["s"] * 48, usage=["Office"] * 48,
                               scaled_load_lag_1=np.linspace(.5, 1.5, 48), scale=10., last1=10.,
                               day_anchor=11., week_anchor=12., y=np.linspace(8, 15, 48),
                               timestamp=pd.date_range("2017-01-01", periods=48, freq="h"),
                               issue_time=pd.Timestamp("2016-12-31 23:00"), lead_hour=np.tile(np.arange(1, 25), 2)))
    columns = ["usage", "scaled_load_lag_1"]
    model = ScenarioModel(candidates()[0], columns, threads=1).fit(source, rounds=3)
    from vkr_energy.study.common import digest_file, digest
    tasks = []
    for seed in (11, 29):
        for condition in ("known", "unseen"):
            key = f"fit_{seed}_{condition}"
            task = dict(key=key, run=str(run), phase="fit", horizon=24, axis="site", outer="s",
                        condition=condition, seed=seed, specification=candidates()[0], rounds=3)
            tasks.append(task)
            path = run / "models" / (key + ".joblib")
            path.parent.mkdir(exist_ok=True)
            import joblib
            joblib.dump(model, path)
            write(run / "jobs" / (key + ".json"), dict(task=task, status="ok", training_rows=48, rounds=3, seconds=.1, model_sha256=digest_file(path)))
    gate = dict(jobs=tasks, selections={}, selection_sha256=digest({}))
    manifest = dict(plan=dict(site=dict(targets=dict(s=["b"]))), feature_columns=columns)
    write(run / "prepared/manifest.json", manifest)
    write(run / "final_protocol.json", gate)
    # Exercise the actual lead-wise aggregation without constructing a second raw cache.
    original = engine.load_test
    try:
        engine.load_test = lambda *unused: source
        for task in tasks:
            engine.evaluate_job(task)
    finally:
        engine.load_test = original
    summary = summarize(run, report, manifest, gate)
    by_lead = pd.read_csv(report / "by_domain_and_lead.csv")
    assert set(by_lead.lead_hour) == set(range(25))
    assert len(summary) == 10
    np.testing.assert_allclose(summary[summary.condition == "known"].wape_pct,
                               summary[summary.condition == "unseen"].wape_pct)
