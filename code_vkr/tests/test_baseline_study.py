import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from vkr_energy.baselines.features import build, target, invert
from vkr_energy.baselines.models import Bundle, candidates
from vkr_energy.baselines.metrics import score, statistics, derive
from vkr_energy.baselines.data import inner_folds, split, all_pool
from vkr_energy.baselines.engine import execute, evaluate_job
from vkr_energy.history.features import calendar_features, weather_features
from vkr_energy.study.common import write, digest


def context(index):
    weather = pd.DataFrame(dict(airTemperature=10., dewTemperature=5., windSpeed=1.,
                                seaLvlPressure=1010., windDirection=90., cloudCoverage=0., precipDepth1HR=0.), index=index)
    calendar = calendar_features(index)
    return calendar, *weather_features(weather, index, calendar)


def test_inner_domains_cover_every_site_in_each_season_and_exclude_outer():
    sites = [str(i) for i in range(12)]
    windows = [{"season": 0}, {"season": 1}]
    coverage = [[], []]
    for outer in sites:
        folds = inner_folds(sites, outer, windows)
        assert len({site for site, _ in folds}) == 2
        for i, (site, window) in enumerate(folds):
            assert site != outer and window == windows[i]
            coverage[i].append(site)
    assert sorted(coverage[0]) == sorted(sites) == sorted(coverage[1])


def test_scale_normalization_is_causal_and_covariant_across_building_sizes():
    index = pd.date_range("2016-12-15", periods=800, freq="h")
    load = pd.Series(10 + np.sin(np.arange(800) / 5), index=index)
    metadata = dict(sqm=100., primaryspaceusage="Office")
    frame, catalogs = build(load, metadata, context(index))
    larger, _ = build(100 * load, metadata, context(index))
    scaled_columns = [c for c in catalogs["window168"] if c.startswith("scaled_")]
    np.testing.assert_allclose(frame[scaled_columns], larger[scaled_columns], atol=1e-6, equal_nan=True)
    cut = index[500]
    changed = load.copy(); changed.loc[cut:] = 1e8
    other, _ = build(changed, metadata, context(index))
    pd.testing.assert_frame_equal(frame.loc[:cut, catalogs["window168"]], other.loc[:cut, catalogs["window168"]])
    assert "scaled_load_lag_168" in catalogs["window168"]
    assert len(catalogs["window168"]) > len(catalogs["compact"])
    for mode in ("direct", "residual"):
        selected = frame[frame.eligible]
        np.testing.assert_allclose(invert(target(selected, mode), selected, mode), selected.y)


@pytest.mark.parametrize("method", ["lightgbm", "catboost", "hist_gbdt"])
@pytest.mark.parametrize("loss", ["absolute", "squared"])
def test_boosters_train_and_never_read_forecast_targets(method, loss):
    index = pd.date_range("2016-01-01", periods=500, freq="h")
    series = pd.Series(20 + np.sin(np.arange(500) / 5), index=index)
    frame, catalogs = build(series, dict(sqm=100., primaryspaceusage="Office"), context(index))
    usable = frame[frame.eligible].reset_index(drop=True)
    train, valid = usable.iloc[:150].copy(), usable.iloc[170:210].copy()
    spec = dict(candidates(method)[6], rounds=3, loss=loss, leaves=7, minimum=5)
    bundle = Bundle(method, spec, catalogs["compact"], 11, 1).fit(train, valid)
    first = bundle.predict(valid)
    changed = valid.copy(); changed.y = 1e8; changed.usage = "never_seen_category"
    # New category is supported; target changes alone cannot alter predictions.
    assert np.isfinite(bundle.predict(changed)).all()
    changed.usage = valid.usage
    np.testing.assert_array_equal(first, bundle.predict(changed))


def test_metric_zero_means_are_counted_and_not_silently_divided():
    frame = pd.DataFrame(dict(building_id=["a", "a", "b", "b"], y=[0., 0., 10., 20.]))
    values = np.array([1., 1., 12., 18.])
    result = score(frame, values)
    assert result["zero_mean_buildings"] == 1
    assert result["nmae_pct"] == pytest.approx(100 * 4 / 30)
    assert result["mae_kwh"] == pytest.approx(1.5)
    derived = derive(statistics(frame, values))
    assert pd.isna(derived.loc[derived.building_id == "a", "nmae_pct"].iloc[0])


def mini_run(tmp_path):
    sites = ["A", "B", "C", "D"]
    windows = [dict(train_end="2016-06-30", start="2016-07-01", end="2016-10-01"),
               dict(train_end="2016-09-30", start="2016-10-01", end="2016-12-31")]
    config = dict(seed=11, threads_per_worker=1, tuning_rows=100, validation_rows=40,
                  final_rows=150, final_train_end="2016-12-31", methods=["lightgbm"], final_seeds=[11])
    write(tmp_path / "config.json", config)
    columns = ["x", "usage"]
    write(tmp_path / "prepared/manifest.json", dict(feature_sets={"compact": columns}, sites=sites, buildings=4,
                                                  full_test_rows=80, paired_rows=80))
    for site in sites:
        index = pd.date_range("2016-01-01", periods=80, freq="h").append(pd.date_range("2016-07-01", periods=40, freq="h")).append(pd.date_range("2016-10-01", periods=40, freq="h"))
        x = np.linspace(0, 1, len(index))
        frame = pd.DataFrame(dict(x=x, usage=site, y=10 + x, scale=10., last1=10., last24=10., last168=10.,
                                  building_id=site + "_one", site_id=site, timestamp=index, paired=True))
        frame.to_parquet(tmp_path / f"prepared/pool_{site}.parquet", index=False)
        future = frame.iloc[:20].copy(); future.timestamp = pd.date_range("2017-01-01", periods=20, freq="h")
        future.to_parquet(tmp_path / f"prepared/paired_{site}.parquet", index=False)
        folder = tmp_path / "prepared/test" / site; folder.mkdir(parents=True)
        future.to_parquet(folder / "one.parquet", index=False)
    all_pool.cache_clear()
    return config, windows


def test_registered_job_end_to_end_and_source_domain_guards(tmp_path):
    config, windows = mini_run(tmp_path)
    train, valid = split(tmp_path, "compact", "A", config, "B", windows[1])
    assert set(train.site_id) == {"C", "D"}
    assert set(valid.site_id) == {"B"}
    spec = dict(candidates("lightgbm")[6], rounds=3)
    task = dict(key="fit_A", run=str(tmp_path), phase="fit", outer="A", method="lightgbm", seed=11,
                specification=spec, rounds=3)
    denied = execute(task)
    assert denied["status"] == "failed"
    write(tmp_path / "final_protocol.json", dict(selections={}, selection_sha256=digest({}), jobs=[task]))
    fitted = execute(task)
    assert fitted["status"] == "ok", fitted
    assert fitted["training_rows"] == 150
    evaluated = evaluate_job(task)
    assert evaluated["status"] == "ok"
    output = pd.read_csv(tmp_path / "evaluations/fit_A.csv")
    assert set(output.loc[output.scope == "seen_paired", "site_id"]) == {"B", "C", "D"}
    assert set(output.loc[output.scope == "unseen_full", "site_id"]) == {"A"}
    assert (tmp_path / "predictions/fit_A/one.parquet").exists()
    all_pool.cache_clear()


def test_two_stage_selection_then_full_and_matched_report(tmp_path, monkeypatch):
    import vkr_energy.baselines.engine as engine
    from vkr_energy.baselines.report import summarize
    from vkr_energy.study.common import read
    config, windows = mini_run(tmp_path)
    config.update(candidate_count=2, retain_candidates=1, screen_rows=80, screen_rounds=3, workers=1,
                  references=["persistence_1", "persistence_24", "persistence_168"], inner_windows=windows)
    write(tmp_path / "config.json", config)
    report = tmp_path / "report"; report.mkdir()
    fixed = [dict(candidates("lightgbm")[i], rounds=3) for i in (0, 6)]
    monkeypatch.setattr(engine, "candidates", lambda method: fixed)
    def synchronous(tasks, *args):
        for task in tasks:
            result = execute(task)
            assert result["status"] == "ok", result
    monkeypatch.setattr(engine, "batch", synchronous)
    manifest = read(tmp_path / "prepared/manifest.json")
    original_read = pd.read_parquet
    def only_source(path, *args, **kwargs):
        assert "/test/" not in Path(path).as_posix() and "paired_" not in str(path)
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", only_source)
    gate = engine.search(tmp_path, report, config, manifest)
    assert len(gate["jobs"]) == 4
    plan = read(report / "search_plan.json")
    assert plan["screen_fits"] == 16 and plan["refinement_fits"] == 8
    monkeypatch.setattr(pd, "read_parquet", original_read)
    synchronous(gate["jobs"])
    for task in gate["jobs"]:
        assert evaluate_job(task)["status"] == "ok"
    summary = summarize(tmp_path, report, config, manifest, gate)
    assert len(summary[summary.scope == "unseen_full"]) == 4
    paired = pd.read_csv(report / "seen_vs_unseen.csv")
    assert len(paired) == 4 and (paired.rows == 20).all()
    assert read(report / "integrity.json")["complete"]
    reference = report.parent / "reference"; reference.mkdir()
    summary.to_csv(reference / "summary.csv", index=False)
    comparison_config = dict(config, normalized_reference_run="reference")
    summarize(tmp_path, report, comparison_config, manifest, gate)
    compared = pd.read_csv(report / "normalization_comparison.csv")
    np.testing.assert_allclose(compared.wape_difference_pp, 0., atol=1e-12)
    broken = summary.copy(); broken.loc[0, "n"] += 1
    broken.to_csv(reference / "summary.csv", index=False)
    with pytest.raises(AssertionError):
        summarize(tmp_path, report, comparison_config, manifest, gate)
    all_pool.cache_clear()
