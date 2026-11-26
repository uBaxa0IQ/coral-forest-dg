import numpy as np
import pandas as pd
import pytest

from vkr_energy.baselines.features import build, target, invert
from vkr_energy.baselines.models import Bundle, candidates
from vkr_energy.baselines.data import prepare, prepared_dir
from vkr_energy.history.features import calendar_features, weather_features
from vkr_energy.study.common import write, read, digest, digest_file


def frame_fixture():
    index = pd.date_range("2016-01-01", periods=500, freq="h")
    load = pd.Series(20 + 3 * np.sin(np.arange(500) / 5), index=index)
    raw = pd.DataFrame(dict(airTemperature=10., dewTemperature=5., windSpeed=1.,
                            seaLvlPressure=1010., windDirection=90., cloudCoverage=0., precipDepth1HR=0.), index=index)
    calendar = calendar_features(index)
    context = (calendar, *weather_features(raw, index, calendar))
    frame, catalogs = build(load, dict(sqm=100., primaryspaceusage="Office"), context)
    return frame[frame.eligible].copy(), catalogs, load


def test_raw_target_round_trip_and_physical_feature_restore_do_not_mutate_cache():
    frame, catalogs, load = frame_fixture()
    before = frame.copy(deep=True)
    spec = dict(candidates("lightgbm")[6], rounds=3)
    bundle = Bundle("lightgbm", spec, catalogs["window168"], 11, 1, False, False)
    values = bundle.matrix(frame, fit=True)
    columns = [c for c in bundle.features if c != "usage"]
    for lag in (1, 24, 168):
        i = columns.index(f"scaled_load_lag_{lag}")
        expected = load.reindex(frame.index - pd.Timedelta(hours=lag)).to_numpy()
        np.testing.assert_allclose(values[:, i], expected, rtol=2e-7, atol=2e-6)
    # Ratios deliberately remain identical to isolate physical scaling.
    i = columns.index("scaled_load_ratio_scale168")
    np.testing.assert_array_equal(values[:, i], frame.scaled_load_ratio_scale168)
    for mode in ("direct", "residual"):
        expected = frame.y.to_numpy() - (frame.last1.to_numpy() if mode == "residual" else 0)
        np.testing.assert_array_equal(target(frame, mode, False), expected)
        np.testing.assert_allclose(invert(expected, frame, mode, False), frame.y)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("method", ["lightgbm", "catboost", "hist_gbdt"])
def test_unnormalized_bundle_predicts_without_test_labels_and_legacy_defaults_hold(method):
    frame, catalogs, _ = frame_fixture()
    train, validation = frame.iloc[:150], frame.iloc[170:210].copy()
    spec = dict(candidates(method)[6], rounds=3, leaves=7, minimum=5)
    raw = Bundle(method, spec, catalogs["compact"], 11, 1, False, False).fit(train, validation)
    prediction = raw.predict(validation)
    validation.y = 1e8
    np.testing.assert_array_equal(prediction, raw.predict(validation))
    normalized = Bundle(method, spec, catalogs["compact"], 11, 1).fit(train)
    first = normalized.predict(validation)
    del normalized.normalize_inputs
    del normalized.normalize_target
    np.testing.assert_array_equal(first, normalized.predict(validation))


def test_shared_cache_is_bound_read_only_and_rejects_different_sampling(tmp_path):
    workspace = tmp_path / "code"
    source = workspace / "runs/source"
    run = workspace / "runs/raw"
    report = tmp_path / "vkr/results/raw"
    run.mkdir(parents=True); report.mkdir(parents=True)
    source_report = tmp_path / "vkr/results/source"; source_report.mkdir(parents=True)
    write(source_report / "status.json", dict(state="complete"))
    pd.DataFrame(dict(building_id=["a"], site_id=["A"])).to_csv(source_report / "cohort.csv", index=False)
    config = dict(seed=11, minimum_history=126, pool_per_building=1500, paired_hours_per_building=300,
                  final_train_end="2016-12-31", test_start="2017-01-01", prepared_source_run="source",
                  normalize_inputs=False, normalize_target=False)
    fields = ["seed", "minimum_history", "pool_per_building", "paired_hours_per_building", "final_train_end", "test_start"]
    original = dict(data_config_sha256=digest({k:config[k] for k in fields}), feature_sets={"compact":["scaled_load_lag_1", "usage"]})
    manifest = source / "prepared/manifest.json"; write(manifest, original)
    source_sha = digest_file(manifest)
    write(run / "config.json", config)
    result = prepare(workspace, run, report, config)
    assert prepared_dir(run) == source / "prepared"
    assert result["shared_cache"]["source_manifest_sha256"] == source_sha
    assert digest_file(manifest) == source_sha
    assert not (run / "prepared").exists()
    with pytest.raises(ValueError, match="sampling"):
        prepare(workspace, run, report, dict(config, seed=29))
