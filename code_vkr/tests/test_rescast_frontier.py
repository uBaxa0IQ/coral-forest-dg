import numpy as np
import pandas as pd
import pytest
from vkr_energy.frontier.data import hourly_series, midnight_blocks, climate_group, read_static_inputs
from vkr_energy.frontier.models import RichTemporalModel
from vkr_energy.scenarios.engine import make_model
from vkr_energy.scenarios.models import ScenarioModel, candidates
from vkr_energy.baselines.features import build
from vkr_energy.history.features import calendar_features, weather_features


def test_quarter_hour_energy_is_summed_with_physical_interval_end_labels():
    time = pd.date_range("2007-01-01 00:15", periods=192, freq="15min")
    quarter = pd.DataFrame(dict(Time=time, **{"Fuel Use: Electricity: Total": 1., "Weather: Drybulb Temperature": 50.}))
    hourly = hourly_series(quarter)
    assert len(hourly) == 48
    assert hourly.index[0] == pd.Timestamp("2007-01-01 01:00")
    assert hourly.index[-1] == pd.Timestamp("2007-01-03")
    np.testing.assert_allclose(hourly.y, 4.)
    assert hourly.y.sum() == 192
    with pytest.raises(ValueError, match="Nonuniform"):
        hourly_series(quarter.drop(index=10))


def test_midnight_blocks_never_update_load_inputs_inside_prediction_window():
    index = pd.date_range("2006-12-15 01:00", "2007-01-04", freq="h")
    load = pd.Series(10 + np.sin(np.arange(len(index)) / 5), index=index)
    weather = pd.DataFrame(dict(airTemperature=10., dewTemperature=5., windSpeed=1., seaLvlPressure=1000.,
                                windDirection=90., cloudCoverage=0., precipDepth1HR=0.), index=index)
    calendar = calendar_features(index)
    context = (calendar, *weather_features(weather, index, calendar))
    base, columns = build(load, dict(sqm=1., primaryspaceusage="Residential"), context)
    base["building_id"], base["site_id"] = "a", "cold"
    original = midnight_blocks(base, load, columns["window168"])
    changed = load.copy()
    changed.loc["2007-01-01 01:00":] += 10000
    new_base, _ = build(changed, dict(sqm=1., primaryspaceusage="Residential"), context)
    new_base["building_id"], new_base["site_id"] = "a", "cold"
    after = midnight_blocks(new_base, changed, columns["window168"])
    a = original[original.issue_time == "2007-01-01"]
    b = after[after.issue_time == "2007-01-01"]
    assert len(a) == 24
    assert a.timestamp.min() == pd.Timestamp("2007-01-01 01:00")
    assert a.timestamp.max() == pd.Timestamp("2007-01-02")
    pd.testing.assert_frame_equal(a[columns["window168"]], b[columns["window168"]])
    assert a.day_anchor.iloc[-1] == load.loc[pd.Timestamp("2007-01-01")]
    assert a.issue_hour_cos.eq(1).all()


def test_rich_model_fits_category_vocabulary_only_on_sources_and_ignores_target_y():
    train = pd.DataFrame(dict(usage=["Residential"] * 100, static_00=["heat_pump", "furnace"] * 50,
                              numeric=np.arange(100) / 100, y=10 + np.arange(100) / 50,
                              scale=10., last1=10., day_anchor=10.))
    features = ["usage", "static_00", "numeric"]
    model = RichTemporalModel(candidates()[0], features, threads=1, categorical_features=["usage", "static_00"])
    model.fit(train, rounds=3)
    target = train.iloc[:5].copy()
    target.static_00 = "new_system"
    matrix = model.matrix(target)
    assert matrix.static_00.isna().all()
    assert "new_system" not in model.category_levels_["static_00"]
    prediction = model.predict(target)
    target.y = 1e20
    np.testing.assert_array_equal(prediction, model.predict(target))


def test_model_factory_preserves_old_default_and_enables_explicit_native_categories():
    manifest = dict(feature_columns=["usage", "x"])
    assert type(make_model(candidates()[0], manifest, 11, 1)) is ScenarioModel
    manifest["categorical_features"] = ["usage"]
    assert isinstance(make_model(candidates()[0], manifest, 11, 1), RichTemporalModel)


def test_published_schema_omission_stays_missing_and_unknown_omissions_fail(tmp_path):
    path = tmp_path / "metadata.csv"
    pd.DataFrame(dict(building_id=[1], **{"build_existing_model.weather_file_latitude": [39.72]})).to_csv(path, index=False)
    frame, unavailable = read_static_inputs(path, ["build_existing_model.weather_file_latitude", "build_existing_model.county_metro_status"])
    assert unavailable == ["build_existing_model.county_metro_status"]
    assert frame[unavailable[0]].isna().all()
    with pytest.raises(ValueError, match="Unhandled"):
        read_static_inputs(path, ["build_existing_model.unknown_physical_field"])


def test_native_model_all_missing_static_field_does_not_invent_a_category():
    train = pd.DataFrame(dict(usage=["Residential"] * 100, missing=None, x=np.arange(100),
                              y=10., scale=10., last1=10., day_anchor=10.))
    model = RichTemporalModel(candidates()[0], ["usage", "missing", "x"], threads=1, categorical_features=["usage", "missing"])
    model.fit(train, rounds=3)
    assert model.category_levels_["missing"] == []
    assert np.isfinite(model.predict(train.iloc[:3])).all()


@pytest.mark.parametrize("code,group", [("2A", "hot_humid"), ("4B", "dry"), ("4C", "marine"), ("4A", "mixed_humid"), ("7", "cold"), ("unknown", None)])
def test_climate_definitions_follow_physical_labels(code, group):
    assert climate_group(code) == group
