import numpy as np
import pandas as pd
import pytest

from vkr_energy.history.features import build_features, transform_target, inverse_target
from vkr_energy.history.experiment import metric_row, train_model


def fixture():
    time = pd.date_range("2016-12-20", periods=600, freq="h")
    load = pd.Series(np.arange(600, dtype=float) + 1, index=time)
    weather = pd.DataFrame(dict(airTemperature=np.arange(600) / 100, dewTemperature=0.,
                                windSpeed=2., windDirection=90., seaLvlPressure=1013.,
                                cloudCoverage=3., precipDepth1HR=0.), index=time)
    metadata = dict(sqm=100., primaryspaceusage="Education", lat=50., lng=0.)
    return load, weather, metadata


def test_future_targets_and_future_weather_cannot_change_features():
    load, weather, metadata = fixture()
    original, catalog = build_features(load, weather, metadata)
    cut = load.index[400]
    changed_load = load.copy(); changed_load.loc[cut:] = 1e10
    changed_weather = weather.copy(); changed_weather.loc[cut:] = 1e8
    changed, other_catalog = build_features(changed_load, changed_weather, metadata)
    assert catalog == other_catalog
    features = list(dict.fromkeys(catalog["heew76_residual"] + catalog["buildingsbench168_direct"]))
    pd.testing.assert_frame_equal(original.loc[:cut, features], changed.loc[:cut, features])
    assert original.loc[cut, "y"] != changed.loc[cut, "y"]


def test_exact_lag_values_across_year_boundary_and_missing_grid_hours():
    load, weather, metadata = fixture()
    frame, catalog = build_features(load, weather, metadata)
    moment = pd.Timestamp("2017-01-01")
    for lag in (1, 24, 168):
        assert frame.loc[moment, f"bb_load_lag_{lag:03d}"] == load.loc[moment - pd.Timedelta(hours=lag)]
    missing_hour = load.index[350]
    gapped, _ = build_features(load.drop(missing_hour), weather, metadata)
    assert np.isnan(gapped.loc[load.index[351], "bb_load_lag_001"])
    assert gapped.loc[load.index[352], "bb_load_lag_001"] == load.loc[load.index[351]]
    assert not gapped.loc[load.index[351], "eligible"]
    assert len(catalog["heew76_residual"]) == 76
    assert len(catalog["buildingsbench168_direct"]) == 177
    assert not frame.eligible.iloc[:168].any()


@pytest.mark.parametrize("recipe", ["heew76_residual", "buildingsbench168_direct"])
def test_target_round_trip_and_predictions_do_not_consume_test_targets(recipe):
    load, weather, metadata = fixture()
    frame, catalog = build_features(load, weather, metadata)
    usable = frame[frame.eligible].copy()
    np.testing.assert_allclose(inverse_target(transform_target(usable, recipe), usable, recipe), usable.y)
    train, valid = usable.iloc[:120].copy(), usable.iloc[145:190].copy()
    for subset in (train, valid):
        subset["timestamp"] = subset.index
        subset["issue_time"] = subset.index - pd.Timedelta(hours=1)
        subset["site_id"] = "source"
    config = dict(seed=11, threads=1, early_stopping_rounds=2,
                  recipes={recipe: dict(n_estimators=5, num_leaves=3, min_child_samples=5)})
    model = train_model(train, valid, catalog[recipe], recipe, config)
    first = inverse_target(model.predict(valid[catalog[recipe]]), valid, recipe)
    changed = valid.copy(); changed.y = 1e10
    second = inverse_target(model.predict(changed[catalog[recipe]]), changed, recipe)
    np.testing.assert_array_equal(first, second)
    valid.attrs["held_out_sites"] = ["source"]
    with pytest.raises(ValueError, match="Held-out"):
        train_model(train, valid, catalog[recipe], recipe, config)


def test_zero_history_invalid_weather_and_ordinary_metrics():
    load, weather, metadata = fixture()
    load[:] = 0
    weather["windSpeed"] = -1.
    weather["precipDepth1HR"] = -1.
    frame, _ = build_features(load, weather, metadata)
    assert not frame.eligible.any()
    assert frame.windSpeed_origin.isna().all()
    assert frame.precipDepth1HR_origin.isna().all()
    scored = metric_row(pd.DataFrame({"y": [0., 10., 20.]}), np.array([0., 12., 18.]))
    assert scored["mae_kwh"] == pytest.approx(4 / 3)
    assert scored["wape_pct"] == pytest.approx(100 * 4 / 30)
    assert scored["smape_pct"] == pytest.approx(100 * (4 / 22 + 4 / 38) / 3)
