import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits
from vkr_energy.study.data import weather_features, balanced_sample, feature_names
from vkr_energy.study.design import candidates, folds, paired_parameters, backend_parameters
from vkr_energy.study.engine import check_split, score, execute_job
from vkr_energy.study.models import ForecastModel
from vkr_energy.study.common import write, read, digest

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/forecast_1h_nested.json").read_text())


def test_weather_features_never_use_future_or_skip_missing_hours():
    time = pd.date_range("2016-01-01", periods=50, freq="h")
    weather = pd.DataFrame(dict(timestamp=time, site_id="A", airTemperature=np.arange(50.),
                                dewTemperature=np.arange(50.), windSpeed=1.))
    original = weather_features(weather, CONFIG).set_index("timestamp")
    changed = weather.copy()
    changed.loc[changed.timestamp >= time[25], "airTemperature"] = 1e9
    second = weather_features(changed, CONFIG).set_index("timestamp")
    np.testing.assert_array_equal(original.loc[:time[25], "airTemperature_past1h"], second.loc[:time[25], "airTemperature_past1h"])
    np.testing.assert_array_equal(original.loc[:time[25], "airTemperature_past24h_mean"], second.loc[:time[25], "airTemperature_past24h_mean"])
    missing = weather_features(weather.drop(index=10), CONFIG).set_index("timestamp")
    assert np.isnan(missing.loc[time[11], "airTemperature_past1h"])
    assert missing.loc[time[12], "airTemperature_past1h"] == 11.


def test_nested_folds_and_search_are_deterministic_and_controls_match_capacity():
    sites = list("ABCDEFGHIJKL")
    for method in CONFIG["methods"]:
        choices = candidates(method, 32, 11)
        assert choices == candidates(method, 32, 11)
        assert len({json.dumps(p, sort_keys=True) for p in choices}) == 32
        if method in CONFIG["paired_controls"]:
            control = paired_parameters(method, choices[0])
            field = "gamma" if method == "anchor" else "strength"
            assert {k:v for k,v in control.items() if k != field} == {k:v for k,v in choices[0].items() if k != field}
    full = folds(sites, "C", CONFIG["search"]["stages"][-1], CONFIG["inner_windows"])
    assert len(full) == 22 and all(s != "C" for s, _ in full)
    numeric, categorical = feature_names(CONFIG)
    assert not {"y", "building_id", "site_id", "eui"} & set(numeric + categorical)


def fixture_frame(sites, timestamp):
    rng = np.random.default_rng(929)
    parts = []
    for site in sites:
        x = rng.normal(size=80)
        parts.append(pd.DataFrame(dict(site_id=site, building_id=site + "_one", timestamp=pd.Timestamp(timestamp),
                                       issue_time=pd.Timestamp(timestamp)-pd.Timedelta(hours=1), x=x,
                                       kind=np.where(x > 0, "school", "office"), y=np.exp(2 + .2*x))))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("method", CONFIG["methods"])
def test_forecast_bundle_all_methods_and_validation_targets_unused(method):
    train = fixture_frame(["A", "B", "C"], "2016-06-28")
    validation = fixture_frame(["D"], "2016-07-01")
    parameters = candidates(method, 1, 11)[0]
    parameters["rounds"] = 3
    p = backend_parameters(method, parameters)
    with threadpool_limits(limits=1):
        model = ForecastModel(method, p, 11, ["x"], ["kind"], threads=1).fit(train)
        prediction, _ = model.predict(validation)
        changed = validation.copy(); changed.y = 1e12
        other, _ = model.predict(changed)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction, other)


def test_worker_search_path_end_to_end_and_outer_guard(tmp_path):
    protocol = dict(config=CONFIG)
    write(tmp_path / "protocol.json", protocol)
    write(tmp_path / "prepared/manifest.json", dict(sites=["A", "B", "C", "D"], numeric_features=["x"], categorical_features=["kind"]))
    folder = tmp_path / "prepared/search"; folder.mkdir(exist_ok=True)
    for site in ["B", "C"]:
        fixture_frame([site], "2016-06-28").to_parquet(folder / f"s0_w0_train_{site}.parquet", index=False)
    fixture_frame(["D"], "2016-07-01").to_parquet(folder / "s0_w0_validation_D.parquet", index=False)
    p = candidates("hist_gbdt", 1, 11)[0]; p["rounds"] = 3
    task = dict(key="fixture", phase="search", run=str(tmp_path), outer="A", inner="D", method="hist_gbdt", parameters=p, seed=11, stage=0, window=0)
    result = execute_job(task)
    assert result["status"] == "ok", result
    assert result["training_rows"] == 160
    denied = dict(task, key="denied", phase="final")
    assert execute_job(denied)["status"] == "failed"


def test_time_and_site_guard_and_metrics():
    train = fixture_frame(["A", "B"], "2016-06-28")
    validation = fixture_frame(["C"], "2016-07-01")
    check_split(train, validation)
    with pytest.raises(ValueError): check_split(train, train)
    late = train.copy(); late.timestamp = pd.Timestamp("2016-07-02")
    with pytest.raises(ValueError, match="issue time"): check_split(late, validation)
    result, buildings = score(validation, validation.y.to_numpy())
    assert result["macro_building_rmsle"] == result["pooled_rmse_kwh"] == 0.


def test_registered_final_job_saves_model_predictions_and_checks_metrics(tmp_path):
    write(tmp_path / "protocol.json", dict(config=CONFIG))
    write(tmp_path / "prepared/manifest.json", dict(sites=["A", "B", "C", "D"], numeric_features=["x"], categorical_features=["kind"]))
    folder = tmp_path / "prepared/full"; folder.mkdir(exist_ok=True)
    for site in ["B", "C", "D"]:
        fixture_frame([site], "2016-06-28").to_parquet(folder / f"{site}_2016.parquet", index=False)
    fixture_frame(["A"], "2017-01-01").to_parquet(folder / "A_2017.parquet", index=False)
    p = candidates("catboost", 1, 11)[0]; p["rounds"] = 3
    task = dict(key="final_fixture", phase="final", run=str(tmp_path), outer="A", method="catboost", label="catboost", parameters=p, seed=11)
    write(tmp_path / "final_protocol.json", dict(selections={}, selection_sha256=digest({}), jobs=[task]))
    result = execute_job(task)
    assert result["status"] == "ok", result
    assert result["independent_saved_metric_check"]
    assert result["replay_max_difference"] <= 1e-10
    assert (tmp_path / "predictions/final_fixture.parquet").exists()
