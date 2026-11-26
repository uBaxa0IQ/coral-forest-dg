import joblib
import numpy as np
import pandas as pd
import pytest
from vkr_energy.cold_start import (HOURS, build, features, select_days, row_hash,
                                   OrdinaryModel, candidates, errors, macro_nmae)


def inputs():
    index = pd.date_range('2016-01-01', '2016-12-31 23:00', freq='h')
    load = pd.Series(2 + np.sin(np.arange(len(index)) / 7), index=index)
    temperature = pd.Series(10., index=index)
    meta = dict(building_id='b', site_id='s', primaryspaceusage='Office', sqm=100.)
    return load, temperature, meta


@pytest.mark.parametrize('h', HOURS)
def test_inputs_stop_at_issue_and_zero_needs_no_history(h):
    load, temp, meta = inputs()
    start, end = '2016-02-08', '2016-02-09'
    frame = build(load, temp, meta, h, start, end)
    changed = load.copy()
    changed.loc[start:] = 1e8
    other = build(changed, temp, meta, h, start, end)
    columns = [c for c in frame if c not in ['y']]
    pd.testing.assert_frame_equal(frame[columns], other[columns])
    if h:
        # Arbitrarily old history must not change the bounded window.
        changed = load.copy()
        changed.loc[changed.index < pd.Timestamp(start) - pd.Timedelta(hours=h)] = 1e8
        other = build(changed, temp, meta, h, start, end)
        pd.testing.assert_frame_equal(frame, other)
    else:
        load.loc[load.index < start] = np.nan
        other = build(load, temp, meta, h, start, end)
        pd.testing.assert_frame_equal(frame, other)


@pytest.mark.parametrize('h', [24, 72, 168])
def test_observed_zero_is_eligible_but_missing_is_not(h):
    load, temp, meta = inputs()
    load[:] = 0.
    frame = build(load, temp, meta, h, '2016-02-08', '2016-02-09')
    assert frame.eligible.all()
    load.loc['2016-02-07 12:00'] = np.nan
    frame = build(load, temp, meta, h, '2016-02-08', '2016-02-09')
    assert not frame.eligible.any()


def test_season_balanced_sampling_is_identical_across_histories_and_order():
    load, temp, meta = inputs()
    selected = []
    for h in HOURS:
        frame = build(load, temp, meta, h, '2016-01-08', '2017-01-01')
        sample = select_days(frame, 24, 412)
        selected.append(row_hash(sample))
        assert sample.groupby(sample.timestamp.dt.quarter).size().eq(144).all()
        assert row_hash(select_days(frame.sample(frac=1, random_state=7), 24, 412)) == row_hash(sample)
    assert len(set(selected)) == 1


@pytest.mark.parametrize('method,h', [('catboost', 0), ('catboost', 24), ('lightgbm', 0), ('lightgbm', 168)])
def test_model_reload_and_target_independent_inference(method, h, tmp_path):
    load, temp, meta = inputs()
    frame = build(load, temp, meta, h, '2016-02-01', '2016-02-12')
    train, valid = frame.iloc[:192].copy(), frame.iloc[216:].copy()
    model = OrdinaryModel(method, h, candidates(h)[0], threads=1).fit(train, valid, 5)
    pred = model.predict(valid)
    np.testing.assert_array_equal(pred, model.predict(valid.assign(y=1e12)))
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    np.testing.assert_array_equal(pred, joblib.load(path).predict(valid))
    if h:
        assert model.floor_ == pytest.approx(train.drop_duplicates(['building', 'issue']).hist_mean.quantile(.01))
        assert all('site' not in name and 'building' not in name for name in features(h))


def test_metric_equal_weights_seasons_then_buildings_and_keeps_zero_undefined():
    frame = pd.DataFrame(dict(building=['a', 'a', 'b', 'c'], site=['s']*4,
        timestamp=pd.to_datetime(['2017-01-08', '2017-04-08', '2017-01-08', '2017-01-08']),
        y=[1., 10., 100., 0.]))
    prediction = np.array([2., 10., 150., 1.])
    score = errors(frame, prediction)
    assert np.isnan(score.loc[score.building.eq('c'), 'nmae'].iloc[0])
    assert macro_nmae(frame, prediction) == pytest.approx(.5)
