import joblib
import numpy as np
import pandas as pd
import pytest
from vkr_energy.real_transfer import daily_features, feature_columns
from vkr_energy.profile_transfer import (VARIANTS, add_profile, profile_columns, columns,
                                         candidates, fit, predict, selected_rounds)


def test_alignment_covers_every_lead_and_seven_elapsed_days():
    # Each lag encodes its own time offset; check all 168 alignments directly.
    frame = pd.DataFrame(np.tile(np.arange(168), (24,1)), columns=[f'lag_{i}' for i in range(168)])
    frame['lead'] = np.arange(1,25)
    result = add_profile(frame)
    for h in range(1,25):
        expected = np.array([24*d-h for d in range(1,8)])
        np.testing.assert_array_equal(result.loc[h-1, [f'aligned_day_{d}' for d in range(1,8)]], expected)
        assert result.loc[h-1, 'profile_median'] == np.median(expected)


def test_future_observations_do_not_change_profile_or_inputs():
    index = pd.date_range('2013-01-01','2013-03-01',freq='h',tz='UTC')
    panel = pd.DataFrame({'timestamp':index,'y':1+np.sin(np.arange(len(index))/7)**2})
    issue = pd.Timestamp('2013-02-01',tz='UTC')
    before = daily_features(panel,'a','lcl','Europe/London')
    panel.loc[panel.timestamp>issue,'y'] = 10000
    after = daily_features(panel,'a','lcl','Europe/London')
    a = add_profile(before[before.issue.eq(issue)])
    b = add_profile(after[after.issue.eq(issue)])
    np.testing.assert_array_equal(a[columns('lightgbm_profile')], b[columns('lightgbm_profile')])
    assert not np.array_equal(a.y, b.y)
    np.testing.assert_allclose(a.aligned_day_1, a.day_anchor_scaled, rtol=1e-6)
    np.testing.assert_allclose(a.aligned_day_7, a.week_anchor_scaled, rtol=1e-6)


@pytest.mark.parametrize('lead',[0,25,1.5,np.nan])
def test_invalid_leads_rejected(lead):
    with pytest.raises(ValueError,match='lead'):
        add_profile(pd.DataFrame({'lead':[lead]}))


@pytest.mark.parametrize('variant',VARIANTS)
@pytest.mark.parametrize('candidate_id',[2,4])
def test_both_losses_fit_predict_and_reload(tmp_path,variant,candidate_id):
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.uniform(.1,2,(192,len(feature_columns()))),columns=feature_columns())
    frame['lead'] = np.tile(np.arange(1,25),8)
    frame['scale'] = 2.
    frame['day_anchor'] = frame.day_anchor_scaled*2
    frame['week_anchor'] = frame.week_anchor_scaled*2
    frame['y'] = frame.lag_0*2 + .1
    frame = add_profile(frame)
    candidate = candidates(variant)[candidate_id]
    model = fit(frame.iloc[:144],variant,candidate,11,5,frame.iloc[144:],threads=1)
    assert 1 <= selected_rounds(model,variant) <= 5
    expected = predict(model,frame,variant,candidate)
    assert np.isfinite(expected).all() and (expected >= 0).all()
    file = tmp_path/'model.joblib'
    joblib.dump(model,file)
    np.testing.assert_array_equal(expected,predict(joblib.load(file),frame,variant,candidate))


def test_feature_whitelist_excludes_targets_and_identifiers():
    for variant in VARIANTS:
        assert not set(columns(variant)) & {'y','home','collection','issue','timestamp','day_anchor','week_anchor'}
    assert columns('catboost_base') == feature_columns()
    assert len(profile_columns()) == 12
