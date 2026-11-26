import numpy as np
import pandas as pd
import pytest
import joblib
from vkr_energy.real_transfer import daily_features
from vkr_energy.profile_transfer import add_profile,columns as old_columns
from vkr_energy.short_history import HOURS,build,columns,candidates,fit,predict,factorial_summary


def fixture():
    index=pd.date_range('2013-01-01','2013-02-15',freq='h',tz='UTC')
    panel=pd.DataFrame(dict(timestamp=index,y=1+np.arange(len(index))*.001+np.sin(np.arange(len(index))/7)**2))
    reference=daily_features(panel,'a','lcl','Europe/London')
    return panel,reference


@pytest.mark.parametrize('hours',HOURS)
def test_older_and_future_observations_cannot_change_inputs_or_scale(hours):
    panel,reference=fixture()
    issue=pd.Timestamp('2013-01-20',tz='UTC')
    ref=reference[reference.issue.eq(issue)].reset_index(drop=True)
    a=build(panel,ref,hours,'Europe/London')
    panel.loc[(panel.timestamp<issue-pd.Timedelta(hours=hours-1))|(panel.timestamp>issue),'y']=100000
    changed=ref.copy()
    for col in changed.columns:
        if col not in ['home','collection','issue','timestamp','y']:changed[col]=999999
    changed['y']+=100
    b=build(panel,changed,hours,'Europe/London')
    np.testing.assert_array_equal(a[columns(hours)+['scale','day_anchor','profile_anchor']],b[columns(hours)+['scale','day_anchor','profile_anchor']])
    assert not np.array_equal(a.y,b.y)
    allowed=panel[(panel.timestamp>=issue-pd.Timedelta(hours=hours-1))&(panel.timestamp<=issue)]
    assert a.scale.iloc[0]==pytest.approx(allowed.y.mean())


def test_week_context_exactly_reproduces_existing_strong_features():
    panel,ref=fixture()
    result=build(panel,ref,168,'Europe/London')
    old=add_profile(ref)
    np.testing.assert_array_equal(result[old_columns('lightgbm_profile')],old[old_columns('lightgbm_profile')])
    np.testing.assert_array_equal(result.scale,old.scale)


@pytest.mark.parametrize('hours',HOURS)
def test_every_available_profile_value_uses_correct_historical_hour(hours):
    panel,ref=fixture();ref=ref.iloc[:24]
    result=build(panel,ref,hours,'Europe/London');series=panel.set_index('timestamp').y
    for _,row in result.iterrows():
        for day in range(1,hours//24+1):
            expected=series.loc[row.timestamp-pd.Timedelta(days=day)]/row.scale
            assert row[f'aligned_day_{day}']==pytest.approx(expected,rel=1e-6)
    if hours<168:
        assert 'week_anchor' not in result and 'week_anchor_scaled' not in columns(hours)
        assert all(c['target']!='week' for c in candidates(hours))
    if hours==24:np.testing.assert_array_equal(result.profile_anchor,result.day_anchor)
    assert not set(columns(hours)) & {'y','home','collection','timestamp','issue','scale'}


def test_zero_history_is_retained_with_fixed_scale_and_without_older_information():
    panel,ref=fixture();issue=pd.Timestamp('2013-01-20',tz='UTC');ref=ref[ref.issue.eq(issue)]
    panel.loc[(panel.timestamp>=issue-pd.Timedelta(hours=23))&(panel.timestamp<=issue),'y']=0
    result=build(panel,ref,24,'Europe/London')
    assert len(result)==24 and result.scale.eq(1.).all() and result.scale_fallback.all()
    assert result.day_anchor.eq(0).all()
    panel.loc[panel.timestamp<issue-pd.Timedelta(hours=23),'y']=1e6
    other=build(panel,ref,24,'Europe/London')
    np.testing.assert_array_equal(result[columns(24)+['scale']],other[columns(24)+['scale']])
    assert len(build(panel,ref,168,'Europe/London'))==24


def test_near_zero_observations_are_not_silently_replaced_or_filtered():
    panel,ref=fixture();issue=pd.Timestamp('2013-01-20',tz='UTC');ref=ref[ref.issue.eq(issue)]
    panel.loc[(panel.timestamp>=issue-pd.Timedelta(hours=23))&(panel.timestamp<=issue),'y']=1e-5
    result=build(panel,ref,24,'Europe/London')
    assert len(result)==24 and result.scale.eq(1.).all() and result.scale_fallback.all()
    np.testing.assert_allclose(result.lag_0,1e-5)
    assert result.day_anchor.eq(1e-5).all()


def test_missing_observation_is_distinct_from_measured_zero():
    panel,ref=fixture();issue=pd.Timestamp('2013-01-20',tz='UTC');ref=ref[ref.issue.eq(issue)]
    panel.loc[panel.timestamp==issue,'y']=np.nan
    assert build(panel,ref,24,'Europe/London').empty


@pytest.mark.parametrize('hours,loss',[(24,'l1'),(72,'l2'),(168,'l1')])
def test_fit_predict_and_reload_with_bounded_context(tmp_path,hours,loss):
    panel,ref=fixture();frame=build(panel,ref,hours,'Europe/London')
    candidate=next(c for c in candidates(hours) if c['loss']==loss)
    model=fit(frame.iloc[:192],hours,candidate,11,4,frame.iloc[192:240],threads=1)
    prediction=predict(model,frame.iloc[240:264],hours,candidate)
    file=tmp_path/'model.joblib';joblib.dump(model,file)
    np.testing.assert_array_equal(prediction,predict(joblib.load(file),frame.iloc[240:264],hours,candidate))


def test_factorial_separates_uniform_history_penalty_from_domain_interaction():
    rows=[]
    for portfolio in [11,29]:
        for seed in [11,29]:
            for hours in HOURS:
                for mode in ['unseen','known_shared','known_own']:
                    value=.1 if mode=='unseen' else .08
                    if hours==72:value+=.03  # Same penalty in both domains: zero interaction.
                    if hours==24:value+=.07 if mode=='unseen' else .02
                    rows.append(dict(destination='lcl',portfolio=portfolio,seed=seed,hours=hours,mode=mode,wape=value))
    result=factorial_summary(pd.DataFrame(rows))
    np.testing.assert_allclose(result[result.hours.eq(72)].interaction_pp,0,atol=1e-12)
    np.testing.assert_allclose(result[result.hours.eq(24)].interaction_pp,5)
    np.testing.assert_allclose(result[result.hours.eq(24)].gap_pp,7)
