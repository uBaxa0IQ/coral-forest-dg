import numpy as np
import pandas as pd
from vkr_energy.real_transfer import ausgrid_hourly, daily_features, feature_columns, complete_blocks, balanced_days


def raw(channels=('GC','CL','GG'), date='1/01/2013'):
    times=[f'{i//2}:{30 if i%2 else 0:02d}' for i in range(1,48)]+['0:00']
    return pd.DataFrame([dict(date=date, **{'Consumption Category':c,'Row Quality':''}, **{t:v for t in times})
                         for c,v in zip(channels,[1.,2.,100.])])


def test_consumption_sums_gc_cl_but_never_generation():
    panel=ausgrid_hourly(raw())
    assert panel.y.dropna().eq(6.).all() and panel.y.notna().sum()==24
    first=panel[panel.y.notna()].timestamp.iloc[0]
    assert first==pd.Timestamp('2013-01-01 01:00',tz='Australia/Sydney').tz_convert('UTC')


def test_nonactual_channel_does_not_become_observed_total():
    data=raw();data.loc[data['Consumption Category'].eq('CL'),'Row Quality']='NA'
    assert ausgrid_hourly(data).y.isna().all()


def test_structurally_absent_controlled_channel_is_distinct_from_missing_day():
    panel=ausgrid_hourly(raw(('GC',)))
    assert panel.y.dropna().eq(2.).all()
    data=pd.concat([raw(('GC',)),raw(('CL',),date='2/01/2013')],ignore_index=True)
    assert ausgrid_hourly(data).y.isna().all()


def test_dst_transition_day_excluded():
    assert ausgrid_hourly(raw(date='7/04/2013')).y.isna().all()


def panel():
    index=pd.date_range('2013-01-01','2013-07-02',freq='h',tz='UTC')
    return pd.DataFrame({'timestamp':index,'y':1+np.arange(len(index))%24/24})


def test_future_target_values_do_not_change_features_or_scaling():
    data=panel(); issue=pd.Timestamp('2013-02-01',tz='UTC')
    before=daily_features(data,'a','lcl','Europe/London')
    data.loc[data.timestamp>issue,'y']=1000
    after=daily_features(data,'a','lcl','Europe/London')
    a=before[before.issue.eq(issue)];b=after[after.issue.eq(issue)]
    assert len(a)==len(b)==24
    np.testing.assert_array_equal(a[feature_columns()+['scale']],b[feature_columns()+['scale']])
    assert not np.array_equal(a.y,b.y)


def test_history_ends_at_issue_and_day_anchor_is_available():
    data=panel(); f=daily_features(data,'a','lcl','Europe/London');r=f.iloc[0]
    y=data.set_index('timestamp').y
    assert np.isclose(r.lag_0*r.scale,y.loc[r.issue],rtol=1e-6)
    assert r.day_anchor==y.loc[r.timestamp-pd.Timedelta(hours=24)]
    assert f.timestamp.gt(f.issue).all()


def test_global_cutoffs_remove_partial_local_days():
    f=daily_features(panel(),'a','ausgrid','Australia/Sydney')
    cut=f[f.timestamp<'2013-02-01T00:00:00Z']
    complete=complete_blocks(cut)
    assert complete.groupby('issue').size().eq(24).all()
    picked=balanced_days(complete,['a'],10,'test')
    assert len(picked)==240 and picked.timestamp.max()<pd.Timestamp('2013-02-01',tz='UTC')
