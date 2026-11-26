import numpy as np
import pandas as pd
import pytest
from vkr_energy.short_history import build,columns
from vkr_energy.real_transfer import daily_features
from vkr_energy.scale_control import source_floor,transform


def frame():
    times=pd.date_range('2013-01-01','2013-01-20',freq='h',tz='UTC')
    panel=pd.DataFrame(dict(timestamp=times,y=np.tile(np.arange(1,25),len(times)//24+1)[:len(times)]*.01))
    return build(panel,daily_features(panel,'a','lcl','Europe/London'),24,'Europe/London')


def test_transform_preserves_physical_lags_anchors_targets_and_keys():
    a=frame();b=transform(a,1.)
    for name in [f'lag_{i}' for i in range(24)]+['mean24_scaled','profile_mean','profile_std','day_anchor_scaled']:
        np.testing.assert_allclose(a[name]*a.scale,b[name]*b.scale,rtol=1e-6,atol=1e-8)
    pd.testing.assert_frame_equal(a[['home','issue','timestamp','y','day_anchor','profile_anchor']],b[['home','issue','timestamp','y','day_anchor','profile_anchor']])
    assert b.scale.eq(1.).all()


def test_floor_uses_source_days_once_and_ignores_future_labels():
    a=frame();expected=source_floor(a)
    b=a.assign(y=1e9)
    # Duplicating a forecast day must not change the source scale quantile.
    b=pd.concat([b,b.iloc[:24]],ignore_index=True)
    assert source_floor(b)==expected
    np.testing.assert_array_equal(transform(a,.2)[columns(24)],transform(a.assign(y=-100),.2)[columns(24)])


def test_zero_history_and_discontinuity_are_replaced_by_continuous_floor():
    a=frame().iloc[:24].copy()
    for name in columns(24):
        if name.startswith('lag_') or name in ['mean24_scaled','day_anchor_scaled','aligned_day_1','profile_mean','profile_median','profile_std','profile_min','profile_max','std24_scaled']:
            a[name]=0.
    a['scale']=1.
    b=transform(a,.1)
    assert b.scale.eq(.1).all() and b.scale_floored.all()
    assert source_floor(a)==1e-4
    with pytest.raises(ValueError):transform(a,0)
