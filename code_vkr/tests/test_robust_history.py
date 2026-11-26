import joblib
import numpy as np
import pandas as pd
import pytest
from vkr_energy.real_transfer import daily_features
from vkr_energy.short_history import build,columns,candidates,fit,predict
from vkr_energy.robust_history import actual_mean,source_floor,transform,comparisons
from vkr_energy.scale_control import transform as old_transform,source_floor as old_floor


def data(h):
    times=pd.date_range('2013-01-01','2013-02-10',freq='h',tz='UTC')
    panel=pd.DataFrame(dict(timestamp=times,y=.01+np.sin(np.arange(len(times))/9)**2))
    ref=daily_features(panel,'a','lcl','Europe/London')
    return build(panel,ref,h,'Europe/London'),panel


@pytest.mark.parametrize('h',[24,168])
def test_scale_uses_mean_of_the_correct_available_window(h):
    frame,panel=data(h);issue=frame.issue.iloc[0]
    expected=panel[(panel.timestamp<=issue)&(panel.timestamp>=issue-pd.Timedelta(hours=h-1))].y.mean()
    assert actual_mean(frame,h)[0]==pytest.approx(expected,rel=1e-6)
    transformed=transform(frame,h,.7)
    for name in columns(h):
        if name.startswith(('lag_','aligned_day_','profile_')) or name in ['mean24_scaled',f'std{h}_scaled','day_anchor_scaled','week_anchor_scaled']:
            np.testing.assert_allclose(frame[name]*frame.scale,transformed[name]*transformed.scale,rtol=2e-6,atol=1e-7)
    pd.testing.assert_frame_equal(frame[['home','issue','timestamp','y','day_anchor','profile_anchor']],transformed[['home','issue','timestamp','y','day_anchor','profile_anchor']])


def test_24h_rule_reproduces_the_completed_scale_control():
    frame,_=data(24);floor=source_floor(frame,24)
    assert floor==old_floor(frame)
    pd.testing.assert_frame_equal(transform(frame,24,floor),old_transform(frame,floor))


@pytest.mark.parametrize('h',[24,168])
def test_floor_fitting_is_insensitive_to_labels_and_duplicated_hour_rows(h):
    frame,_=data(h);train=frame.iloc[:192]
    expected=source_floor(train,h)
    duplicate=pd.concat([train.assign(y=1e9),train.iloc[:24]],ignore_index=True)
    assert source_floor(duplicate,h)==expected
    # Future validation values never enter the train-only floor API.
    transformed=transform(frame,h,expected)
    other=transform(frame.assign(y=1e12),h,expected)
    np.testing.assert_array_equal(transformed[columns(h)],other[columns(h)])


@pytest.mark.parametrize('h,loss',[(24,'l1'),(168,'l2')])
def test_fit_and_reload_after_floor_transform(h,loss,tmp_path):
    frame,_=data(h);floor=source_floor(frame.iloc[:192],h)
    train=transform(frame.iloc[:192],h,floor);valid=transform(frame.iloc[192:240],h,floor)
    spec=next(c for c in candidates(h) if c['loss']==loss)
    model=fit(train,h,spec,11,4,valid,threads=1)
    path=tmp_path/'model.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(predict(model,valid,h,spec),predict(joblib.load(path),valid,h,spec))


def test_comparison_separates_history_penalty_and_transfer_gap():
    rows=[]
    for dest in ['lcl','ausgrid']:
        for p in [11,29]:
            for seed in [11,29]:
                for h in [24,168]:
                    for mode in ['unseen','known_own','known_shared']:
                        wape=.4+(.02 if mode=='unseen' else 0)+(.05 if h==24 else 0)
                        rows.append(dict(destination=dest,portfolio=p,seed=seed,hours=h,mode=mode,wape=wape))
    result=pd.DataFrame(comparisons(pd.DataFrame(rows)))
    assert len(result)==32
    np.testing.assert_allclose(result.gap_pp,2)
    np.testing.assert_allclose(result.interaction_pp,0,atol=1e-12)
