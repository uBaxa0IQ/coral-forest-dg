"""Meter/calendar forecasts with explicitly bounded target-building context.

This is a controlled onboarding simulation on real observations, not a claimed
replication of a published adaptation algorithm or verified commissioning dates.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

HOURS = [24,72,168]


def columns(hours):
    if hours not in HOURS: raise ValueError('Unregistered history length')
    return ([f'lag_{i}' for i in range(hours)] + ['log_scale','day_anchor_scaled']
        + (['week_anchor_scaled'] if hours==168 else [])
        + ['mean24_scaled',f'std{hours}_scaled','lead','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos']
        + [f'aligned_day_{d}' for d in range(1,hours//24+1)]
        + ['profile_mean','profile_median','profile_std','profile_min','profile_max'])


def build(panel,reference,hours,zone):
    """Rebuild from original hourly energy, never undo old 168h normalization.

    Reference supplies only forecast keys and labels, not cached predictors.
    Common-cohort intersection across histories is handled by the coordinator.
    """
    columns(hours)
    ref=reference[['home','collection','issue','timestamp','y']].copy().reset_index(drop=True)
    if ref.empty: raise ValueError('Empty reference')
    if ref.home.nunique()!=1 or ref.collection.nunique()!=1: raise ValueError('Expected one home')
    if ref.duplicated(['issue','timestamp']).any(): raise ValueError('Duplicate forecast key')
    if not ref.groupby('issue',sort=False).size().eq(24).all(): raise ValueError('Incomplete forecast days')
    origins=pd.DatetimeIndex(ref.issue.drop_duplicates())
    expected=pd.DatetimeIndex(np.repeat(origins.asi8,24),tz='UTC')+pd.to_timedelta(np.tile(np.arange(1,25),len(origins)),unit='h')
    if not pd.DatetimeIndex(ref.timestamp).equals(expected): raise ValueError('Unexpected horizon/order')
    series=panel.set_index('timestamp').y
    if series.index.tz is None or series.index.has_duplicates: raise ValueError('Expected unique aware observations')
    index=pd.DatetimeIndex(np.repeat(origins.asi8,hours),tz='UTC')-pd.to_timedelta(np.tile(np.arange(hours),len(origins)),unit='h')
    history=series.reindex(index).to_numpy(dtype=float).reshape(-1,hours)
    mean=history.mean(axis=1)
    # Observed all-zero history is not missing data. Use a fixed physical unit
    # for normalization when the measured mean is too small, without reading
    # older observations, other buildings or future labels. Preserve all rows.
    scale=np.where(mean>1e-4,mean,1.)
    valid=np.isfinite(history).all(axis=1)&(history>=0).all(axis=1)
    keep=np.repeat(valid,24)
    result=ref.loc[keep].reset_index(drop=True)
    history,scale=history[valid],scale[valid]
    matrix=np.repeat(history/scale[:,None],24,axis=0).astype(np.float32)
    result=pd.concat([pd.DataFrame(matrix,columns=[f'lag_{i}' for i in range(hours)]),result],axis=1)
    result['scale']=np.repeat(scale,24)
    result['scale_fallback']=np.repeat(mean[valid]<=1e-4,24)
    result['log_scale']=np.log1p(result.scale).astype(np.float32)
    lead=np.tile(np.arange(1,25),len(history))
    aligned=np.take_along_axis(matrix,24*np.arange(1,hours//24+1)[None,:]-lead[:,None],axis=1)
    # Raw anchors are also obtained strictly from the allowed historical window.
    raw=np.repeat(history,24,axis=0)
    result['day_anchor']=raw[np.arange(len(raw)),24-lead]
    result['day_anchor_scaled']=(result.day_anchor/result.scale).astype(np.float32)
    if hours==168:
        result['week_anchor']=raw[np.arange(len(raw)),168-lead]
        result['week_anchor_scaled']=(result.week_anchor/result.scale).astype(np.float32)
    result['mean24_scaled']=np.repeat(history[:,:24].mean(axis=1)/scale,24).astype(np.float32)
    result[f'std{hours}_scaled']=np.repeat(history.std(axis=1)/scale,24).astype(np.float32)
    result['lead']=lead.astype(np.float32)
    calendar=(pd.DatetimeIndex(result.timestamp)-pd.Timedelta(hours=1)).tz_convert(zone)
    for name,value,period in [('hour',calendar.hour,24),('dow',calendar.dayofweek,7),('doy',calendar.dayofyear,365.25)]:
        result[name+'_sin']=np.sin(2*np.pi*value/period).astype(np.float32)
        result[name+'_cos']=np.cos(2*np.pi*value/period).astype(np.float32)
    profiles=np.column_stack([aligned,aligned.mean(axis=1),np.median(aligned,axis=1),aligned.std(axis=1),aligned.min(axis=1),aligned.max(axis=1)])
    names=[f'aligned_day_{d}' for d in range(1,hours//24+1)]+['profile_mean','profile_median','profile_std','profile_min','profile_max']
    result=pd.concat([result,pd.DataFrame(profiles.astype(np.float32),columns=names)],axis=1)
    result['profile_anchor']=np.take_along_axis(raw,24*np.arange(1,hours//24+1)[None,:]-lead[:,None],axis=1).mean(axis=1)
    if not np.isfinite(result[columns(hours)].to_numpy()).all(): raise ValueError('Nonfinite bounded features')
    return result


def candidates(hours):
    columns(hours)
    settings=[('day','l1',31),('day','l1',63),('direct','l1',63),('profile','l1',63),('day','l2',31),('direct','l2',63)]
    if hours==168: settings.append(('week','l1',63))
    return [dict(id=i,target=t,loss=loss,leaves=leaves) for i,(t,loss,leaves) in enumerate(settings)]


def offset(frame,candidate):
    return np.zeros(len(frame)) if candidate['target']=='direct' else frame[candidate['target']+'_anchor'].to_numpy()


def fit(train,hours,candidate,seed,rounds,valid=None,threads=4):
    features=columns(hours)
    model=LGBMRegressor(objective='regression_l1' if candidate['loss']=='l1' else 'regression',
        n_estimators=rounds,learning_rate=.05,num_leaves=candidate['leaves'],min_child_samples=40,
        reg_lambda=1.,max_bin=128,metric='l1',feature_fraction=.9,bagging_fraction=.9,bagging_freq=1,
        n_jobs=threads,deterministic=True,force_col_wise=True,random_state=seed,verbosity=-1)
    y=(train.y.to_numpy()-offset(train,candidate))/train.scale.to_numpy()
    kw={}
    if valid is not None:
        vy=(valid.y.to_numpy()-offset(valid,candidate))/valid.scale.to_numpy()
        kw=dict(eval_set=[(valid[features],vy)],eval_metric='l1',
            callbacks=[early_stopping(40,first_metric_only=True,verbose=False),log_evaluation(0)])
    model.fit(train[features],y,**kw)
    return model


def predict(model,frame,hours,candidate):
    result=np.maximum(0,model.predict(frame[columns(hours)])*frame.scale.to_numpy()+offset(frame,candidate))
    if not np.isfinite(result).all(): raise ValueError('Nonfinite prediction')
    return result


def factorial_summary(summary):
    """Differences in WAPE percentage points; comparison never uses H-varying scales."""
    rows=[]
    for destination in sorted(summary.destination.unique()):
        subset=summary[summary.destination.eq(destination)]
        for portfolio in sorted(subset.portfolio.unique()):
            for seed in sorted(subset.seed.unique()):
                values=subset[(subset.portfolio==portfolio)&(subset.seed==seed)].set_index(['hours','mode']).wape
                for control in ['known_shared','known_own']:
                    gap168=values.loc[(168,'unseen')]-values.loc[(168,control)]
                    for hours in HOURS:
                        gap=values.loc[(hours,'unseen')]-values.loc[(hours,control)]
                        rows.append(dict(destination=destination,portfolio=portfolio,seed=seed,control=control,hours=hours,
                            gap_pp=100*gap,history_penalty_unseen_pp=100*(values.loc[(hours,'unseen')]-values.loc[(168,'unseen')]),
                            history_penalty_known_pp=100*(values.loc[(hours,control)]-values.loc[(168,control)]),
                            interaction_pp=100*(gap-gap168)))
    return pd.DataFrame(rows)
