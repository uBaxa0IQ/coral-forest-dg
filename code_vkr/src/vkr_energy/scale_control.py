"""Conventional continuous source-derived scale floor for the 24h diagnostic."""
import numpy as np
from .short_history import columns


def source_floor(train):
    days=train.drop_duplicates(['home','issue'])
    means=days.mean24_scaled.to_numpy(dtype=float)*days.scale.to_numpy(dtype=float)
    if not np.isfinite(means).all() or (means<0).any():raise ValueError('Invalid source means')
    # Fixed rule, not selected on external predictions. A physical fallback
    # handles an entirely zero lower source quantile without deleting rows.
    return max(float(np.quantile(means,.01)),1e-4)


def transform(frame,floor):
    if not np.isfinite(floor) or floor<=0:raise ValueError('Invalid scale floor')
    result=frame.copy()
    old=frame.scale.to_numpy(dtype=float)
    actual=frame.mean24_scaled.to_numpy(dtype=float)*old
    new=np.maximum(actual,floor)
    if not (old>0).all() or not np.isfinite(new).all():raise ValueError('Invalid scales')
    ratio=old/new
    invariant={'lead','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos','log_scale'}
    for name in columns(24):
        if name not in invariant:result[name]=(frame[name].to_numpy(dtype=float)*ratio).astype(np.float32)
    result['scale']=new
    result['log_scale']=np.log1p(new).astype(np.float32)
    result['scale_floored']=actual<floor
    return result
