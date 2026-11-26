"""Source-fitted continuous scale normalization for bounded histories."""
import numpy as np
from .short_history import columns


def actual_mean(frame,hours):
    columns(hours)
    if hours==24:
        return frame.mean24_scaled.to_numpy(dtype=float)*frame.scale.to_numpy(dtype=float)
    lags=frame[[f'lag_{i}' for i in range(hours)]].to_numpy(dtype=float)
    return lags.mean(axis=1)*frame.scale.to_numpy(dtype=float)


def source_floor(train,hours):
    days=train.drop_duplicates(['home','issue'])
    means=actual_mean(days,hours)
    if not np.isfinite(means).all() or (means<0).any():raise ValueError('Invalid historical means')
    return max(1e-4,float(np.quantile(means,.01)))


def transform(frame,hours,floor):
    if not np.isfinite(floor) or floor<=0:raise ValueError('Invalid scale floor')
    result=frame.copy()
    old=frame.scale.to_numpy(dtype=float)
    means=actual_mean(frame,hours)
    new=np.maximum(means,floor)
    if not (old>0).all() or not np.isfinite(new).all():raise ValueError('Invalid scales')
    ratio=old/new
    unchanged={'lead','hour_sin','hour_cos','dow_sin','dow_cos','doy_sin','doy_cos','log_scale'}
    for name in columns(hours):
        if name not in unchanged:result[name]=(frame[name].to_numpy(dtype=float)*ratio).astype(np.float32)
    result['scale']=new
    result['log_scale']=np.log1p(new).astype(np.float32)
    result=result.copy()  # Consolidate replaced numeric blocks before adding diagnostics.
    result['scale_floored']=means<floor
    return result


def comparisons(summary):
    rows=[]
    for dest in ['lcl','ausgrid']:
        subset=summary[summary.destination.eq(dest)]
        for control in ['known_own','known_shared']:
            for portfolio in [11,29]:
                for seed in [11,29]:
                    group=subset[(subset.portfolio==portfolio)&(subset.seed==seed)].set_index(['hours','mode'])
                    weekgap=group.loc[(168,'unseen'),'wape']-group.loc[(168,control),'wape']
                    for h in [24,168]:
                        a,b=group.loc[(h,'unseen'),'wape'],group.loc[(h,control),'wape']
                        gap=a-b
                        rows.append(dict(destination=dest,control=control,portfolio=portfolio,seed=seed,hours=h,
                            unseen_wape=a,control_wape=b,gap_pp=100*gap,relative_pct=100*gap/b,
                            interaction_pp=100*(gap-weekgap)))
    return rows
