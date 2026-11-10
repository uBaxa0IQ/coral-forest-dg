"""Inference-only diagnostics in kWh and WAPE on matched known/new site hours.

Every model is reused unchanged. The simple source-mean reference is computed
from training responses only and is not part of the original method ranking.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/forecast_1h_budget_v2'
REPORT=ROOT.parent/'vkr/results/forecast_1h_budget_v2'
OUT=REPORT/'error_diagnostics'
sys.path.insert(0,str(RUN/'runtime/src'))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from vkr_energy.study.common import read,write,digest_file
from vkr_energy.study.data import balanced_sample
from vkr_energy.study.engine import full_training

SEED=20261110


def plain_metrics(frame,prediction):
    y=frame.y.to_numpy(dtype=float)
    p=np.asarray(prediction,dtype=float)
    if len(p)!=len(y) or not np.isfinite(p).all(): raise ValueError('Invalid predictions')
    error=p-y
    return dict(rows=len(y),buildings=frame.building_id.nunique(),actual_sum=float(y.sum()),
                absolute_error_sum=float(np.abs(error).sum()),squared_error_sum=float(np.square(error).sum()),
                predicted_sum=float(p.sum()))


def with_units(row):
    return dict(mae_kwh=row['absolute_error_sum']/row['rows'],
                rmse_kwh=float(np.sqrt(row['squared_error_sum']/row['rows'])),
                wape_pct=100*row['absolute_error_sum']/row['actual_sum'],
                bias_pct=100*(row['predicted_sum']-row['actual_sum'])/row['actual_sum'],
                mean_actual_kwh=row['actual_sum']/row['rows'])


def prepare_samples(hours):
    destination=RUN/'error_diagnostics'/f'sample2017_h{hours}'
    destination.mkdir(parents=True,exist_ok=True)
    info=read(RUN/'prepared/manifest.json')
    stats=[]
    for site in info['sites']:
        full=pd.read_parquet(RUN/f'prepared/full/{site}_2017.parquet')
        sample=balanced_sample(full,hours*full.building_id.nunique(),SEED).sort_values(['building_id','timestamp']).reset_index(drop=True)
        assert sample.groupby('building_id',observed=True).size().eq(hours).all()
        path=destination/(site+'.parquet')
        if not path.exists(): sample.to_parquet(path,index=False)
        else: pd.testing.assert_frame_equal(pd.read_parquet(path),sample)
        stats.append(dict(site_id=site,rows=len(full),buildings=full.building_id.nunique(),actual_sum=float(full.y.sum()),
                          mean_actual_kwh=float(full.y.mean()),sample_rows=len(sample),sample_sha256=digest_file(path)))
    pd.DataFrame(stats).to_csv(OUT/'actual_consumption_by_site.csv',index=False)
    config=dict(hours_per_building=hours,seed=SEED,sample_folder=str(destination),sites=info['sites'],
                sample_rows=sum(s['sample_rows'] for s in stats),full_actual_stats=stats,
                interpretation='Known and new site roles share the same held-future 2017 hours. Training-row error is a separate optimistic resubstitution diagnostic. No refitting.')
    write(OUT/'analysis_config.json',config)
    return config


@lru_cache(maxsize=1)
def sample_panel(folder):
    return pd.concat([pd.read_parquet(p) for p in sorted(Path(folder).glob('*.parquet'))],ignore_index=True)


def predict(model,frame):
    parts=[]
    with threadpool_limits(limits=2):
        for i in range(0,len(frame),65536):
            values,_=model.predict(frame.iloc[i:i+65536]);parts.append(values)
    return np.concatenate(parts)


def evaluate_saved(task):
    started=time.perf_counter()
    key=task['key']
    original=read(RUN/'job_results'/(key+'.json'))
    path=RUN/'models'/(key+'.joblib')
    if digest_file(path)!=original['model_sha256']: raise ValueError('Model artifact changed: '+key)
    model=joblib.load(path)
    config=read(RUN/'config.json')
    interval=config['outer_train']
    train=full_training(str(RUN),task['outer'],interval['start'],interval['end_exclusive'],100000,config['search']['seed'])
    assert len(train)==100000 and task['outer'] not in set(train.site_id)
    np.testing.assert_allclose(model.model_.mean_,np.log1p(train.y.to_numpy()).mean(),rtol=0,atol=1e-12)
    panel=sample_panel(read(OUT/'analysis_config.json')['sample_folder'])
    test_predictions=predict(model,panel)
    training_predictions=predict(model,train)
    rows=[]
    label=task['label']
    for frame,values,training in [(panel,test_predictions,False),(train,training_predictions,True)]:
        for site,positions in frame.groupby('site_id',sort=True).indices.items():
            f=frame.iloc[positions]
            role='training_2016' if training else ('new_2017' if site==task['outer'] else 'known_2017')
            if role=='known_2017': assert site in set(train.site_id)
            rows.append(dict(model_outer=task['outer'],site_id=site,method=label,role=role,
                             **plain_metrics(f,values[positions])))
    # Confirm all newly evaluated unseen sample rows reproduce the original saved predictions.
    mask=(panel.site_id==task['outer']).to_numpy()
    probe=panel.loc[mask,['building_id','timestamp','y']].copy()
    probe['fresh_prediction']=test_predictions[mask]
    saved=pd.read_parquet(RUN/'predictions'/(key+'.parquet'))
    matched=probe.merge(saved,on=['building_id','timestamp'],validate='one_to_one',suffixes=('_new','_saved'))
    assert len(matched)==mask.sum()
    np.testing.assert_array_equal(matched.y_new,matched.y_saved)
    np.testing.assert_allclose(matched.fresh_prediction,matched.prediction,rtol=0,atol=1e-10)
    if label=='lightgbm':
        source_mean=float(train.y.mean())
        for frame,training in [(panel,False),(train,True)]:
            for site,positions in frame.groupby('site_id',sort=True).indices.items():
                f=frame.iloc[positions]
                role='training_2016' if training else ('new_2017' if site==task['outer'] else 'known_2017')
                rows.append(dict(model_outer=task['outer'],site_id=site,method='source_mean_reference',role=role,
                                 **plain_metrics(f,np.full(len(f),source_mean))))
    result=dict(key=key,model_sha256=original['model_sha256'],seconds=time.perf_counter()-started,rows=rows,
                replay_sample_rows=len(probe),max_replay_difference=float(np.max(abs(matched.fresh_prediction-matched.prediction))),
                training_rows=100000,refitted=False)
    write(OUT/'jobs'/(key+'.json'),result)
    return result


def full_unseen_summary(config):
    stats={r['site_id']:r for r in config['full_actual_stats']}
    original=pd.read_csv(REPORT/'by_site_seed.csv')
    rows=[]
    for r in original.to_dict('records'):
        actual=stats[r['site_id']]
        record=dict(site_id=r['site_id'],method=r['method'],rows=r['rows'],actual_sum=actual['actual_sum'],
                    absolute_error_sum=r['pooled_mae_kwh']*r['rows'],
                    squared_error_sum=r['pooled_rmse_kwh']**2*r['rows'],predicted_sum=None)
        record.update(mae_kwh=r['pooled_mae_kwh'],rmse_kwh=r['pooled_rmse_kwh'],
                      wape_pct=100*record['absolute_error_sum']/record['actual_sum'],mean_actual_kwh=actual['mean_actual_kwh'])
        rows.append(record)
    by_site=pd.DataFrame(rows)
    by_site.to_csv(OUT/'full_unseen_by_site.csv',index=False)
    summaries=[]
    for method,g in by_site.groupby('method'):
        n=g.rows.sum();actual=g.actual_sum.sum();absolute=g.absolute_error_sum.sum()
        summaries.append(dict(method=method,mae_kwh=float(absolute/n),rmse_kwh=float(np.sqrt(g.squared_error_sum.sum()/n)),
                              wape_pct=float(100*absolute/actual),mean_actual_kwh=float(actual/n),rows=int(n),
                              macro_site_wape_pct=float(g.wape_pct.mean())))
    pd.DataFrame(summaries).to_csv(OUT/'full_unseen_summary.csv',index=False)
    return summaries


def aggregate_rows(details):
    raw=['rows','actual_sum','absolute_error_sum','squared_error_sum','predicted_sum']
    # Each known site is evaluated by 11 separately trained models; average errors,
    # not predictions. These are not an ensemble or 132 independent domains.
    by_site=details.groupby(['method','site_id','role'],observed=True)[raw].mean().reset_index()
    enriched=[dict(r,**with_units(r)) for r in by_site.to_dict('records')]
    summary=[]
    for (method,role),g in by_site.groupby(['method','role'],observed=True):
        totals={col:float(g[col].sum()) for col in raw}
        summary.append(dict(method=method,role=role,**with_units(totals),equivalent_rows=totals['rows']))
    summary=pd.DataFrame(summary)
    for method,g in summary.groupby('method'):
        matched=g[g.role.isin(['known_2017','new_2017'])]
        np.testing.assert_allclose(matched.mean_actual_kwh,matched.mean_actual_kwh.iloc[0],rtol=1e-12)
        assert matched.equivalent_rows.nunique()==1
    return pd.DataFrame(enriched),summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours-per-building',type=int,default=200)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    config=prepare_samples(args.hours_per_building)
    full=full_unseen_summary(config)
    tasks=read(RUN/'final_protocol.json')['jobs']
    existing={}
    for task in tasks:
        path=OUT/'jobs'/(task['key']+'.json')
        if path.exists():existing[task['key']]=read(path)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future={pool.submit(evaluate_saved,t):t for t in tasks if t['key'] not in existing}
        for f in as_completed(future):
            r=f.result();existing[r['key']]=r
            print(f"EVALUATED {len(existing)}/{len(tasks)} | {r['key']} | {r['seconds']:.1f}s | refitted=False",flush=True)
    details=pd.DataFrame([r for item in existing.values() for r in item['rows']])
    details.to_csv(OUT/'per_model_domain.csv',index=False)
    by_site,summary=aggregate_rows(details)
    by_site.to_csv(OUT/'known_new_by_site.csv',index=False)
    summary.to_csv(OUT/'known_new_summary.csv',index=False)
    payload=dict(config=config,full_unknown=full,full_unknown_sites=json.loads(pd.read_csv(OUT/'full_unseen_by_site.csv').to_json(orient='records')),
                 comparison=json.loads(summary.to_json(orient='records')),
                 comparison_sites=json.loads(by_site.to_json(orient='records')),
                 checks=dict(models_evaluated=len(existing),retrained_models=0,
                             matched_sample_rows=config['sample_rows'],sample_model_replay_checks=len(existing),
                             max_sample_replay_difference=max(r['max_replay_difference'] for r in existing.values())))
    write(OUT/'visual_data.json',payload)
    print(summary.sort_values(['role','wape_pct'])[['method','role','mae_kwh','wape_pct','mean_actual_kwh']].round(3).to_string(index=False),flush=True)
    print('COMPLETED',OUT,flush=True)


if __name__=='__main__':main()
