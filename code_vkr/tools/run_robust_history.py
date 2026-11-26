"""Source-only retuning after scale repair; 104 CV + 32 final unique fits."""
from pathlib import Path
import sys
import os
import time
import traceback
import msvcrt
import joblib
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'src'))
from vkr_energy.study.common import read,write,digest,digest_file,now
from vkr_energy.real_transfer import balanced_days,complete_blocks,normalized_error
from vkr_energy.short_history import fit,predict,candidates,columns
from vkr_energy.robust_history import source_floor,transform,comparisons

RUN='robust_history_v1'
OLD=W/'runs/short_history_v2'
OLD_REPORT=W.parent/'vkr/results/short_history_v2'
CONFIG=dict(run_id=RUN,hours=[24,168],portfolios=[11,29],seeds=[11,29],threads=4,
    cv_days=16,final_days=32,validation_homes=24,maximum_rounds=600,
    floor_quantile=.01,minimum_floor_kwh=1e-4,planned_cv_fits=104,planned_final_fits=32,
    train_end='2013-03-30T00:00:00Z',test_start='2013-04-01T00:00:00Z',test_end='2013-07-01T00:00:00Z',
    scope='Exploratory ordinary baseline retuning after scale repair; all targets previously inspected; no novel method')


def sample_hash(frame):
    return digest(frame[['home','issue','timestamp']].astype(str).values.tolist())


def homes(plan,c):
    s=plan[c];return sorted(set(s['targets']).union(*map(set,s['sources'].values())))


def load(plan,h,c):
    return pd.concat([pd.read_parquet(W/f'data/short_history_v2/h{h}/{c}_{home}.parquet')
        for home in homes(plan,c)],ignore_index=True)


def selection_key(h,c,p):return f'h{h}_{c}_{p}'


def main():
    run,report=W/'runs'/RUN,W.parent/'vkr/results'/RUN
    for path in [run,report,run/'jobs',run/'models',run/'predictions',run/'statistics']:
        path.mkdir(parents=True,exist_ok=True)
    lock=(run/'coordinator.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    def progress(**kw):write(report/'status.json',dict(state='running',pid=os.getpid(),updated_at_utc=now(),**kw))
    try:
        progress(phase='freeze')
        plan_path=W.parent/'vkr/results/real_transfer_pilot_v1/split_plan.json'
        plan=read(plan_path)
        paths=[Path(__file__),W/'uv.lock',plan_path,W.parent/'vkr/robust_history_protocol.md',OLD/'frozen.json',OLD/'prepared.json']
        paths+=sorted((W/'src/vkr_energy').rglob('*.py'))
        prepared={str(Path(item['path'])):item['sha256'] for item in read(OLD/'prepared.json')['files']}
        for c in ['lcl','ausgrid']:
            s=plan[c]
            if any(set(s['targets'])&set(ids) for ids in s['sources'].values()):raise ValueError('Target/source membership overlap')
            for h in CONFIG['hours']:
                for home in homes(plan,c):
                    path=W/f'data/short_history_v2/h{h}/{c}_{home}.parquet'
                    if digest_file(path)!=prepared[str(path.relative_to(W.parent))]:raise ValueError('Original cache changed')
                    paths.append(path)
        paths+=sorted((OLD/'jobs').glob('cv_h24_*.json'))+sorted((OLD/'jobs').glob('cv_h168_*.json'))
        paths+=sorted((OLD/'jobs').glob('final_h24_*.json'))+sorted((OLD/'jobs').glob('final_h168_*.json'))
        paths+=sorted((OLD/'predictions').glob('final_h24_*.parquet'))+sorted((OLD/'predictions').glob('final_h168_*.parquet'))
        signature=dict(config=CONFIG,candidates={str(h):candidates(h) for h in CONFIG['hours']},
            hashes={str(p.relative_to(W.parent)):digest_file(p) for p in paths})
        if (run/'frozen.json').exists() and read(run/'frozen.json')!=signature:raise ValueError('Changed frozen code/inputs')
        write(run/'frozen.json',signature);write(report/'protocol_snapshot.json',signature)
        for path in paths:
            if path.suffix in ['.py','.md']:
                snapshot=run/'snapshot'/path.relative_to(W.parent)
                snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(path.read_bytes())
        selections,cv_records,floors,registry={},{},{},{}
        # Preflight every CV/final sample before the first fit. Persist only small receipts.
        progress(phase='preflight')
        for h in CONFIG['hours']:
            for c in ['lcl','ausgrid']:
                full=load(plan,h,c)
                for p in CONFIG['portfolios']:
                    ids=plan[c]['sources'][str(p)]
                    final=balanced_days(complete_blocks(full[full.timestamp<CONFIG['train_end']]),ids,32,f'final:{p}')
                    fingerprint=sample_hash(final)
                    other='ausgrid' if c=='lcl' else 'lcl'
                    original=read(OLD/'jobs'/f'final_h{h}_{other}_{p}_11_unseen.json')
                    if fingerprint!=original['train_hash']:raise ValueError('Final sample changed')
                    key=selection_key(h,c,p)
                    floors[key]=source_floor(final,h)
                    registry[key]=dict(final_rows=len(final),train_hash=fingerprint,final_floor=floors[key],folds=[])
                    for fold,(start,end) in enumerate([('2013-02-01','2013-03-01'),('2013-03-01','2013-03-30')]):
                        train=complete_blocks(full[full.timestamp<pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)])
                        train=balanced_days(train,ids[24:],16,f'{p}:{fold}')
                        valid=complete_blocks(full[full.home.isin(ids[:24])&(full.issue>=pd.Timestamp(start,tz='UTC'))&(full.timestamp<pd.Timestamp(end,tz='UTC'))])
                        if len(train)!=39936 or set(valid.home)!=set(ids[:24]) or train.timestamp.max()>=valid.issue.min():raise ValueError('Invalid CV budget/time/domain split')
                        prior=read(OLD/'jobs'/f'cv_h{h}_{c}_{p}_c0_f{fold}.json')
                        if sample_hash(train)!=prior['train_hash'] or sample_hash(valid)!=prior['valid_hash']:raise ValueError('CV sample changed')
                        registry[key]['folds'].append(dict(train_hash=sample_hash(train),valid_hash=sample_hash(valid),
                            train_rows=len(train),valid_rows=len(valid),floor=source_floor(train,h)))
                del full
        write(report/'preflight.json',dict(passed=True,samples=registry))
        write(report/'frozen_final_floors.json',floors)
        print('All 16 CV splits and 8 final source pools checked before fitting',flush=True)
        for h in CONFIG['hours']:
            for c in ['lcl','ausgrid']:
                full=load(plan,h,c)
                for p in CONFIG['portfolios']:
                    ids=plan[c]['sources'][str(p)];key=selection_key(h,c,p);rows=[]
                    for fold,(start,end) in enumerate([('2013-02-01','2013-03-01'),('2013-03-01','2013-03-30')]):
                        train=balanced_days(complete_blocks(full[full.timestamp<pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)]),ids[24:],16,f'{p}:{fold}')
                        valid=complete_blocks(full[full.home.isin(ids[:24])&(full.issue>=pd.Timestamp(start,tz='UTC'))&(full.timestamp<pd.Timestamp(end,tz='UTC'))])
                        floor=registry[key]['folds'][fold]['floor']
                        train=transform(train,h,floor);valid=transform(valid,h,floor)
                        for spec in candidates(h):
                            job=f'cv_{key}_c{spec["id"]}_f{fold}';checkpoint=run/'jobs'/f'{job}.json'
                            task=dict(hours=h,collection=c,portfolio=p,fold=fold,spec=spec,floor=floor)
                            if checkpoint.exists():
                                receipt=read(checkpoint)
                                if receipt['task']!=task:raise ValueError('CV checkpoint mismatch')
                            else:
                                progress(phase='source_selection',job=job,completed=len(cv_records),total=104)
                                started=time.monotonic()
                                model=fit(train,h,spec,p,600,valid,4)
                                pred=predict(model,valid,h,spec)
                                receipt=dict(task=task,score=normalized_error(valid,pred),
                                    wape=float(np.abs(valid.y.to_numpy()-pred).sum()/valid.y.sum()),
                                    rounds=int(model.best_iteration_ or 600),seconds=time.monotonic()-started)
                                write(checkpoint,receipt);print(job,f'{receipt["seconds"]:.1f}s',flush=True)
                            rows.append(receipt);cv_records[job]=receipt
                    ranking=[]
                    for spec in candidates(h):
                        subset=[r for r in rows if r['task']['spec']['id']==spec['id']]
                        ranking.append((np.mean([r['score'] for r in subset]),spec['id'],spec,max(1,int(np.median([r['rounds'] for r in subset])))))
                    score,_,spec,rounds=min(ranking,key=lambda a:a[:2])
                    selections[key]=dict(candidate=spec,rounds=rounds,source_cv_score=float(score))
                del full
        if len(cv_records)!=104:raise ValueError('Source selection incomplete')
        write(report/'frozen_selections.json',selections);write(report/'source_selection.json',cv_records)
        # All eight source selections fixed before final fitting/evaluation.
        jobs=[]
        for h in CONFIG['hours']:
            for c in ['lcl','ausgrid']:
                full=load(plan,h,c);other='ausgrid' if c=='lcl' else 'lcl'
                for p in CONFIG['portfolios']:
                    ids=plan[c]['sources'][str(p)]
                    original=balanced_days(complete_blocks(full[full.timestamp<CONFIG['train_end']]),ids,32,f'final:{p}')
                    for seed in CONFIG['seeds']:
                        for policy,origin in [('own',c),('shared',other)]:
                            job=f'fit_h{h}_{c}_{p}_{seed}_{policy}';checkpoint=run/'jobs'/f'{job}.json'
                            selected=selections[selection_key(h,origin,p)];floor=floors[selection_key(h,origin,p)]
                            task=dict(hours=h,collection=c,portfolio=p,seed=seed,policy=policy,selection=selected,floor=floor)
                            if checkpoint.exists():
                                receipt=read(checkpoint)
                                if receipt['task']!=task or digest_file(run/'models'/f'{job}.joblib')!=receipt['model_sha256']:raise ValueError('Model checkpoint changed')
                            else:
                                progress(phase='final_fit',job=job,completed=len(jobs),total=32)
                                train=transform(original,h,floor)
                                model=fit(train,h,selected['candidate'],seed,selected['rounds'],threads=4)
                                joblib.dump(model,run/'models'/f'{job}.joblib')
                                np.testing.assert_array_equal(predict(model,train.iloc[:128],h,selected['candidate']),
                                    predict(joblib.load(run/'models'/f'{job}.joblib'),train.iloc[:128],h,selected['candidate']))
                                trees=model.booster_.trees_to_dataframe()
                                receipt=dict(task=task,model_sha256=digest_file(run/'models'/f'{job}.joblib'),
                                    max_abs_leaf=float(trees.loc[trees.split_feature.isna(),'value'].abs().max()),
                                    train_rows=len(train),train_hash=sample_hash(train))
                                write(checkpoint,receipt);print(job,'complete',flush=True)
                            jobs.append(job)
                del full
        if len(jobs)!=32:raise ValueError('Incomplete final fitting')
        outcomes=[]
        for h in CONFIG['hours']:
            for dest in ['lcl','ausgrid']:
                target=load(plan,h,dest);other='ausgrid' if dest=='lcl' else 'lcl'
                target=complete_blocks(target[target.home.isin(plan[dest]['targets'])&(target.issue>=CONFIG['test_start'])&(target.timestamp<=CONFIG['test_end'])]).reset_index(drop=True)
                for p in CONFIG['portfolios']:
                    for seed in CONFIG['seeds']:
                        for mode,source,policy,origin in [('unseen',other,'own',other),('known_own',dest,'own',dest),('known_shared',dest,'shared',other)]:
                            key=f'final_h{h}_{dest}_{p}_{seed}_{mode}'
                            old=pd.read_parquet(OLD/'predictions'/f'{key}.parquet')
                            pd.testing.assert_frame_equal(target[['home','issue','timestamp','y']],old[['home','issue','timestamp','y']])
                            frame=transform(target,h,floors[selection_key(h,origin,p)])
                            model=joblib.load(run/'models'/f'fit_h{h}_{source}_{p}_{seed}_{policy}.joblib')
                            pred=predict(model,frame,h,selections[selection_key(h,origin,p)]['candidate'])
                            error=np.abs(frame.y.to_numpy()-pred)
                            saved=frame[['home','issue','timestamp','y','scale','day_anchor','profile_anchor','scale_floored']].copy()
                            saved['prediction']=pred
                            saved.to_parquet(run/'predictions'/f'{key}.parquet',index=False)
                            stats=pd.DataFrame(dict(home=frame.home.to_numpy(),n=1,sum_y=frame.y.to_numpy(),sum_abs=error)).groupby('home').sum().reset_index()
                            stats['wape']=stats.sum_abs/stats.sum_y.where(stats.sum_y>0)
                            stats.to_csv(run/'statistics'/f'{key}.csv',index=False)
                            row=dict(hours=h,destination=dest,portfolio=p,seed=seed,mode=mode,
                                wape=float(error.sum()/frame.y.sum()),mae=float(error.mean()),macro_scaled_mae=normalized_error(frame,pred),
                                train_rows=98304,test_rows=len(frame),test_homes=frame.home.nunique(),
                                max_prediction=float(pred.max()),floored_rows=int(frame.scale_floored.sum()))
                            np.testing.assert_allclose(stats.sum_abs.sum()/stats.sum_y.sum(),row['wape'],rtol=0,atol=1e-12)
                            outcomes.append(row)
                            write(run/'jobs'/f'eval_{key}.json',dict(metrics=row,prediction_sha256=digest_file(run/'predictions'/f'{key}.parquet'),
                                statistics_sha256=digest_file(run/'statistics'/f'{key}.csv')))
                            progress(phase='evaluation',job=key,completed=len(outcomes),total=48)
                del target
        summary=pd.DataFrame(outcomes)
        if len(summary)!=48 or not summary.test_homes.eq(40).all():raise ValueError('Final evaluation count/population mismatch')
        summary.to_csv(report/'summary.csv',index=False)
        comparison=pd.DataFrame(comparisons(summary));comparison.to_csv(report/'comparison.csv',index=False)
        aggregate=[]
        for (dest,control,h),group in comparison.groupby(['destination','control','hours']):
            a,b=group.unseen_wape.mean(),group.control_wape.mean()
            aggregate.append(dict(destination=dest,control=control,hours=int(h),unseen_wape=a,control_wape=b,
                gap_pp=100*(a-b),relative_pct=100*(a/b-1),positive_repetitions=int(group.gap_pp.gt(0).sum()),
                interaction_pp=float(group.interaction_pp.mean())))
        aggregate=pd.DataFrame(aggregate);aggregate.to_csv(report/'comparison_mean.csv',index=False)
        signals=[]
        for dest in ['lcl','ausgrid']:
            subset=aggregate[aggregate.destination.eq(dest)&aggregate.hours.eq(24)]
            passes=bool(((subset.gap_pp>=1)&(subset.relative_pct>=10)&subset.positive_repetitions.eq(4)&(subset.interaction_pp>1e-9)).all())
            signals.append(dict(destination=dest,passes_original_development_gate=passes))
        write(report/'development_gate.json',dict(comparisons=signals,caveat='Exploratory operational rule; overlapping portfolios are not independent domains'))
        lines=['# Повторный подбор обычного бустинга с устойчивой нормировкой','',
            'Завершены 104 CV и 32 итоговых обучения, 48 оценок. Нормировка каждого CV-разбиения определялась только по его обучающим домам/суткам; '
            'гиперпараметры выбраны до новых внешних оценок. Все внешние дома уже исследовались ранее, это разработочное сравнение.','']
        for _,r in aggregate.iterrows():
            lines.append(f'- {r.destination}, {r.control}, {int(r.hours)} ч: WAPE {100*r.control_wape:.3f}% → {100*r.unseen_wape:.3f}%; '
                f'разрыв {r.gap_pp:+.3f} п.п. ({r.relative_pct:+.2f}%); положительный знак {int(r.positive_repetitions)}/4; '
                f'взаимодействие с короткой историей {r.interaction_pp:+.3f} п.п.')
        lines+=['','Исходный рабочий критерий для 24ч (обе политики known): '+str(signals),
            '', 'Это meter/calendar-сценарий с моделируемым подключением и общим отбором по полной недельной истории. '
            'Погода, дополнительные независимые домены и научная новизна здесь не подтверждаются. '
            'Новые окна, квантиль нормировки и наборы данных автоматически не перебираются; собственный метод не запускается.']
        (report/'results_brief.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        write(report/'integrity.json',dict(cv_fits=104,final_fits=32,evaluations=48,matched_old_sample_keys=True,
            cv_floor_fit_on_training_only=True,source_selection_before_external_evaluation=True,model_reload_checked=True,
            per_home_metrics_reconciled=True,custom_method=False))
        write(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=136))
    except BaseException as e:
        write(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(e)))
        traceback.print_exc();raise
    finally:lock.close()


if __name__=='__main__':main()
