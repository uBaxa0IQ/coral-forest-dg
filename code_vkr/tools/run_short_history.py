"""Factorial real-collection pilot: context length versus source-domain access."""
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile
import msvcrt
import joblib
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'src'))
from vkr_energy.study.common import read,write,digest,digest_file,now
from vkr_energy.real_transfer import ausgrid_hourly,balanced_days,complete_blocks,normalized_error,feature_columns
from vkr_energy.profile_transfer import add_profile,columns as old_columns
from vkr_energy.short_history import HOURS,columns,build,candidates,fit,predict,factorial_summary

RUN='short_history_v2'
OLD_REPORT=W.parent/'vkr/results/real_transfer_pilot_v1'
CACHE=W/'data'/RUN
CONFIG=dict(run_id=RUN,hours=HOURS,portfolios=[11,29],seeds=[11,29],source_homes=128,target_homes=40,
    final_days=32,cv_days=16,validation_homes=24,maximum_rounds=600,threads=4,
    train_end='2013-03-30T00:00:00Z',test_start='2013-04-01T00:00:00Z',test_end='2013-07-01T00:00:00Z',
    runtime_policy='informational_only',scale_policy='mean_above_1e-4_else_fixed_1_kwh',
    scope='Exploratory simulated service onboarding on real measurements; not a paper replication')


def homes(plan,collection):
    split=plan[collection]
    return sorted(set(split['targets']).union(*map(set,split['sources'].values())))


def keys(frame):
    return digest(frame[['home','issue','timestamp']].astype(str).values.tolist())


def atomic_parquet(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix('.partial');frame.to_parquet(partial,index=False);partial.replace(path)


def prepare(plan,run,report,progress):
    saved=run/'prepared.json'
    preparation_signature=digest(dict(config=CONFIG,plan=plan,
        builder_sha256=digest_file(W/'src/vkr_energy/short_history.py'),runner_sha256=digest_file(__file__)))
    if saved.exists():
        manifest=read(saved)
        if manifest.get('preparation_signature')!=preparation_signature:raise ValueError('Prepared code/config changed')
        for item in manifest['files']:
            if digest_file(W.parent/item['path'])!=item['sha256']:raise ValueError('Prepared cache changed')
        return manifest
    with zipfile.ZipFile(W/'data/ausgrid/ausgrid_mirror.zip') as archive:
        raw=pd.read_csv(archive.open('Solar home 2012-2013.csv'),skiprows=1,keep_default_na=False)
    customer_ids=raw.Customer.astype(str)
    files,coverage=[],[]
    for collection in ['lcl','ausgrid']:
        zone='Europe/London' if collection=='lcl' else 'Australia/Sydney'
        for home in homes(plan,collection):
            ref=pd.read_parquet(W/'data/real_transfer_pilot_v1'/f'{collection}_{home}.parquet')
            if not ref.home.eq(home).all() or not ref.collection.eq(collection).all():raise ValueError('Reference identifiers changed')
            panel=(pd.read_parquet(W/'data/cross_collection_v1/real_hourly_v1/lcl'/f'{home}.parquet')
                if collection=='lcl' else ausgrid_hourly(raw[customer_ids.eq(home)]))
            frames={h:build(panel,ref,h,zone) for h in HOURS}
            common=set.intersection(*(set(f.issue.unique()) for f in frames.values()))
            # The 168h condition must reproduce the previous strong feature representation.
            old=add_profile(ref[ref.issue.isin(common)].reset_index(drop=True))
            frame=frames[168][frames[168].issue.isin(common)].reset_index(drop=True)
            np.testing.assert_allclose(frame[old_columns('lightgbm_profile')],old[old_columns('lightgbm_profile')],rtol=0,atol=0)
            np.testing.assert_allclose(frame.scale,old.scale,rtol=0,atol=0)
            fingerprint=None
            for h,f in frames.items():
                f=f[f.issue.isin(common)].reset_index(drop=True)
                current=keys(f)
                if fingerprint is not None and fingerprint!=current:raise ValueError('History cohorts differ')
                fingerprint=current
                pd.testing.assert_series_equal(f.y,old.y,check_names=False)
                path=CACHE/f'h{h}'/f'{collection}_{home}.parquet'
                atomic_parquet(f,path)
                files.append(dict(path=str(path.relative_to(W.parent)),sha256=digest_file(path)))
            base=frames[168][frames[168].issue.isin(common)]
            train=complete_blocks(base[base.timestamp<CONFIG['train_end']])
            test=complete_blocks(base[(base.issue>=CONFIG['test_start'])&(base.timestamp<=CONFIG['test_end'])])
            coverage.append(dict(collection=collection,home=home,original_days=ref.issue.nunique(),
                common_days=len(common),removed_days=ref.issue.nunique()-len(common),train_days=train.issue.nunique(),test_days=test.issue.nunique(),
                **{f'fallback_days_h{h}':int(frames[h].groupby('issue').scale_fallback.first().sum()) for h in HOURS}))
        progress(phase='preparation',collection=collection,homes_prepared=len(coverage))
    pd.DataFrame(coverage).to_csv(report/'coverage.csv',index=False)
    manifest=dict(files=files,common_cohort=True,old_168_features_exact=True,coverage=coverage,
        preparation_signature=preparation_signature)
    write(saved,manifest);write(report/'prepared.json',manifest)
    return manifest


def load(plan,hours):
    return pd.concat([pd.read_parquet(CACHE/f'h{hours}'/f'{c}_{home}.parquet')
        for c in ['lcl','ausgrid'] for home in homes(plan,c)],ignore_index=True)


def assert_same_sample(registry,name,frame):
    fingerprint=keys(frame)
    if name in registry and registry[name]!=fingerprint:raise ValueError('Samples changed across histories/policies')
    registry[name]=fingerprint
    return fingerprint


def validate_day_budget(frame,ids,days,label):
    counts=frame.groupby('home').issue.nunique().reindex(ids,fill_value=0)
    insufficient=counts[counts<days]
    if not insufficient.empty:
        raise ValueError(f'Preflight {label}: need {days} days per home, insufficient: {insufficient.to_dict()}')


def validate_all_splits(plan,report):
    """Check every real sampling budget/cohort before any CV fit is allowed."""
    registry={}
    records=[]
    for h in HOURS:
        paths=[CACHE/f'h{h}'/f'{c}_{home}.parquet' for c in ['lcl','ausgrid'] for home in homes(plan,c)]
        full=pd.concat([pd.read_parquet(p,columns=['home','collection','issue','timestamp','y']) for p in paths],ignore_index=True)
        for collection in ['lcl','ausgrid']:
            source=full[full.collection.eq(collection)]
            target=complete_blocks(source[source.home.isin(plan[collection]['targets'])&
                (source.issue>=CONFIG['test_start'])&(source.timestamp<=CONFIG['test_end'])])
            if set(target.home)!=set(plan[collection]['targets']):raise ValueError('Preflight lost target homes')
            assert_same_sample(registry,f'target_{collection}',target)
            for portfolio in CONFIG['portfolios']:
                ids=plan[collection]['sources'][str(portfolio)]
                final=complete_blocks(source[source.timestamp<CONFIG['train_end']])
                validate_day_budget(final,ids,CONFIG['final_days'],f'h{h}/{collection}/{portfolio}/final')
                sampled=balanced_days(final,ids,CONFIG['final_days'],f'final:{portfolio}')
                assert_same_sample(registry,f'final_{collection}_{portfolio}',sampled)
                for fold,(start,end) in enumerate([('2013-02-01','2013-03-01'),('2013-03-01','2013-03-30')]):
                    train=complete_blocks(source[source.timestamp<pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)])
                    validate_day_budget(train,ids[24:],CONFIG['cv_days'],f'h{h}/{collection}/{portfolio}/fold{fold}')
                    sampled=balanced_days(train,ids[24:],CONFIG['cv_days'],f'{portfolio}:{fold}')
                    valid=complete_blocks(source[source.home.isin(ids[:24])&(source.issue>=pd.Timestamp(start,tz='UTC'))&(source.timestamp<pd.Timestamp(end,tz='UTC'))])
                    if set(valid.home)!=set(ids[:24]) or sampled.timestamp.max()>=valid.issue.min():raise ValueError('Preflight invalid validation split')
                    assert_same_sample(registry,f'cvtrain_{collection}_{portfolio}_{fold}',sampled)
                    assert_same_sample(registry,f'cvvalid_{collection}_{portfolio}_{fold}',valid)
                    records.append(dict(hours=h,collection=collection,portfolio=portfolio,fold=fold,training_rows=len(sampled),validation_rows=len(valid)))
    write(report/'split_preflight.json',dict(passed=True,checked_cv_splits=len(records),checked_final_pools=12,
        same_samples_across_contexts=True,records=records))
    print('Preflight passed: all 24 CV splits and 12 final pools; same samples across histories',flush=True)


def main():
    run,report=W/'runs'/RUN,W.parent/'vkr/results'/RUN
    for path in [run,report,run/'jobs',run/'models',run/'predictions',run/'statistics']:path.mkdir(parents=True,exist_ok=True)
    lock=(run/'coordinator.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    def progress(**kw):write(report/'status.json',dict(state='running',pid=os.getpid(),updated_at_utc=now(),**kw))
    try:
        progress(phase='freeze')
        plan=read(OLD_REPORT/'split_plan.json')
        for c,s in plan.items():
            if any(set(s['targets'])&set(ids) for ids in s['sources'].values()):raise ValueError('Target/source home overlap')
        paths=[Path(__file__),W/'uv.lock',OLD_REPORT/'split_plan.json',W/'data/ausgrid/ausgrid_mirror.zip',
            W.parent/'vkr/short_history_protocol.md',W.parent/'vkr/short_history_literature.md',W.parent/'vkr/short_history_v2_repair.md']
        paths+=sorted((W/'src/vkr_energy').rglob('*.py'))
        for c in ['lcl','ausgrid']:
            for home in homes(plan,c):
                paths.append(W/'data/real_transfer_pilot_v1'/f'{c}_{home}.parquet')
                if c=='lcl':paths.append(W/'data/cross_collection_v1/real_hourly_v1/lcl'/f'{home}.parquet')
        signature=dict(config=CONFIG,candidates={h:candidates(h) for h in HOURS},
            hashes={str(p.relative_to(W.parent)):digest_file(p) for p in paths})
        # JSON stringifies numeric object keys; normalize before checking a resumed signature.
        signature['candidates']={str(h):candidates(h) for h in HOURS}
        if (run/'frozen.json').exists() and read(run/'frozen.json')!=signature:raise ValueError('Changed code/inputs under same run ID')
        write(run/'frozen.json',signature);write(report/'protocol_snapshot.json',signature)
        for path in paths:
            if path.suffix in ['.py','.md']:
                destination=run/'snapshot'/path.relative_to(W.parent)
                destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(path.read_bytes())
        progress(phase='preparation')
        prepare(plan,run,report,progress)
        progress(phase='split_preflight')
        validate_all_splits(plan,report)
        selections,cv_records,sample_keys={},{},{}
        for h in HOURS:
            full=load(plan,h)
            for collection in ['lcl','ausgrid']:
                source=full[full.collection.eq(collection)]
                for portfolio in CONFIG['portfolios']:
                    ids=plan[collection]['sources'][str(portfolio)]
                    valid_ids,train_ids=ids[:24],ids[24:]
                    rows=[]
                    for candidate in candidates(h):
                        for fold,(start,end) in enumerate([('2013-02-01','2013-03-01'),('2013-03-01','2013-03-30')]):
                            key=f'cv_h{h}_{collection}_{portfolio}_c{candidate["id"]}_f{fold}'
                            checkpoint=run/'jobs'/f'{key}.json'
                            train=complete_blocks(source[source.timestamp<pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)])
                            train=balanced_days(train,train_ids,CONFIG['cv_days'],f'{portfolio}:{fold}')
                            valid=complete_blocks(source[source.home.isin(valid_ids)&(source.issue>=pd.Timestamp(start,tz='UTC'))&(source.timestamp<pd.Timestamp(end,tz='UTC'))])
                            if set(valid.home)!=set(valid_ids) or train.timestamp.max()>=valid.issue.min():raise ValueError('Invalid CV split')
                            train_hash=assert_same_sample(sample_keys,f'cvtrain_{collection}_{portfolio}_{fold}',train)
                            valid_hash=assert_same_sample(sample_keys,f'cvvalid_{collection}_{portfolio}_{fold}',valid)
                            if checkpoint.exists():
                                row=read(checkpoint)
                                if row['train_hash']!=train_hash or row['valid_hash']!=valid_hash:raise ValueError('CV sample checkpoint mismatch')
                            else:
                                progress(phase='source_selection',job=key,completed=len(cv_records),total=152)
                                started=time.monotonic()
                                model=fit(train,h,candidate,portfolio,CONFIG['maximum_rounds'],valid,CONFIG['threads'])
                                row=dict(hours=h,collection=collection,portfolio=portfolio,candidate=candidate['id'],fold=fold,
                                    score=normalized_error(valid,predict(model,valid,h,candidate)),rounds=int(model.best_iteration_ or CONFIG['maximum_rounds']),
                                    seconds=time.monotonic()-started,train_hash=train_hash,valid_hash=valid_hash)
                                write(checkpoint,row);print(key,f'{row["seconds"]:.1f}s',flush=True)
                            rows.append(row);cv_records[key]=row
                    means=pd.DataFrame(rows).groupby('candidate').score.mean();best=int(means.idxmin())
                    selections[f'h{h}_{collection}_{portfolio}']=dict(candidate=candidates(h)[best],
                        rounds=max(1,int(np.median([r['rounds'] for r in rows if r['candidate']==best]))))
            del full
        if len(cv_records)!=152:raise ValueError('Incomplete source-only selection')
        write(report/'source_selection.json',cv_records);write(report/'frozen_selections.json',selections)
        outcomes=[]
        for h in HOURS:
            full=load(plan,h)
            for destination,external in [('lcl','ausgrid'),('ausgrid','lcl')]:
                target=complete_blocks(full[full.collection.eq(destination)&full.home.isin(plan[destination]['targets'])&
                    (full.issue>=CONFIG['test_start'])&(full.timestamp<=CONFIG['test_end'])]).copy()
                assert_same_sample(sample_keys,f'test_{destination}',target)
                for portfolio in CONFIG['portfolios']:
                    for seed in CONFIG['seeds']:
                        for mode,collection,selection_source in [('unseen',external,external),('known_shared',destination,external),('known_own',destination,destination)]:
                            selected=selections[f'h{h}_{selection_source}_{portfolio}']
                            key=f'final_h{h}_{destination}_{portfolio}_{seed}_{mode}'
                            checkpoint=run/'jobs'/f'{key}.json'
                            source=complete_blocks(full[full.collection.eq(collection)&(full.timestamp<CONFIG['train_end'])])
                            train=balanced_days(source,plan[collection]['sources'][str(portfolio)],CONFIG['final_days'],f'final:{portfolio}')
                            train_hash=assert_same_sample(sample_keys,f'finaltrain_{collection}_{portfolio}',train)
                            if train.timestamp.max()>=target.issue.min():raise ValueError('Future training data')
                            if checkpoint.exists():
                                saved=read(checkpoint)
                                if saved['train_hash']!=train_hash:raise ValueError('Final sample checkpoint mismatch')
                                for kind,ext in [('models','joblib'),('predictions','parquet'),('statistics','csv')]:
                                    if digest_file(run/kind/f'{key}.{ext}')!=saved['hashes'][kind]:raise ValueError('Final artifact changed')
                                outcomes.append(saved['metrics']);continue
                            progress(phase='final_fit',job=key,completed=len(outcomes),total=72)
                            model=fit(train,h,selected['candidate'],seed,selected['rounds'],threads=CONFIG['threads'])
                            prediction=predict(model,target,h,selected['candidate'])
                            joblib.dump(model,run/'models'/f'{key}.joblib')
                            probe=target.iloc[:128]
                            np.testing.assert_array_equal(predict(model,probe,h,selected['candidate']),
                                predict(joblib.load(run/'models'/f'{key}.joblib'),probe,h,selected['candidate']))
                            saved=target[['home','collection','issue','timestamp','y','scale','scale_fallback','day_anchor','profile_anchor']].copy()
                            saved['prediction']=prediction
                            if h==168:saved['week_anchor']=target.week_anchor.to_numpy()
                            atomic_parquet(saved,run/'predictions'/f'{key}.parquet')
                            error=np.abs(target.y.to_numpy()-prediction)
                            metrics=dict(hours=h,destination=destination,portfolio=portfolio,seed=seed,mode=mode,
                                wape=float(error.sum()/target.y.sum()),mae=float(error.mean()),macro_scaled_mae=normalized_error(target,prediction),
                                train_rows=len(train),train_homes=train.home.nunique(),test_rows=len(target),test_homes=target.home.nunique(),
                                day_wape=float(np.abs(target.y-target.day_anchor).sum()/target.y.sum()),
                                profile_wape=float(np.abs(target.y-target.profile_anchor).sum()/target.y.sum()))
                            metrics['fallback_rows']=int(target.scale_fallback.sum())
                            stats=pd.DataFrame(dict(home=target.home.to_numpy(),n=1,sum_y=target.y.to_numpy(),sum_abs=error))
                            stats=stats.groupby('home',sort=True).sum().reset_index()
                            stats['wape']=stats.sum_abs/stats.sum_y.where(stats.sum_y>0)
                            stats.to_csv(run/'statistics'/f'{key}.csv',index=False)
                            hashes={kind:digest_file(run/kind/f'{key}.{ext}') for kind,ext in [('models','joblib'),('predictions','parquet'),('statistics','csv')]}
                            write(checkpoint,dict(metrics=metrics,train_hash=train_hash,hashes=hashes));outcomes.append(metrics)
                            print(key,'complete',flush=True)
            del full
        summary=pd.DataFrame(outcomes)
        if len(summary)!=72 or not summary.train_rows.eq(98304).all() or not summary.test_homes.eq(40).all():raise ValueError('Final count or budget mismatch')
        summary.to_csv(report/'summary.csv',index=False)
        factorial=factorial_summary(summary);factorial.to_csv(report/'factorial.csv',index=False)
        means=factorial.groupby(['destination','control','hours'])[['gap_pp','history_penalty_unseen_pp','history_penalty_known_pp','interaction_pp']].mean()
        means.to_csv(report/'factorial_mean.csv')
        signals=[]
        for destination in ['lcl','ausgrid']:
            for h in [24,72]:
                for control in ['known_shared','known_own']:
                    f=factorial[(factorial.destination==destination)&(factorial.control==control)&(factorial.hours==h)]
                    comparison=summary[(summary.destination==destination)&(summary.hours==h)]
                    control_mean=float(comparison[comparison['mode'].eq(control)].wape.mean())
                    gap=float(f.gap_pp.mean());relative=gap/control_mean
                    positive=int((f.gap_pp>0).sum());interaction=float(f.interaction_pp.mean())
                    signals.append(dict(destination=destination,hours=h,control=control,gap_pp=gap,relative_pct=relative,
                        positive_repetitions=positive,interaction_pp=interaction,
                        preliminary_signal=bool(gap>=1 and relative>=10 and positive==4 and interaction>1e-9)))
        pd.DataFrame(signals).to_csv(report/'development_signals.csv',index=False)
        write(report/'development_decision.json',dict(
            candidate_settings=[dict(destination=d,hours=h) for d in ['lcl','ausgrid'] for h in [24,72]
                if all(r['preliminary_signal'] for r in signals if r['destination']==d and r['hours']==h)],
            interpretation='Exploratory signal only; both known policies must pass. No method development is automatically launched.'))
        lines=['# Ограниченная история: факторная проверка','',
            'Все 224 обучения завершены: 152 CV и 72 итоговых. Это симуляция подключения к сервису на реальных измерениях, '
            'не подтверждённые даты установки счётчиков и не воспроизведение статьи.','',
            'Положительный gap означает более высокую ошибку внешней модели при той же длине истории. '
            'Положительный interaction означает, что сокращение истории усилило этот разрыв относительно 168 часов.','']
        for (destination,control,h),row in means.iterrows():
            signs=int((factorial[(factorial.destination==destination)&(factorial.control==control)&(factorial.hours==h)].gap_pp>0).sum())
            lines.append(f'- {destination}, {control}, {h} ч: разрыв {row.gap_pp:+.3f} п.п., '
                f'взаимодействие {row.interaction_pp:+.3f} п.п.; положительный разрыв {signs}/4.')
        lines+=['','Основная проверка касается одинакового набора домов/часов; отбор по наличию полной недельной истории '
            'ограничивает обобщение на все новые подключения. Все ранее просмотренные дома остаются разработочными. '
            'Погода и внешняя информация об оборудовании не входят в этот общий meter/calendar-сценарий. '
            'Положительный исход ещё не обосновывает новизну метода; отрицательный публикуется без автоматического подбора новых окон.']
        (report/'results_brief.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        write(report/'integrity.json',dict(cv_fits=152,final_fits=72,old_168_features_exact=True,
            same_train_validation_test_keys_across_contexts=True,source_selection_precedes_final=True,
            model_replay_checked=True,custom_method=False))
        write(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=224))
    except BaseException as error:
        write(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(error)))
        traceback.print_exc();raise
    finally:lock.close()


if __name__=='__main__':main()
