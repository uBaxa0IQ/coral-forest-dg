"""Frozen exploratory LCL/Ausgrid comparison; source-only selection, no custom DG."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
import msvcrt
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / 'src'))
from vkr_energy.real_transfer import ausgrid_hourly, daily_features, feature_columns, rank_id, balanced_days, normalized_error, complete_blocks
from run_cross_collection_intake import digest, now, write_json

RUN = 'real_transfer_pilot_v1'
CONFIG = dict(run_id=RUN, source_homes=128, target_homes=40, portfolios=[11,29], seeds=[11,29],
              final_days_per_home=32, cv_days_per_home=16, validation_homes=24, maximum_rounds=600,
              threads=4, maximum_estimated_hours=12,
              train_end='2013-03-30T00:00:00Z', test_start='2013-04-01T00:00:00Z', test_end='2013-07-01T00:00:00Z',
              scope='Exploratory meter-and-calendar-only diagnostic; weather and additional collections required before definitive method claims')
CANDIDATES = [dict(id=i, target=t, objective=o, leaves=n) for i,(t,o,n) in enumerate([
    ('day','regression_l1',31), ('day','regression_l1',63), ('direct','regression_l1',63),
    ('week','regression_l1',63), ('day','regression',31), ('direct','regression',63)])]


def offset(frame, candidate):
    return np.zeros(len(frame)) if candidate['target'] == 'direct' else frame[candidate['target'] + '_anchor'].to_numpy()


def fit(train, candidate, seed, rounds, validation=None):
    model = LGBMRegressor(objective=candidate['objective'], n_estimators=rounds, learning_rate=.05,
                         num_leaves=candidate['leaves'], min_child_samples=40, reg_lambda=1., max_bin=128,
                         metric='l1', feature_fraction=.9, bagging_fraction=.9, bagging_freq=1,
                         n_jobs=CONFIG['threads'], deterministic=True, force_col_wise=True, random_state=seed, verbosity=-1)
    y = (train.y.to_numpy() - offset(train,candidate)) / train.scale.to_numpy()
    kw = {}
    if validation is not None:
        vy = (validation.y.to_numpy() - offset(validation,candidate)) / validation.scale.to_numpy()
        kw = dict(eval_set=[(validation[feature_columns()],vy)], eval_metric='l1',
                  callbacks=[early_stopping(40, first_metric_only=True, verbose=False), log_evaluation(0)])
    model.fit(train[feature_columns()], y, **kw)
    return model


def predict(model, frame, candidate):
    result = np.maximum(0, model.predict(frame[feature_columns()]) * frame.scale.to_numpy() + offset(frame,candidate))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite predictions')
    return result


def save_cache(frame, file):
    temporary=file.with_suffix('.partial')
    frame.to_parquet(temporary,index=False)
    temporary.replace(file)


def prepare(run, report, progress):
    panels = W / 'data/real_transfer_pilot_v1'
    panels.mkdir(parents=True, exist_ok=True)
    quality = pd.read_csv(W.parent / 'vkr/results/real_hourly_v1/lcl_quality.csv')
    all_frames, records = [], []
    for home in quality.loc[quality.eligible, 'building_id'].astype(str):
        file = panels / f'lcl_{home}.parquet'
        if not file.exists():
            source = pd.read_parquet(W / 'data/cross_collection_v1/real_hourly_v1/lcl' / f'{home}.parquet')
            frame = daily_features(source, home, 'lcl', 'Europe/London')
            save_cache(frame,file)
        all_frames.append(pd.read_parquet(file))
    progress(phase='prepare_ausgrid')
    with zipfile.ZipFile(W / 'data/ausgrid/ausgrid_mirror.zip') as archive:
        raw = pd.read_csv(archive.open('Solar home 2012-2013.csv'), skiprows=1, keep_default_na=False)
    # Reserve by identifiers before model error evaluation. Never prepare reserved feature caches.
    for home, data in raw.groupby('Customer'):
        is_reserved = int(rank_id(str(home), 'real_transfer_v1:ausgrid'),16) % 5 == 0
        records.append(dict(home=str(home), reserved=is_reserved, channels=','.join(sorted(set(data['Consumption Category'])))))
        if is_reserved:
            continue
        file = panels / f'ausgrid_{home}.parquet'
        if not file.exists():
            hourly = ausgrid_hourly(data)
            frame = daily_features(hourly, str(home), 'ausgrid', 'Australia/Sydney')
            save_cache(frame,file)
        all_frames.append(pd.read_parquet(file))
    pd.DataFrame(records).to_csv(report / 'ausgrid_reservation.csv', index=False)
    full = pd.concat([f for f in all_frames if not f.empty], ignore_index=True)
    summaries = []
    for (collection, home), part in full.groupby(['collection','home']):
        training = complete_blocks(part[part.timestamp < CONFIG['train_end']])
        testing = complete_blocks(part[(part.issue >= CONFIG['test_start']) & (part.timestamp <= CONFIG['test_end'])])
        jan = complete_blocks(part[part.timestamp < '2013-01-31T00:00:00Z'])
        summaries.append(dict(collection=collection,home=home,train_days=training.issue.nunique(),
                              test_days=testing.issue.nunique(),january_days=jan.issue.nunique()))
    availability = pd.DataFrame(summaries)
    availability['eligible'] = (availability.train_days >= 50) & (availability.test_days >= 50) & (availability.january_days >= 16)
    availability.to_csv(report / 'daily_availability.csv', index=False)
    plan = {}
    for collection in ['lcl','ausgrid']:
        homes = availability.loc[availability.collection.eq(collection) & availability.eligible, 'home'].astype(str).tolist()
        homes.sort(key=lambda h: rank_id(h, 'targets:' + collection))
        if len(homes) < CONFIG['source_homes'] + CONFIG['target_homes']:
            raise ValueError(f'Insufficient eligible homes for {collection}: {len(homes)}')
        targets, pool = homes[:CONFIG['target_homes']], homes[CONFIG['target_homes']:]
        plan[collection] = dict(targets=targets, sources={str(p): sorted(pool,key=lambda h:rank_id(h,f'source:{p}:{collection}'))[:CONFIG['source_homes']] for p in CONFIG['portfolios']})
    write_json(report / 'split_plan.json', plan)
    return full, plan


def main():
    run, report = W / 'runs' / RUN, W.parent / 'vkr/results' / RUN
    for directory in [run, report, run/'models', run/'predictions', run/'jobs']:
        directory.mkdir(parents=True,exist_ok=True)
    lock = (run/'coordinator.lock').open('a+b'); lock.seek(0)
    if not lock.read(1): lock.write(b'0'); lock.flush()
    lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    def progress(**kw):
        write_json(report/'status.json',dict(state='running',pid=os.getpid(),updated_at_utc=now(),**kw))
    try:
        progress(phase='freeze')
        paths = [Path(__file__),W/'src/vkr_energy/real_transfer.py',W/'tools/run_cross_collection_intake.py',W/'uv.lock',
                 W.parent/'vkr/results/real_hourly_v1/lcl_quality.csv',W/'data/ausgrid/ausgrid_mirror.zip']
        paths += sorted((W/'data/cross_collection_v1/real_hourly_v1/lcl').glob('*.parquet'))
        signature = dict(config=CONFIG,candidates=CANDIDATES,hashes={str(p.relative_to(W.parent)):digest(p) for p in paths})
        frozen = run/'frozen.json'
        if frozen.exists() and json.loads(frozen.read_text()) != signature: raise ValueError('Changed inputs/code under same run ID')
        write_json(frozen,signature);write_json(report/'protocol_snapshot.json',signature)
        for path in paths[:3]: shutil.copyfile(path,run/(path.name+'.snapshot'))
        full, plan = prepare(run,report,progress)
        selections, cv_records = {}, []
        first_fit = True
        # Complete every source-only decision before opening any external forecast errors.
        for collection in ['lcl','ausgrid']:
            for portfolio in CONFIG['portfolios']:
                source_ids = plan[collection]['sources'][str(portfolio)]
                validation_ids = source_ids[:CONFIG['validation_homes']]
                training_ids = source_ids[CONFIG['validation_homes']:]
                source = full[full.collection.eq(collection)]
                rows = []
                for candidate in CANDIDATES:
                    for fold, (start,end) in enumerate([('2013-02-01','2013-03-01'),('2013-03-01','2013-03-30')]):
                        key = f'cv_{collection}_{portfolio}_{candidate["id"]}_{fold}'
                        checkpoint = run/'jobs'/f'{key}.json'
                        if checkpoint.exists(): rows.append(json.loads(checkpoint.read_text()));continue
                        train = complete_blocks(source[source.timestamp < pd.Timestamp(start,tz='UTC')-pd.Timedelta(days=1)])
                        train = balanced_days(train,training_ids,CONFIG['cv_days_per_home'],f'{portfolio}:{fold}')
                        valid = complete_blocks(source[source.home.isin(validation_ids) & (source.issue >= pd.Timestamp(start,tz='UTC')) & (source.timestamp < pd.Timestamp(end,tz='UTC'))])
                        if set(valid.home) != set(validation_ids) or train.timestamp.max() >= valid.issue.min():
                            raise ValueError('Invalid inner temporal/household split')
                        started=time.monotonic()
                        model=fit(train,candidate,portfolio,CONFIG['maximum_rounds'],valid)
                        score=normalized_error(valid,predict(model,valid,candidate))
                        elapsed=time.monotonic()-started
                        row=dict(collection=collection,portfolio=portfolio,candidate=candidate['id'],fold=fold,score=score,
                                 rounds=int(model.best_iteration_ or CONFIG['maximum_rounds']),seconds=elapsed,train_rows=len(train))
                        write_json(checkpoint,row); rows.append(row)
                        print(key,round(score,5),f'{elapsed:.1f}s',flush=True)
                        progress(phase='source_selection',job=key)
                        if first_fit:
                            # Approximate larger final fits and apply a 2x scheduling reserve.
                            estimate=elapsed*(48+16*3)*2/3600
                            write_json(report/'runtime_estimate.json',dict(first_fit_seconds=elapsed,upper_planning_hours=estimate,
                                caveat='Single fit estimate, not a duration guarantee', planned_fits=64))
                            first_fit=False
                            if estimate>CONFIG['maximum_estimated_hours']: raise RuntimeError('Estimated budget exceeds limit; reassess before proceeding')
                cv_records.extend(rows)
                means=pd.DataFrame(rows).groupby('candidate').score.mean()
                best=int(means.idxmin()); rounds=int(np.median([r['rounds'] for r in rows if r['candidate']==best]))
                selections[f'{collection}_{portfolio}']=dict(candidate=CANDIDATES[best],rounds=rounds)
        pd.DataFrame(cv_records).to_csv(report/'source_selection.csv',index=False)
        write_json(report/'frozen_selections.json',selections)
        outcomes=[]
        for destination, external in [('lcl','ausgrid'),('ausgrid','lcl')]:
            targets=complete_blocks(full[full.collection.eq(destination) & full.home.isin(plan[destination]['targets']) &
                         (full.issue>=CONFIG['test_start']) & (full.timestamp<=CONFIG['test_end'])]).copy()
            for portfolio in CONFIG['portfolios']:
                selected=selections[f'{external}_{portfolio}']
                for seed in CONFIG['seeds']:
                    for mode, collection in [('unseen',external),('known',destination)]:
                        key=f'final_{destination}_{portfolio}_{seed}_{mode}'
                        checkpoint=run/'jobs'/f'{key}.json'
                        if checkpoint.exists(): outcomes.extend(json.loads(checkpoint.read_text()));continue
                        ids=plan[collection]['sources'][str(portfolio)]
                        train=complete_blocks(full[full.collection.eq(collection) & (full.timestamp<CONFIG['train_end'])])
                        train=balanced_days(train,ids,CONFIG['final_days_per_home'],f'final:{portfolio}')
                        if train.timestamp.max()>=targets.issue.min():raise ValueError('Future training data')
                        model=fit(train,selected['candidate'],seed,selected['rounds'])
                        prediction=predict(model,targets,selected['candidate'])
                        joblib.dump(model,run/'models'/f'{key}.joblib')
                        probe=targets[feature_columns()].iloc[:128]
                        np.testing.assert_allclose(model.predict(probe),joblib.load(run/'models'/f'{key}.joblib').predict(probe),rtol=0,atol=0)
                        saved=targets[['home','issue','timestamp','y','scale','day_anchor','week_anchor']].copy()
                        saved['prediction']=prediction;saved.to_parquet(run/'predictions'/f'{key}.parquet',index=False)
                        metrics=[]
                        for method,pred in [('lightgbm',prediction),('day',targets.day_anchor.to_numpy()),('week',targets.week_anchor.to_numpy()),
                                            ('day_week',.5*(targets.day_anchor+targets.week_anchor).to_numpy())]:
                            error=np.abs(targets.y.to_numpy()-pred)
                            metrics.append(dict(destination=destination,portfolio=portfolio,seed=seed,mode=mode,method=method,
                                mae=float(error.mean()),wape=float(error.sum()/targets.y.sum()),macro_scaled_mae=normalized_error(targets,pred),
                                train_rows=len(train),train_homes=len(ids),test_rows=len(targets),test_homes=targets.home.nunique()))
                        write_json(checkpoint,metrics);outcomes.extend(metrics)
                        print(key,'complete',flush=True);progress(phase='external_evaluation',job=key)
        summary=pd.DataFrame(outcomes)
        final=summary[summary.method.eq('lightgbm')]
        if len(final)!=16 or not final.train_rows.eq(128*32*24).all() or not final.test_homes.eq(40).all():
            raise AssertionError('Final job count or matched budget mismatch')
        summary.to_csv(report/'summary.csv',index=False)
        write_json(report/'integrity.json',dict(final_jobs=len(final),equal_final_rows=int(final.train_rows.iloc[0]),test_homes_per_collection=int(final.test_homes.iloc[0]),
            source_selection_precedes_external_evaluation=True,model_replay_checked=True,custom_method=False))
        (report/'results_brief.md').write_text('# Реальный межколлекционный пилот\n\nВсе 64 обучения завершены. '
            'Итоги — summary.csv; ошибки seed усредняются, не прогнозы. Это разведочный LightGBM с историей счётчика и календарём. '
            'Known использует другие дома целевой коллекции и параметры внешней модели; это диагностический контроль, не DG-конкурент. '
            'Две коллекции смешивают регион, состав домов, сезон и приборы. Погодные признаки и дополнительные независимые коллекции '
            'нужны до окончательного вывода о собственном методе.\n',encoding='utf-8')
        write_json(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=64))
    except BaseException as error:
        write_json(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(error)));traceback.print_exc();raise
    finally:lock.close()


if __name__=='__main__':main()
