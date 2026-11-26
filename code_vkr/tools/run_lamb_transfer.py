"""Frozen Lamb follow-up: historical replication plus matched source replacements."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import msvcrt
import joblib
import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'src'))
from vkr_energy.data import seed_for
from vkr_energy.study.common import read, write, digest, digest_file, now
from vkr_energy.scenarios.models import ScenarioModel, candidates
from vkr_energy.scenarios.data import balanced_exact
from vkr_energy.diversity.data import split
from vkr_energy.baselines.metrics import score, statistics
from vkr_energy.lamb_transfer import VARIANTS, add_profile, profile_columns, make_cases, sample_matched, final_specs, gate_summary

RUN = 'lamb_transfer_v2'
SOURCE = W/'runs/scenario_survey_v1'
OLD = W/'runs/source_diversity_v1'
CONFIG = dict(run_id=RUN,seed=11,seeds=[11,29],variants=VARIANTS,source_buildings=150,
    historical_final_rows=180000,paired_max_rows_per_building=1200,cv_row_cap=150000,
    maximum_rounds=1000,early_stopping=50,threads=4,runtime_estimate_policy='informational_maximum_rounds',
    train_end='2016-12-31',destinations=['Lamb','Robin','Wolf'],
    inner_windows=[dict(train_end='2016-06-30',start='2016-07-01',end='2016-10-01'),
                   dict(train_end='2016-09-30',start='2016-10-01',end='2016-12-31')],
    gate=dict(minimum_pp=1.,minimum_relative=10.,minimum_positive=5),
    scope='Exploratory ordinary boosting; historical targets already inspected; no novel DG method')


def runtime_estimate(measurements,manifest):
    """Scheduling scenario only: never abort scientific work based on this guess.

    The receipt includes validation and fit overhead; best iteration is not the
    number of iterations actually evaluated before early stopping. Scaling this
    to maximum rounds is deliberately conservative, not a measured ETA.
    """
    if not measurements or not set(measurements).issubset(VARIANTS):
        raise ValueError('Expected timing measurements for registered variants')
    cases=manifest['cases']
    cv_rows=sum(manifest['cv_rows'][f'{c["key"]}:{fold}'] for c in cases for fold in range(2))*len(candidates())
    final_rows=0
    final_fits=0
    for case in cases:
        policies=2 if case['stage']=='paired' and case['condition']!='north_america' else 1
        fits=len(CONFIG['seeds'])*policies
        final_fits+=fits
        final_rows+=fits*manifest['historical_final_rows' if case['stage']=='historical' else 'paired_final_rows']
    fallback=next(v for v in VARIANTS if v in measurements)
    hours,used={},{}
    for variant in VARIANTS:
        measured_variant=variant if variant in measurements else fallback
        receipt=measurements[measured_variant]
        seconds,rounds,rows=[float(receipt[k]) for k in ['seconds','rounds','training_rows']]
        if not all(np.isfinite(v) and v>0 for v in [seconds,rounds,rows]):
            raise ValueError('Invalid timing measurement')
        hours[variant]=seconds/rounds/rows*CONFIG['maximum_rounds']*(cv_rows+final_rows)/3600
        used[variant]=measured_variant
    total=sum(hours.values())
    return dict(policy=CONFIG['runtime_estimate_policy'],limit_enforced=False,
        maximum_rounds_hours_by_variant=hours,maximum_rounds_scenario_hours=total,
        planning_reserve_hours=2*total,measurement_used=used,
        provisional=any(v not in measurements for v in VARIANTS),
        planned_fits=len(VARIANTS)*(len(cases)*len(candidates())*2+final_fits),
        caveat='Informational maximum-round scenario, not an ETA or upper bound. Includes scaled fit/validation overhead; '
               'best iteration understates evaluated iterations. Missing variants provisionally reuse an available timing. '
               'Elapsed time alone does not stop the run.')


def row_hash(frame):
    return digest(frame[['building_id','timestamp']].astype(str).values.tolist())


def source_pool(full,case):
    frame = full[full.building_id.isin(case['buildings'])].reset_index(drop=True)
    if set(frame.building_id)!=set(case['buildings']) or set(frame.site_id)!=set(case['sources']):
        raise ValueError('Source pool membership mismatch')
    return frame


def final_sample(pool,case,seed,budget):
    pool = pool[pool.timestamp<CONFIG['train_end']]
    if case['stage']=='historical':
        result = balanced_exact(pool,CONFIG['historical_final_rows'],seed_for(seed,case['old_key'],'final'))
        expected = CONFIG['historical_final_rows']
    else:
        result = sample_matched(pool,case,budget,seed)
        expected = budget*150
    if len(result)!=expected or set(result.building_id)!=set(case['buildings']):
        raise ValueError('Final sampling budget mismatch')
    return result


def prepare(report,old,original):
    cohort = pd.read_csv(W.parent/'vkr/results/scenario_survey_v1/cohort.csv')
    meta = pd.read_csv(W/'data/bdg2/metadata/metadata.csv')
    zones = meta.groupby('site_id').timezone.first()
    regions = {s:('Europe' if zones[s].startswith('Europe/') else 'North America') for s in old['sites']}
    if any(not zones[s].startswith(('Europe/','US/','America/','Canada/')) for s in old['sites']):
        raise ValueError('Unknown geographic metadata')
    cases = make_cases(cohort,old,regions,CONFIG['seed'])
    parts = []
    all_ids = set().union(*(set(c['buildings']) for c in cases))
    for site in old['sites']:
        frame = pd.read_parquet(SOURCE/f'prepared/h24_pool_{site}.parquet')
        frame = frame[frame.building_id.isin(all_ids)]
        if not frame.empty: parts.append(add_profile(frame))
    full = pd.concat(parts,ignore_index=True)
    if set(full.building_id) & set(old['target_plan']['target_buildings']):
        raise ValueError('Target reached source features')
    budget = CONFIG['paired_max_rows_per_building']
    available = []
    for case in cases:
        pool = source_pool(full,case)
        if case['stage']=='paired':
            for site,ids in case['by_site'].items():
                n = len(pool[pool.site_id.eq(site) & (pool.timestamp<CONFIG['train_end'])])
                budget = min(budget,n//len(ids))
                available.append(dict(case=case['key'],site=site,buildings=len(ids),rows=n))
    if budget<1: raise ValueError('Empty paired budget')
    # Fixed common sites, IDs AND sampled rows must match in every replacement condition.
    shared_hashes = {}
    for case in cases:
        if case['stage']!='paired': continue
        for seed in CONFIG['seeds']:
            sampled = final_sample(source_pool(full,case),case,seed,budget)
            for site in case['shared_sites']:
                key = f'{case["pair"]}:{seed}:{site}'
                fingerprint = row_hash(sampled[sampled.site_id.eq(site)])
                if key in shared_hashes and shared_hashes[key]!=fingerprint:
                    raise ValueError('Shared training rows changed after site replacement')
                shared_hashes[key]=fingerprint
    tests = []
    for site in CONFIG['destinations']:
        frame = pd.read_parquet(SOURCE/f'prepared/h24_test_{site}.parquet')
        frame = frame[frame.building_id.isin(old['target_plan']['targets'][site])]
        fingerprint = digest(frame[['building_id','timestamp','y']].astype(str).values.tolist())
        if fingerprint!=old['target_hashes'][site]: raise ValueError('Historical evaluation keys/targets changed')
        tests.append(add_profile(frame))
    test = pd.concat(tests,ignore_index=True)
    if full.timestamp.max()>=test.issue_time.min(): raise ValueError('Temporal overlap')
    # Select budgets using source availability only. Inner splits still exclude complete sites.
    cv_caps = {}
    for case in cases:
        pool = source_pool(full,case)
        for fold,(inner,window) in enumerate(zip(case['inner_sites'],CONFIG['inner_windows'])):
            train,valid = split(pool,inner,window)
            cv_caps[f'{case["key"]}:{fold}'] = min(CONFIG['cv_row_cap'],len(train))
    for pair in range(3):
        group = [c for c in cases if c['stage']=='paired' and c['pair']==pair]
        for fold in range(2):
            shared_cap = min(cv_caps[f'{c["key"]}:{fold}'] for c in group)
            for case in group: cv_caps[f'{case["key"]}:{fold}']=shared_cap
    manifest = dict(cases=cases,features=original['feature_columns'],profile_features=profile_columns(),
        paired_rows_per_building=budget,paired_final_rows=150*budget,historical_final_rows=180000,
        cv_rows=cv_caps,regions=regions,shared_row_hashes=shared_hashes,
        target_hashes={s:old['target_hashes'][s] for s in CONFIG['destinations']},
        all_target_buildings_excluded=True)
    write(report/'design.json',manifest)
    pd.DataFrame(available).to_csv(report/'paired_availability.csv',index=False)
    print(f'Prepared {len(cases)} cases; CV {min(cv_caps.values())}..{max(cv_caps.values())} rows; paired finals {150*budget}; historical finals 180000',flush=True)
    return full,test,manifest


def main():
    run,report = W/'runs'/RUN,W.parent/'vkr/results'/RUN
    for directory in [run,report,run/'jobs',run/'models',run/'predictions',run/'statistics']:
        directory.mkdir(parents=True,exist_ok=True)
    lock = (run/'coordinator.lock').open('a+b');lock.seek(0)
    if not lock.read(1): lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    def progress(**kw):
        write(report/'status.json',dict(state='running',pid=os.getpid(),updated_at_utc=now(),**kw))
    try:
        progress(phase='freeze')
        old,original = read(OLD/'prepared/manifest.json'),read(SOURCE/'prepared/manifest.json')
        for name in ['source_diversity_v1','scenario_survey_v1']:
            if read(W.parent/'vkr/results'/name/'status.json')['state']!='complete':
                raise ValueError('Incomplete prerequisite')
        paths = [Path(__file__),W/'uv.lock',OLD/'prepared/manifest.json',SOURCE/'prepared/manifest.json',
            W.parent/'vkr/results/scenario_survey_v1/cohort.csv',W/'data/bdg2/metadata/metadata.csv',
            W.parent/'vkr/lamb_transfer_protocol.md',W.parent/'vkr/lamb_transfer_v2_repair.md']
        # Snapshot the whole imported local library, including transitive imports.
        paths += sorted((W/'src/vkr_energy').rglob('*.py'))
        for item in original['files']:
            path = SOURCE/item['path']
            if digest_file(path)!=item['sha256']: raise ValueError('Scenario input hash changed')
            paths.append(path)
        signature = dict(config=CONFIG,candidates=candidates(),
                         hashes={str(p.relative_to(W.parent)):digest_file(p) for p in paths})
        frozen = run/'frozen.json'
        if frozen.exists() and read(frozen)!=signature: raise ValueError('Changed code/input under same run ID')
        write(frozen,signature);write(report/'protocol_snapshot.json',signature)
        for path in paths:
            if path.suffix in {'.py','.md'}:
                snapshot = run/'snapshot'/path.relative_to(W.parent)
                snapshot.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,snapshot)
        progress(phase='prepare')
        full,test,manifest = prepare(report,old,original)
        selections,records = {},[]
        measurements = {}
        for case in manifest['cases']:
            pool = source_pool(full,case)
            for variant in VARIANTS:
                features = manifest['features']+(profile_columns() if variant=='profile' else [])
                rows = []
                for spec in candidates():
                    for fold,(inner,window) in enumerate(zip(case['inner_sites'],CONFIG['inner_windows'])):
                        key = f'cv__{case["key"]}__{variant}__c{spec["candidate"]}__f{fold}'
                        path = run/'jobs'/f'{key}.json'
                        task = dict(case=case['key'],variant=variant,specification=spec,fold=fold,inner=inner,window=window)
                        if path.exists():
                            receipt = read(path)
                            if receipt['task']!=task: raise ValueError('CV checkpoint mismatch')
                        else:
                            train,valid = split(pool,inner,window)
                            cap=manifest['cv_rows'][f'{case["key"]}:{fold}']
                            train = balanced_exact(train,cap,seed_for(CONFIG['seed'],case['key'],inner,'cv'))
                            if len(train)!=cap: raise ValueError('Unequal CV budget')
                            progress(phase='source_selection',job=key,completed=len(records)+len(rows),total=360)
                            started=time.monotonic()
                            model=ScenarioModel(spec,features,CONFIG['seed'],CONFIG['threads'])
                            model.fit(train,valid,rounds=CONFIG['maximum_rounds'],stopping=CONFIG['early_stopping'])
                            receipt=dict(task=task,score=score(valid,model.predict(valid)),rounds=model.rounds_,
                                seconds=time.monotonic()-started,training_rows=len(train),row_hash=row_hash(train))
                            write(path,receipt)
                            print(key,f'{receipt["seconds"]:.1f}s',flush=True)
                        rows.append(receipt)
                        if variant not in measurements:
                            measurements[variant]=receipt
                            write(report/'runtime_estimate.json',runtime_estimate(measurements,manifest))
                ranked = []
                for spec in candidates():
                    group=[r for r in rows if r['task']['specification']['candidate']==spec['candidate']]
                    ranked.append((np.mean([r['score']['nmae_pct'] for r in group]),spec['candidate'],spec,
                                   max(1,int(np.median([r['rounds'] for r in group])))))
                metric,_,spec,rounds=sorted(ranked,key=lambda r:r[:2])[0]
                selections[f'{case["key"]}__{variant}']=dict(specification=spec,rounds=rounds,source_cv_nmae_pct=float(metric))
                records.extend(rows)
        if len(records)!=360: raise ValueError('Incomplete source-only selection')
        jobs=final_specs(manifest['cases'],selections,CONFIG['seeds'])
        if len(jobs)!=84: raise ValueError('Unexpected final task count')
        gate=dict(selections=selections,jobs=jobs,source_selection_complete=True)
        if (run/'final_protocol.json').exists() and read(run/'final_protocol.json')!=gate:
            raise ValueError('Final gate changed')
        write(run/'final_protocol.json',gate);write(report/'final_protocol.json',gate)
        write(report/'source_selection.json',records)
        outcomes=[]
        samples={}
        for case in manifest['cases']:
            pool=source_pool(full,case)
            for task in [t for t in jobs if t['case']==case['key']]:
                key=task['key'];path=run/'jobs'/f'{key}.json'
                if path.exists():
                    saved=read(path)
                    if saved['task']!=task: raise ValueError('Final checkpoint mismatch')
                    for kind,suffix in [('models','joblib'),('predictions','parquet'),('statistics','csv')]:
                        if digest_file(run/kind/f'{key}.{suffix}')!=saved['hashes'][kind]:
                            raise ValueError('Final artifact changed')
                    sample_key=f'{case["key"]}:{task["seed"]}'
                    if sample_key in samples and samples[sample_key]!=saved['training_row_hash']:
                        raise ValueError('Saved training rows differ across features/policies')
                    samples[sample_key]=saved['training_row_hash']
                    outcomes.extend(saved['metrics']);continue
                train=final_sample(pool,case,task['seed'],manifest['paired_rows_per_building'])
                fingerprint=row_hash(train)
                sample_key=f'{case["key"]}:{task["seed"]}'
                if sample_key in samples and samples[sample_key]!=fingerprint: raise ValueError('Training rows differ across features/policies')
                samples[sample_key]=fingerprint
                features=manifest['features']+(profile_columns() if task['variant']=='profile' else [])
                progress(phase='final_fit',job=key,completed=len(outcomes)//3,total=84)
                started=time.monotonic()
                selected=task['selection']
                model=ScenarioModel(selected['specification'],features,task['seed'],CONFIG['threads'])
                model.fit(train,rounds=selected['rounds'])
                joblib.dump(model,run/'models'/f'{key}.joblib')
                np.testing.assert_allclose(model.predict(test.iloc[:128]),
                    joblib.load(run/'models'/f'{key}.joblib').predict(test.iloc[:128]),rtol=0,atol=0)
                prediction=model.predict(test)
                predicted=test[['building_id','site_id','timestamp','issue_time','lead_hour','y','scale','day_anchor','week_anchor']].copy()
                predicted['prediction']=prediction
                predicted.to_parquet(run/'predictions'/f'{key}.parquet',index=False)
                metrics,stats=[],[]
                for site,part in test.groupby('site_id',observed=True):
                    pred=prediction[part.index.to_numpy()]
                    metrics.append(dict(case=case['key'],stage=case['stage'],condition=case['condition'],pair=case['pair'],
                        variant=task['variant'],policy=task['policy'],seed=task['seed'],destination=site,
                        site_seen=site in case['sources'],training_rows=len(train),training_buildings=train.building_id.nunique(),
                        test_rows=len(part),**score(part,pred)))
                    stat=statistics(part,pred);stat['destination']=site;stats.append(stat)
                pd.concat(stats,ignore_index=True).to_csv(run/'statistics'/f'{key}.csv',index=False)
                hashes={kind:digest_file(run/kind/f'{key}.{suffix}') for kind,suffix in
                        [('models','joblib'),('predictions','parquet'),('statistics','csv')]}
                saved=dict(task=task,metrics=metrics,hashes=hashes,training_row_hash=fingerprint,seconds=time.monotonic()-started)
                write(path,saved);outcomes.extend(metrics)
                print(key,'complete',flush=True)
        summary=pd.DataFrame(outcomes)
        if len(summary)!=252: raise ValueError('Missing final evaluations')
        summary.to_csv(report/'summary.csv',index=False)
        decision=gate_summary(summary[summary.destination.eq('Lamb')],**CONFIG['gate'])
        write(report/'development_gate.json',dict(comparisons=decision,
            regional_candidate_survives=all(r['passes'] for r in decision),
            interpretation='Operational exploratory gate only; not independent confirmation or causal geography'))
        simple=[]
        for site,part in test.groupby('site_id',observed=True):
            for name,pred in [('day',part.day_anchor.to_numpy()),('week',part.week_anchor.to_numpy()),
                              ('day_week',((part.day_anchor+part.week_anchor)/2).to_numpy())]:
                simple.append(dict(destination=site,method=name,**score(part,pred)))
        pd.DataFrame(simple).to_csv(report/'simple_baselines.csv',index=False)
        write(report/'integrity.json',dict(cv_fits=360,final_fits=84,source_only_selection_before_final=True,
            model_reload_checked=True,historical_test_keys_verified=True,shared_source_rows_verified=True,
            paired_final_rows=manifest['paired_final_rows'],cv_rows=manifest['cv_rows'],custom_method=False))
        lines=['# Проверка Lamb завершена','',
            'Все 444 обучения выполнены: 360 исходных CV и 84 итоговых. Собственный метод не применялся. '
            'Тестовые здания и даты уже исследовались ранее; результат является разработочным.','',
            '## Повторение прежних портфелей','']
        historical=summary[summary.destination.eq('Lamb') & summary.stage.eq('historical')]
        for variant in VARIANTS:
            means=historical[historical.variant.eq(variant)].groupby('condition').wape_pct.mean()
            lines.append(f'- {variant}: другая Европа {means["other_europe"]:.3f}%, только Северная Америка '
                         f'{means["north_america"]:.3f}%; разрыв {means["north_america"]-means["other_europe"]:+.3f} п.п.')
        lines+=['','## Парная замена источника, усиленный профиль','']
        for item in decision:
            lines.append(f'- {item["policy"]}, контроль {item["control"]}: разрыв {item["gap_pp"]:+.3f} п.п., '
                         f'{item["relative_pct"]:+.2f}% относительно контроля; положительный знак '
                         f'{item["positive_repetitions"]}/6; рабочий порог пройден: {item["passes"]}.')
        lines+=['','Общий рабочий критерий: '+('пройден.' if all(r['passes'] for r in decision) else 'не пройден полностью.'),
            '',f'Парные итоговые модели: {manifest["paired_final_rows"]} строк и 150 зданий; '
            'исторические: 180 000 строк и 150 зданий. Общие исходные строки парных условий совпадают.',
            '', 'Порог — исследовательское правило перехода к разбору механизма, не тест статистической значимости. '
            'Портфели перекрываются, целевая площадка одна, причинное влияние географии не установлено. '
            'Все результаты Lamb/Robin/Wolf находятся в summary.csv, прогнозы и статистики каждого здания сохранены в runs. '
            'Новые эксперименты автоматически не запускаются.']
        (report/'results_brief.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        write(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=444))
    except BaseException as error:
        write(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(error)))
        traceback.print_exc();raise
    finally:lock.close()


if __name__=='__main__': main()
