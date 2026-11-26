"""Sixteen fixed-parameter fits testing the diagnosed scale instability."""
from pathlib import Path
import sys
import os
import msvcrt
import traceback
import joblib
import numpy as np
import pandas as pd

W=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(W/'src'))
from vkr_energy.study.common import read,write,digest_file,digest,now
from vkr_energy.real_transfer import balanced_days,complete_blocks
from vkr_energy.short_history import fit,predict
from vkr_energy.scale_control import source_floor,transform

RUN='short_scale_control_v1'
OLD=W/'runs/short_history_v2'
OLD_REPORT=W.parent/'vkr/results/short_history_v2'
CONFIG=dict(run_id=RUN,hours=24,portfolios=[11,29],seeds=[11,29],threads=4,
    source_floor_quantile=.01,minimum_floor_kwh=1e-4,train_rows=98304,planned_fits=16,
    scope='Post-hoc fixed-parameter ordinary normalization control; no novel method or external parameter search')


def load(collection,ids):
    return pd.concat([pd.read_parquet(W/'data/short_history_v2/h24'/f'{collection}_{h}.parquet') for h in sorted(ids)],ignore_index=True)


def main():
    run,report=W/'runs'/RUN,W.parent/'vkr/results'/RUN
    for path in [run,report,run/'models',run/'jobs',run/'predictions']:path.mkdir(parents=True,exist_ok=True)
    lock=(run/'coordinator.lock').open('a+b');lock.seek(0)
    if not lock.read(1):lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    def progress(**kw):write(report/'status.json',dict(state='running',pid=os.getpid(),updated_at_utc=now(),**kw))
    try:
        progress(phase='freeze')
        plan=read(W.parent/'vkr/results/real_transfer_pilot_v1/split_plan.json')
        selected=read(OLD_REPORT/'frozen_selections.json')
        paths=[Path(__file__),W/'uv.lock',OLD_REPORT/'frozen_selections.json',
               W.parent/'vkr/results/real_transfer_pilot_v1/split_plan.json',W.parent/'vkr/short_scale_control_protocol.md']
        paths+=sorted((W/'src/vkr_energy').rglob('*.py'))
        for c,s in plan.items():
            ids=set(s['targets']).union(*map(set,s['sources'].values()))
            paths+=[W/'data/short_history_v2/h24'/f'{c}_{h}.parquet' for h in sorted(ids)]
        paths+=sorted((OLD/'predictions').glob('final_h24_*.parquet'))
        signature=dict(config=CONFIG,hashes={str(p.relative_to(W.parent)):digest_file(p) for p in paths})
        if (run/'frozen.json').exists() and read(run/'frozen.json')!=signature:raise ValueError('Changed inputs/code under same ID')
        write(run/'frozen.json',signature);write(report/'protocol_snapshot.json',signature)
        for path in paths:
            if path.suffix in ['.py','.md']:
                snapshot=run/'snapshot'/path.relative_to(W.parent)
                snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(path.read_bytes())
        training,floors={},{ }
        for c in ['lcl','ausgrid']:
            for p in CONFIG['portfolios']:
                ids=plan[c]['sources'][str(p)]
                if set(ids)&set(plan[c]['targets']):raise ValueError('Target/source overlap')
                full=load(c,ids)
                train=balanced_days(complete_blocks(full[full.timestamp<'2013-03-30T00:00:00Z']),ids,32,f'final:{p}')
                if len(train)!=98304:raise ValueError('Wrong train budget')
                fingerprint=digest(train[['home','issue','timestamp']].astype(str).values.tolist())
                destination='ausgrid' if c=='lcl' else 'lcl'
                receipt=read(OLD/'jobs'/f'final_h24_{destination}_{p}_11_unseen.json')
                if fingerprint!=receipt['train_hash']:raise ValueError('Training rows changed')
                floors[f'{c}_{p}']=source_floor(train)
                training[f'{c}_{p}']=train
        write(report/'frozen_floor_values.json',floors)
        # All floors fixed from source observations before any new model or metric.
        for c in ['lcl','ausgrid']:
            other='ausgrid' if c=='lcl' else 'lcl'
            for p in CONFIG['portfolios']:
                for seed in CONFIG['seeds']:
                    for policy,origin in [('own',c),('shared',other)]:
                        key=f'fit_{c}_{p}_{seed}_{policy}';receipt=run/'jobs'/f'{key}.json'
                        if receipt.exists():
                            saved=read(receipt)
                            if saved['model_sha256']!=digest_file(run/'models'/f'{key}.joblib'):raise ValueError('Changed model')
                            continue
                        progress(phase='fit',job=key)
                        train=transform(training[f'{c}_{p}'],floors[f'{origin}_{p}'])
                        spec=selected[f'h24_{origin}_{p}']
                        model=fit(train,24,spec['candidate'],seed,spec['rounds'],threads=4)
                        joblib.dump(model,run/'models'/f'{key}.joblib')
                        np.testing.assert_array_equal(predict(model,train.iloc[:128],24,spec['candidate']),
                            predict(joblib.load(run/'models'/f'{key}.joblib'),train.iloc[:128],24,spec['candidate']))
                        leaves=model.booster_.trees_to_dataframe()
                        leafmax=float(leaves.loc[leaves.split_feature.isna(),'value'].abs().max())
                        write(receipt,dict(model_sha256=digest_file(run/'models'/f'{key}.joblib'),
                            floor=floors[f'{origin}_{p}'],spec=spec,maximum_abs_leaf_output=leafmax))
                        print(key,'complete; max leaf',round(leafmax,4),flush=True)
        training.clear()
        rows=[]
        for dest in ['lcl','ausgrid']:
            other='ausgrid' if dest=='lcl' else 'lcl'
            target=load(dest,plan[dest]['targets'])
            target=complete_blocks(target[(target.issue>='2013-04-01T00:00:00Z')&(target.timestamp<='2013-07-01T00:00:00Z')]).reset_index(drop=True)
            for p in CONFIG['portfolios']:
                for seed in CONFIG['seeds']:
                    for mode,source,policy,origin in [('unseen',other,'own',other),('known_own',dest,'own',dest),('known_shared',dest,'shared',other)]:
                        key=f'final_h24_{dest}_{p}_{seed}_{mode}'
                        old=pd.read_parquet(OLD/'predictions'/f'{key}.parquet')
                        pd.testing.assert_frame_equal(target[['home','issue','timestamp','y']],old[['home','issue','timestamp','y']])
                        frame=transform(target,floors[f'{origin}_{p}'])
                        spec=selected[f'h24_{origin}_{p}']
                        model=joblib.load(run/'models'/f'fit_{source}_{p}_{seed}_{policy}.joblib')
                        pred=predict(model,frame,24,spec['candidate'])
                        saved=frame[['home','issue','timestamp','y','scale','day_anchor','scale_floored']].copy()
                        saved['prediction']=pred;saved.to_parquet(run/'predictions'/f'{key}.parquet',index=False)
                        original=float(np.abs(old.y-old.prediction).sum()/old.y.sum())
                        wape=float(np.abs(frame.y.to_numpy()-pred).sum()/frame.y.sum())
                        rows.append(dict(destination=dest,portfolio=p,seed=seed,mode=mode,
                            original_wape=original,wape=wape,delta_pp=100*(wape-original),
                            floored_target_rows=int(frame.scale_floored.sum()),max_prediction=float(pred.max())))
                        progress(phase='evaluation',job=key)
        summary=pd.DataFrame(rows);summary.to_csv(report/'summary.csv',index=False)
        means=summary.groupby(['destination','mode'])[['original_wape','wape','delta_pp']].mean()
        means.to_csv(report/'mean_metrics.csv')
        lines=['# Обычный контроль устойчивости масштаба','',
            '16 моделей с прежними параметрами и строками; нижняя граница масштаба фиксирована по 1% квантилю исходных дневных средних. '
            'Это post-hoc проверка механизма, без нового подбора параметров и без заявления научной новизны.','']
        for (dest,mode),r in means.iterrows():
            lines.append(f'- {dest}, {mode}: WAPE {100*r.original_wape:.3f}% → {100*r.wape:.3f}%, {r.delta_pp:+.3f} п.п.')
        lines+=['','Изменение ошибки помогает оценить роль нормировки, но не доказывает доменную инвариантность. '
            'Параметры исходных моделей заморожены; полноценный сильный контроль при дальнейшей работе потребует исходного подбора с новой нормировкой. '
            'Следующие расчёты автоматически не запускаются.']
        (report/'results_brief.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        write(report/'integrity.json',dict(fits=16,evaluations=24,same_train_test_keys=True,
            source_only_floors=True,original_hyperparameters_frozen=True,model_reload_checked=True,custom_method=False))
        write(report/'status.json',dict(state='complete',completed_at_utc=now(),fits=16))
    except BaseException as e:
        write(report/'status.json',dict(state='failed',updated_at_utc=now(),error=str(e)))
        traceback.print_exc();raise
    finally:lock.close()


if __name__=='__main__':main()
