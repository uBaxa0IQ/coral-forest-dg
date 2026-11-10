"""Review completed bounded-budget results without fitting or changing models."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT.parent/'vkr/results/forecast_1h_budget_v2'
RUN=ROOT/'runs/forecast_1h_budget_v2'
MAIN=['hist_gbdt','lightgbm','catboost','era','directional_era','anchor']


def main():
    summary=pd.read_csv(REPORT/'summary.csv')
    sites=pd.read_csv(REPORT/'by_site_seed.csv')
    buildings=pd.read_csv(REPORT/'by_building.csv')
    status=json.loads((REPORT/'status.json').read_text())
    assert status['state']=='complete'
    # Rebuild the primary published site scores from the building-level artifact.
    rebuilt=buildings.groupby(['site_id','method','seed'],observed=True).rmsle.mean()
    recorded=sites.set_index(['site_id','method','seed']).macro_building_rmsle
    np.testing.assert_allclose(rebuilt.sort_index(),recorded.sort_index(),rtol=1e-12,atol=1e-12)
    rebuilt_summary=rebuilt.groupby(['site_id','method']).mean().groupby('method').mean()
    np.testing.assert_allclose(rebuilt_summary.sort_index(),summary.set_index('method').macro_site_building_rmsle.sort_index(),rtol=1e-12,atol=1e-12)
    db=sqlite3.connect((RUN/'jobs.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    jobs=[json.loads(row[0]) for row in db.execute('select result from jobs')]
    db.close()
    assert len(jobs)==2700 and all(r['status']=='ok' for r in jobs)
    search=[r for r in jobs if r['task']['phase']=='search']
    final=[r for r in jobs if r['task']['phase']=='final']
    assert len(search)==2592 and len(final)==108
    assert max(r['training_rows'] for r in search)<=20000
    assert max(r['training_rows'] for r in final)<=100000
    assert all(r['independent_saved_metric_check'] and r['replay_max_difference']<=1e-10 for r in final)
    selected=json.loads((REPORT/'selection.json').read_text())
    strengths={}
    for method in ['era','directional_era','anchor']:
        field='gamma' if method=='anchor' else 'strength'
        strengths[method]=pd.Series([r['parameters'][field] for r in selected.values() if r['method']==method]).value_counts().sort_index().to_dict()
    pairs=pd.read_csv(REPORT/'paired_contrasts.csv')
    paired=[]
    for method,g in pairs.groupby('method'):
        paired.append(dict(method=method,mean_rmsle_reduction=float(g.rmsle_reduction.mean()),
                           better_sites=int(sum(g.rmsle_reduction>1e-10)),worse_sites=int(sum(g.rmsle_reduction< -1e-10)),
                           equal_sites=int(sum(abs(g.rmsle_reduction)<=1e-10))))
    primary=sites[sites.method.isin(MAIN)]
    wins=primary.loc[primary.groupby('site_id').macro_building_rmsle.idxmin(),['site_id','method','macro_building_rmsle']]
    started=datetime.fromisoformat(json.loads((REPORT/'console_launch.json').read_text(encoding='utf-8-sig'))['launched_at_utc'])
    ended=datetime.fromisoformat(status['updated_at_utc'])
    review=dict(verified=True,completed_jobs=len(jobs),source_cv_jobs=len(search),final_jobs=len(final),
                primary_site_metrics_reaggregated=len(rebuilt),primary_summary_metrics_reaggregated=len(summary),
                source_training_rows_range=[min(r['training_rows'] for r in search),max(r['training_rows'] for r in search)],
                final_training_rows_range=[min(r['training_rows'] for r in final),max(r['training_rows'] for r in final)],
                saved_model_probes_verified=len(final),runtime_seconds=(ended-started).total_seconds(),
                worst_site='Lamb',strengths=strengths,paired=paired,
                wins=json.loads(wins.to_json(orient='records')),
                summary=json.loads(summary.to_json(orient='records',double_precision=15)),
                sites=json.loads(sites.to_json(orient='records',double_precision=15)),
                inputs_sha256={name:sha256((REPORT/name).read_bytes()).hexdigest() for name in ['summary.csv','by_site_seed.csv','by_building.csv','selection.json','paired_contrasts.csv']})
    (REPORT/'results_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
    text='''# Результаты исходного сравнения, 10 ноября 2026 года

Завершены 2592 CV-обучения и 108 итоговых обучений, отказов нет. Запуск занял около 1 часа 38 минут; закончился 10 ноября в 01:10 по Москве.

Основная метрика — RMSLE: сначала среднее по зданиям внутри площадки, затем равновесное среднее по 12 площадкам. Меньше лучше. Метрика безразмерная и не выражает процент ошибки.

## Шесть основных методов

'''
    for row in summary[summary.method.isin(MAIN)].itertuples():
        text+=f'- {row.method}: средний RMSLE {row.macro_site_building_rmsle:.6f}, худшая площадка {row.worst_site_building_rmsle:.6f}.\n'
    text+='''
LightGBM имеет лучший средний RMSLE среди основных методов. CatBoost и HistGBDT близки по точечным оценкам; уверенный вывод о превосходстве при одном seed не заявляется. Победители отдельных площадок различаются: LightGBM — четыре, Anchor — четыре, CatBoost — две, HistGBDT — две.

## Парные контроли и вклад механизма

Лучший результат среди всех девяти вариантов — anchor_control_matched (gamma=1): RMSLE 0.927107. Это контроль с параметрами, выбранными для Anchor; отдельного поиска оптимального gamma=1-пайплайна не было. Сама выбранная Anchor (gamma=2 на всех площадках) получила 0.938494 и уступила контролю на девяти из 12 площадок.

Era получила 1.063119, её контроль — 1.061462. Directional Era получила 1.063911, её контроль — 1.063828. Среднего улучшения относительно парных контролей в этом запуске нет. Последняя разность очень мала; это не доказательство общего вреда механизма. Source-only настройка выбрала strength=0 в двух внешних разбиениях Era и пяти Directional Era; там отключён устойчивый критерий. Эти вырожденные случаи не следует считать независимыми положительными проверками DG.

## Трудная площадка

У всех методов худшая площадка — Lamb: средний по её зданиям RMSLE примерно 2.91–3.07; на большинстве остальных площадок ошибки существенно меньше. Это наблюдение указывает на необходимость отдельного разбора масштаба потребления, признаков и сдвига Lamb. Причина пока не установлена. Площадка из отчётной метрики не исключается.

## Проверки и пределы вывода

Первичная метрика повторно агрегирована из таблицы зданий для всех 108 площадочных оценок и девяти сводных оценок; числа совпали. Проверено по SQLite: все 2700 заданий успешны, обучение в CV не превышало 20 000 строк, итоговое — 100 000. Для каждого итогового задания сохранён успешный пересчёт метрик из предсказаний и проверка до 1024 предсказаний после загрузки модели.

Это исходный уровень для ограниченного бюджета: 12 конфигураций, три внутренних проверочных разбиения, 50–100 деревьев, один seed. Все 983 здания входят в когорту; при обучении исключаются здания проверочной площадки. Внешняя оценка использует все доступные показания 2017 года. Истории потребления среди признаков нет; погода используется только с прошлых временных отметок. Официальная очистка и отбор по двухгодичной полноте ретроспективны.

Результат даёт сильные отправные базовые модели (LightGBM и CatBoost), но не доказывает их универсальное превосходство и не проверяет максимальные возможности методов на полном объёме обучения. Новые настройки и собственный метод нельзя подбирать по этим внешним оценкам с последующим объявлением тех же площадок новой слепой проверкой.
'''
    (REPORT/'results_brief.md').write_text(text,encoding='utf-8')
    print(json.dumps({k:review[k] for k in ['verified','completed_jobs','primary_site_metrics_reaggregated','source_training_rows_range','final_training_rows_range','runtime_seconds']}))


if __name__=='__main__': main()
