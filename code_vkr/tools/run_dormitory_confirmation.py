"""Retune the fixed BDG2 dormitory comparison using only source proxy domains."""
from pathlib import Path
import time

import numpy as np
import pandas as pd

from run_collection_shift_screen import bdg2_inputs
from shift_screen import (KEY, REPORT as SCREEN, ROOT, VKR, WEATHER, build_features, digest_file, forecast,
                          now, rank, source_feature_quantile, write)

REPORT = VKR / 'results/dormitory_confirmation_v1'
RUN = ROOT / 'runs/dormitory_confirmation_v1'
ARMS = ('without_kind', 'with_kind')
METHODS = ('catboost', 'lightgbm')
SEEDS = (29, 73, 412)
SPECS = ((4, 200), (5, 180), (7, 250), (8, 480))
EXTRA = [w for w in WEATHER if w != 'humidity24'] + ['log_area']
FIRST = 'S12_bdg2_diverse_dormitory'
REPEAT = FIRST + '_repeat'


def dataframe(path):
    return pd.read_csv(path, parse_dates=['issue'])


def final_design():
    rows = dataframe(SCREEN / REPEAT / 'source_issues.csv')
    arms = {name: rows[rows.arm.eq(name)].copy() for name in ARMS}
    cohorts = {tag: dataframe(SCREEN / case / 'target_issues.csv') for tag, case in [('first', FIRST), ('repeat', REPEAT)]}
    stations = set(rows.station)
    target = pd.concat([t[t.station.isin(stations)].assign(cohort=tag) for tag, t in cohorts.items()], ignore_index=True)
    budgets = rows.groupby(['station', 'issue', 'arm']).size().unstack(fill_value=0)
    if (not budgets[ARMS[0]].equals(budgets[ARMS[1]]) or target.duplicated(KEY).any()
            or target.groupby('object_id').cohort.nunique().gt(1).any() or set(rows.object_id) & set(target.object_id)
            or rows.issue.max() + pd.Timedelta(hours=23) >= target.issue.min()
            or arms[ARMS[0]].group.eq('Dormitory').any() or not arms[ARMS[1]].group.eq('Dormitory').any()):
        raise ValueError('Invalid frozen S12 design')
    return arms, target, stations


def proxy_designs(pool, stations, excluded):
    use = pool[pool.station.isin(stations) & pool.usage.isin(['Office', 'Education'])
               & pool.issue.dt.year.eq(2016) & ~pool.object_id.isin(excluded)].copy()
    use['group'] = use.usage
    early = use[use.issue.dt.month.le(6) & use.issue.dt.dayofyear.mod(3).eq(0)]
    late = use[use.issue.dt.month.ge(9) & use.issue.dt.dayofyear.mod(4).eq(0)]
    result = {}
    for group, external in [('Office', 'Education'), ('Education', 'Office')]:
        validation = late[late.group.eq(group)]
        held = set()
        for site, part in validation.groupby('station'):
            counts = part.groupby('object_id').size()
            good = list(counts[counts.ge(18)].index)
            held.update(sorted(good, key=lambda o: rank(f'dorm-proxy:{site}:{group}', o))[:3])
        validation = validation[validation.object_id.isin(held)].copy()
        train = early[early.group.eq(external) & early.station.isin(validation.station)].copy()
        train['rank'] = train.object_id.map(lambda o: rank('dorm-tune-source', o))
        train = train.sort_values('rank').groupby(['station', 'issue'], sort=False).head(4).drop(columns='rank')
        validation = validation[validation.station.isin(train.station)]
        if len(train) < 100 or len(validation) < 100 or set(validation.object_id) & set(train.object_id):
            raise ValueError(f'Insufficient proxy data for {group}')
        result[group] = train, validation
    return result


def harmonic_design(when):
    weekend = (when.dayofweek.to_numpy() >= 5).astype(float)
    angle = 2 * np.pi * when.hour.to_numpy() / 24
    harmonic = [v for h in (1, 2, 3) for v in (np.sin(h * angle), np.cos(h * angle))]
    return np.column_stack([np.ones(len(when)), weekend, *harmonic, weekend * harmonic[0], weekend * harmonic[1]])


def local_ridge(frame, energy):
    predictions = np.empty(len(frame))
    history_offsets = np.arange(-169, -1)
    leads = np.arange(24)
    ridge = np.diag([0.] + [4.] * 9)
    for home, part in frame.groupby('object_id'):
        grid = energy[home].asfreq('h')
        issues = pd.DatetimeIndex(part.issue.drop_duplicates())
        idx = grid.index.get_indexer(issues)
        history = grid.to_numpy()[idx[:, None] + history_offsets]
        past = issues.repeat(168) + pd.to_timedelta(np.tile(history_offsets, len(issues)), unit='h')
        target = issues.repeat(24) + pd.to_timedelta(np.tile(leads, len(issues)), unit='h')
        x = harmonic_design(past).reshape(len(issues), 168, -1)
        tx = x.transpose(0, 2, 1)
        coefficients = np.linalg.solve(tx @ x + ridge, tx @ history[..., None])
        xx = harmonic_design(target).reshape(len(issues), 24, -1)
        result = np.maximum((xx @ coefficients).ravel(), 0.)
        lookup = pd.Series(result, index=pd.MultiIndex.from_arrays([issues.repeat(24), target]))
        predictions[part.index] = lookup.loc[list(part[['issue', 'target_time']].itertuples(index=False, name=None))].to_numpy()
    return predictions


def baselines(frame, energy):
    available = frame[['yesterday', *[f'lag{day}' for day in range(2, 8)]]].to_numpy(copy=True)
    missing = frame.target_time.dt.hour.eq(23).to_numpy()
    available[missing, 0] = np.nan
    weekday = frame.target_time.dt.dayofweek.to_numpy()
    prior_weekday = (weekday[:, None] - np.arange(1, 8)) % 7
    same_kind = (prior_weekday >= 5) == (weekday[:, None] >= 5)
    return {'yesterday': frame.yesterday.to_numpy(), 'last_week': frame.lag7.to_numpy(),
            'weekly_median': frame.weekly.to_numpy(), 'daytype_median': np.nanmedian(np.where(same_kind, available, np.nan), axis=1),
            'local_ridge': local_ridge(frame, energy)}


def select(frame, design):
    return frame.loc[list(design[KEY].itertuples(index=False, name=None))].reset_index()


def macro_mae(target, prediction):
    return float(target.assign(loss=np.abs(prediction - target.y)).groupby('object_id').loss.mean().mean())


def source_selection(features, proxies, energy):
    records = []
    for name, (a, b) in proxies.items():
        train, val = select(features, a), select(features, b)
        floor = max(.05, float(source_feature_quantile({'source': train}, 'mean168')))
        simple = baselines(val, energy)
        reference = macro_mae(val, simple['weekly_median'])
        for method, prediction in simple.items():
            mae = macro_mae(val, prediction)
            records.append(dict(proxy=name, method=method, depth=0, trees=0, mae=mae, loss_ratio=mae/reference))
        for method in METHODS:
            for depth, trees in SPECS:
                mae = macro_mae(val, forecast(train, val, method, 168, floor, EXTRA, 412, depth, trees))
                records.append(dict(proxy=name, method=method, depth=depth, trees=trees, mae=mae, loss_ratio=mae/reference))
        print(f'Source validation: {name}, {len(val):,} hours', flush=True)
    trials = pd.DataFrame(records)
    scores = trials.groupby(['method', 'depth', 'trees']).loss_ratio.mean().sort_values(kind='stable')
    specs = {name: tuple(map(int, scores.loc[name].idxmin())) for name in METHODS}
    return trials, specs, scores.index[0][0]


def analyze(predictions, selected):
    index = ['method', 'seed', 'training', 'cohort', 'station', 'object_id']
    by_asset = predictions.groupby(index, as_index=False).agg(mae=('absolute', 'mean'), bias=('error', 'mean'),
        mean_load=('y', 'mean'), hours=('y', 'size'))
    by_asset['nmae'] = by_asset.mae / by_asset.mean_load.where(by_asset.mean_load.gt(0))
    by_asset.to_csv(REPORT / 'by_building.csv', index=False)
    measures = ['mae', 'bias', 'nmae']
    assets = by_asset.groupby([c for c in index if c != 'seed'], as_index=False)[measures].mean()
    overall = assets.groupby(['method', 'training'], as_index=False).agg(mae=('mae','mean'), nmae=('nmae','mean'),
        p90=('mae', lambda v: v.quantile(.9)), buildings=('mae','size'), bias=('bias','mean'))
    overall.to_csv(REPORT / 'summary.csv', index=False)
    split_metrics = assets.groupby(['method','training','cohort'],as_index=False).agg(mae=('mae','mean'),
        nmae=('nmae','mean'),p90=('mae',lambda v:v.quantile(.9)),buildings=('mae','size'))
    split_metrics.to_csv(REPORT / 'by_cohort.csv',index=False)
    paired = assets[assets.method.isin(METHODS)].pivot(index=['method','cohort','station','object_id'],
                                                     columns='training',values='mae').reset_index()
    paired['difference'] = paired.without_kind - paired.with_kind
    paired.to_csv(REPORT / 'paired_buildings.csv',index=False)
    sites = paired.groupby(['method','station'],as_index=False).agg(without=('without_kind','mean'),
        with_kind=('with_kind','mean'), buildings=('difference','size'), positive=('difference',lambda v:(v>0).sum()))
    sites['penalty_pct'] = (sites.without/sites.with_kind-1)*100
    sites.to_csv(REPORT / 'paired_sites.csv',index=False)
    generator = np.random.default_rng(412)
    checks = []
    for method, sample in paired.groupby('method'):
        stats = sample.groupby('station')[list(ARMS)].sum().to_numpy()
        draws = generator.integers(0,len(stats),size=(10000,len(stats)))
        pooled = stats[draws].sum(axis=1)
        penalty = (pooled[:,0]/pooled[:,1]-1)*100
        loo = stats.sum(axis=0)-stats
        without_site = (loo[:,0]/loo[:,1]-1)*100
        checks.append(dict(method=method, sites=len(stats), positive_buildings=int(sample.difference.gt(0).sum()),
            bootstrap_lower_pct=float(np.quantile(penalty,.025)),bootstrap_upper_pct=float(np.quantile(penalty,.975)),
            omit_site_min_pct=float(without_site.min()),omit_site_max_pct=float(without_site.max())))
    pd.DataFrame(checks).to_csv(REPORT/'site_sensitivity.csv',index=False)
    available = overall[overall.training.isin(['without_kind','naive'])]
    external = available[available.method.eq(selected)].iloc[0]
    optimistic = available.loc[available.mae.idxmin()]
    return {role:dict(method=row.method, mae=float(row.mae)) for role,row in [('source_selected',external), ('ex_post_best',optimistic)]}


def main():
    started = time.perf_counter()
    REPORT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    write(REPORT/'status.json',dict(state='preflight',at=now()))
    try:
        arms, target_cases, stations = final_design()
        energy, weather, pool = bdg2_inputs()
        proxies = proxy_designs(pool,stations,set(target_cases.object_id))
        # Each set keeps its own metadata. The common analysis frame only provides hourly features.
        all_cases = pd.concat([*arms.values(),target_cases,*[x for fold in proxies.values() for x in fold]],ignore_index=True).drop_duplicates(KEY)
        features = build_features(all_cases,energy,weather,zone=None)
        target = select(features,target_cases)
        target['cohort'] = np.repeat(target_cases.cohort.to_numpy(),24)
        learning = {arm:select(features,case) for arm,case in arms.items()}
        write(REPORT/'status.json',dict(state='source_tuning',targets=len(target),at=now()))
        trials,specs,selected = source_selection(features,proxies,energy)
        trials.to_csv(REPORT/'source_tuning.csv',index=False)
        write(REPORT/'selected.json',dict(selected_outside_control=selected,parameters=specs))
        target_cases.to_csv(REPORT/'target_issues.csv',index=False)
        pd.concat(arms.values(),ignore_index=True).to_csv(REPORT/'source_issues.csv',index=False)
        pd.concat([rows.assign(proxy=proxy,role=role) for proxy,pair in proxies.items() for rows,role in zip(pair,['train','validation'])],
                  ignore_index=True).to_csv(REPORT/'tuning_issues.csv',index=False)
        floor = max(.05,float(source_feature_quantile(learning,'mean168')))
        outputs = []

        def preserve(method, seed, training, forecasted):
            diff = forecasted-target.y.to_numpy()
            outputs.append(target[KEY+['target_time','cohort','station','y']].assign(method=method, seed=seed,
                training=training,prediction=forecasted,error=diff,absolute=np.abs(diff)))

        for method,prediction in baselines(target,energy).items():
            preserve(method,0,'naive',prediction)
        for method,(depth,trees) in specs.items():
            for seed in SEEDS:
                for arm, train in learning.items():
                    write(REPORT/'status.json',dict(state='running',method=method,seed=seed,arm=arm,at=now()))
                    prediction = forecast(train,target,method,168,floor,EXTRA,seed,depth,trees)
                    preserve(method,seed,arm,prediction)
            print(f'{method}: complete, {time.perf_counter()-started:.0f}s elapsed',flush=True)
        predictions = pd.concat(outputs,ignore_index=True)
        path = RUN/'predictions.parquet'
        predictions.to_parquet(path,index=False,compression='zstd')
        controls = analyze(predictions,selected)
        hashes = [Path(__file__),VKR/'dormitory_confirmation_protocol.md',SCREEN/REPEAT/'source_issues.csv',
                  SCREEN/FIRST/'target_issues.csv',SCREEN/REPEAT/'target_issues.csv',SCREEN/'bdg2_inputs.json']
        write(REPORT/'integrity.json',dict(target_hours=len(target),target_buildings=target.object_id.nunique(),
            cohorts=target.groupby('cohort').object_id.nunique().to_dict(),stations=sorted(target.station.unique()),
            source_hours_per_arm={arm:len(rows) for arm,rows in learning.items()}, tuning_fits=int(trials.depth.gt(0).sum()),
            final_fits=len(outputs)-5,predictions_sha256=digest_file(path),controls=controls,
            input_hashes={str(p.relative_to(ROOT.parent)):digest_file(p) for p in hashes},elapsed_seconds=time.perf_counter()-started))
        write(REPORT/'status.json',dict(state='complete',at=now()))
    except BaseException as exc:
        write(REPORT/'status.json',dict(state='failed',at=now(),error=str(exc)))
        raise


if __name__ == '__main__':
    main()
