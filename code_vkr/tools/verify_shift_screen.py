"""Verify every finished portfolio run and summarize paired transfer penalties."""
import argparse

import numpy as np
import pandas as pd

from shift_screen import KEY, REPORT, RUN, build_features, digest_file, matrix, write
from vkr_energy.study.common import read

CONFIG = ['method','history','weather','training']
ENERGY = 'y'


def verify_feature_timing():
    hours = pd.date_range('2020-01-01', periods=360, freq='h', tz='UTC')
    issue = hours[192]
    cases = pd.DataFrame(dict(object_id=['example'],issue=[issue],station=['test'],group=['baseline']))
    load = pd.Series(np.arange(len(hours),dtype=float),index=hours)
    temp = load / 100
    original = build_features(cases,{'example':load},{'test':temp},'UTC')
    recent_boundary = issue-pd.Timedelta(hours=1)
    changed = build_features(cases,{'example':load.where(load.index<recent_boundary,load+1000)},
        {'test':temp.where(temp.index<recent_boundary,temp+50)},'UTC')
    pd.testing.assert_frame_equal(original.drop(columns=ENERGY),changed.drop(columns=ENERGY))
    np.testing.assert_array_equal(changed[ENERGY]-original[ENERGY],np.full(24,1000))
    oldest_24 = issue-pd.Timedelta(hours=25)
    modified = build_features(cases,{'example':load.where(load.index>=oldest_24,load+1000)},{'test':temp},'UTC')
    for length in [0,24]:
        a, *rest_a = matrix(original,length,.05,[])
        b, *rest_b = matrix(modified,length,.05,[])
        pd.testing.assert_frame_equal(a,b)
        for x,y in zip(rest_a,rest_b):
            np.testing.assert_array_equal(x,y)
    if np.array_equal(matrix(original,168,.05,[])[1], matrix(modified,168,.05,[])[1]):
        raise ValueError('Older load perturbation failed to change the weekly anchor')


def verify_repeat_designs():
    for reference, repeat in [('S12_bdg2_office_dorm','S12_bdg2_office_dorm_repeat'),
                              ('S12_bdg2_diverse_dormitory','S12_bdg2_diverse_dormitory_repeat'),
                              ('S13_eweld_sectors','S13_eweld_sectors_repeat')]:
        left = pd.read_csv(REPORT/reference/'target_issues.csv')
        right = pd.read_csv(REPORT/repeat/'target_issues.csv')
        if set(left.object_id) & set(right.object_id):
            raise ValueError(f'{repeat}: repeated target objects')
    groups = KEY+['group','station']
    initial = pd.read_csv(REPORT/'S12_bdg2_office_dorm'/'target_issues.csv')[groups]
    ablated = pd.read_csv(REPORT/'S53_bdg2_area_ablated'/'target_issues.csv')[groups]
    pd.testing.assert_frame_equal(initial,ablated)
    initial_source = pd.read_csv(REPORT/'S12_bdg2_office_dorm'/'source_issues.csv')[groups+['arm']]
    ablated_source = pd.read_csv(REPORT/'S53_bdg2_area_ablated'/'source_issues.csv')[groups+['arm']]
    pd.testing.assert_frame_equal(initial_source,ablated_source)


def check_budgets(name, source, status):
    recorded = status['source_day_budgets']
    computed = source.groupby('arm').size().to_dict()
    if recorded != computed or len(set(computed.values())) != 1 or source.duplicated(['arm',*KEY]).any():
        raise ValueError(f'{name}: unmatched or repeated source cases')
    evaluation = status['evaluation']
    if name.startswith('S05_'):
        blocks = ['aligned']
    elif name.startswith(('S07_', 'S41_')):
        blocks = ['issue']
    elif name.startswith(('S16_', 'S18_', 'S19_', 'S20_', 'S22_heapo')):
        blocks = ['station','heat_pump_type','issue']
    elif name.startswith('S23_'):
        blocks = ['station','usage','issue']
    elif evaluation['kind'] == 'domain' or name.startswith(('S43_','S12_bdg2_diverse_')):
        blocks = ['station','issue']
    else:
        blocks = ['object_id']
    balance = source.groupby([*blocks,'arm']).size().unstack(fill_value=0)
    if not balance.iloc[:,0].equals(balance.iloc[:,1]):
        raise ValueError(f'{name}: source blocks differ')


def prepare_effects(name, status, by_home, target_keys):
    evaluation = status['evaluation']
    arms = list(status['source_day_budgets'])
    by_site, records = [], []
    for (method,history,weather,group), side in by_home[by_home.method.ne('profile')].groupby(
            ['method','history','weather','group']):
        if evaluation['kind'] == 'domain':
            exposed = group
            control = next(a for a in arms if a != group)
            focus = True
        else:
            exposed = evaluation.get('exposed_arm', evaluation['event'])
            control = evaluation.get('control_arm', evaluation.get('control'))
            focus = group == evaluation['event']
        paired = side.pivot(index=['station','object_id'],columns='training',values=['mae','nmae','bias','hours'])
        x, y = (paired['mae'][arm] for arm in (control,exposed))
        sign = x-y
        n = len(x)
        reduced_denominator = y.sum()-y
        loo = ((sign.sum()-sign)/reduced_denominator.where(reduced_denominator.gt(0)))*100 if n > 1 else pd.Series(dtype=float)
        target = target_keys[target_keys.group.eq(group)]
        nmae = paired['nmae']
        effect = (x.mean()/y.mean()-1)*100 if y.mean()>0 else None
        base = dict(case=name,scenario=name[:3],method=method,history=int(history),weather=bool(weather),target_group=group,
                    focus=focus, control_arm=control,exposed_arm=exposed)
        records.append({**base,'mae_control':x.mean(),'mae_exposed':y.mean(),'penalty_pct':effect,
            'nmae_control':nmae[control].mean(),'nmae_exposed':nmae[exposed].mean(),
            'median_home_delta':sign.median(),'p90_control':x.quantile(.9),'p90_exposed':y.quantile(.9),
            'bias_control':paired['bias'][control].mean(),'bias_exposed':paired['bias'][exposed].mean(),
            'positive_homes':int(sign.gt(0).sum()),'homes':n,'sites':side.station.nunique(),
            'target_dates':target.issue.nunique(),'hours':int(paired['hours'][control].sum()),
            'loo_min_pct':loo.min(),'loo_max_pct':loo.max()})
        for station in x.index.get_level_values('station').unique():
            a,b = x.loc[station],y.loc[station]
            by_site.append({**base,'station':station,'homes':len(a),'mae_control':a.mean(),'mae_exposed':b.mean(),
                'penalty_pct':100*(a.mean()/b.mean()-1) if b.mean()>0 else None,'positive_homes':int((a>b).sum())})
    return records,by_site


def verify_case(folder, status):
    name = folder.name
    path = RUN / name / 'predictions.parquet'
    if digest_file(path) != status['predictions_sha256']:
        raise ValueError(f'{name}: predictions changed')
    source = pd.read_csv(folder/'source_issues.csv')
    targets = pd.read_csv(folder/'target_issues.csv',parse_dates=['issue'])
    check_budgets(name,source,status)
    if set(source.object_id) & set(targets.object_id) or targets.duplicated(KEY).any():
        raise ValueError(f'{name}: overlapping source and target households')
    expected = targets.loc[targets.index.repeat(24), KEY+['station','group']].reset_index(drop=True)
    expected['target_time'] = expected.issue + pd.to_timedelta(np.tile(np.arange(24),len(targets)),unit='h')
    forecasts = pd.read_parquet(path)
    identity = list(expected.columns)
    assert len(expected)==status['target_hours']
    assert np.isfinite(forecasts[['prediction',ENERGY]]).all().all()
    expected_values = None
    for _, part in forecasts.groupby(CONFIG):
        saved = part[identity].reset_index(drop=True)
        for col in ['issue','target_time']:
            if expected[col].dt.tz is not None:
                saved[col]=saved[col].dt.tz_convert(expected[col].dt.tz)
        pd.testing.assert_frame_equal(saved,expected,check_dtype=False)
        actual = part[ENERGY].to_numpy()
        if expected_values is None:
            expected_values = actual
        else:
            np.testing.assert_array_equal(actual,expected_values)
    delta = forecasts.prediction-forecasts[ENERGY]
    np.testing.assert_allclose(delta,forecasts.error,rtol=0,atol=1e-12)
    np.testing.assert_allclose(delta.abs(),forecasts.absolute,rtol=0,atol=1e-12)
    index = [*CONFIG,'group','object_id','station']
    by_home = forecasts.assign(absolute=delta.abs()).groupby(index,as_index=False).agg(
        mae=('absolute','mean'),bias=('error','mean'),mean_load=(ENERGY,'mean'),hours=(ENERGY,'size'))
    by_home['nmae'] = by_home.mae / by_home.mean_load.where(by_home.mean_load.gt(0))
    saved_stats = pd.read_csv(folder/'by_home.csv').sort_values(index).reset_index(drop=True)
    pd.testing.assert_frame_equal(by_home[saved_stats.columns],saved_stats,rtol=1e-10,atol=1e-11,check_dtype=False)
    valid_configs = forecasts[CONFIG].drop_duplicates()
    assert valid_configs.method.ne('profile').sum()==status['fits']
    effects, sites = prepare_effects(name,status,by_home,targets)
    return effects,sites,len(valid_configs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true',help='Verify the finished cases while other batches complete.')
    args = parser.parse_args()
    verify_feature_timing()
    if not args.partial:
        verify_repeat_designs()
    found, effects, sites = [], [], []
    for file in sorted(REPORT.glob('*/status.json')):
        status = read(file)
        folder = file.parent
        if status['state'] == 'complete':
            e,s,n = verify_case(folder,status)
            effects.extend(e)
            sites.extend(s)
            found.append(dict(case=folder.name, state='verified', fits=status['fits'], configurations=n,
                target_hours=status['target_hours'], homes=status['target_objects'], dates=status['target_dates']))
            print(f'{folder.name}: verified {n} configurations',flush=True)
        else:
            found.append(dict(case=folder.name,state=status['state'],reason=status.get('reason',''),fits=0))
    suffix = '_partial' if args.partial else ''
    checks = pd.DataFrame(found)
    pd.DataFrame(effects).to_csv(REPORT/f'effects{suffix}.csv',index=False)
    pd.DataFrame(sites).to_csv(REPORT/f'effects_by_site{suffix}.csv',index=False)
    checks.to_csv(REPORT/f'run_index{suffix}.csv',index=False)
    write(REPORT/f'verification{suffix}.json',dict(verified_cases=int(checks.state.eq('verified').sum()),
        unsupported_cases=int(checks.state.eq('insufficient_support').sum()), model_fits=int(checks.fits.sum()),
        forecast_configurations=int(checks.configurations.sum()),paired_source_blocks_verified=True,
        target_grid_and_labels_verified=True,mae_and_nmae_recomputed=True,causal_feature_boundary_verified=True,
        repeat_target_cohorts_disjoint=not args.partial,area_ablation_exact_target_grid=not args.partial))


if __name__ == '__main__':
    main()
