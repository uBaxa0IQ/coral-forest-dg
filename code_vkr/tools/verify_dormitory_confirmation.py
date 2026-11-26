"""Reconstruct BDG2 prompts, raw outcomes, model selection and metrics."""
from itertools import product

import numpy as np
import pandas as pd

from run_dormitory_confirmation import ARMS, KEY, METHODS, REPORT, RUN, SEEDS, dataframe
from shift_screen import ROOT, digest_file, write
from vkr_energy.study.common import read


def verify_source(source, tuning, targets):
    if set(source.object_id) & set(targets.object_id) or set(tuning.object_id) & set(targets.object_id):
        raise ValueError('Target building in a source set')
    if (source.issue.dt.year.ne(2016).any() or tuning.issue.dt.year.ne(2016).any()
            or targets.issue.dt.year.ne(2017).any() or tuning.group.eq('Dormitory').any()):
        raise ValueError('Invalid time split or tuning domains')
    for _, rows in source.groupby(['station','issue']):
        left,right = (rows[rows.arm.eq(arm)] for arm in ARMS)
        common = set(left.object_id) & set(right.object_id)
        if (len(left) != 6 or len(right) != 6 or len(common) != 4 or left.group.eq('Dormitory').any()
                or not right.loc[~right.object_id.isin(common),'group'].eq('Dormitory').all()):
            raise ValueError('Invalid matched source block')
    for _, fold in tuning.groupby('proxy'):
        learning = fold[fold.role.eq('train')]
        validation = fold[fold.role.eq('validation')]
        if (learning.issue.max()>=validation.issue.min() or set(learning.object_id)&set(validation.object_id)
                or set(learning.group)&set(validation.group)):
            raise ValueError('Proxy leaked validation assets, time or group')


def verify_selection():
    trials = pd.read_csv(REPORT/'source_tuning.csv')
    relative = trials.mae / trials.proxy.map(trials[trials.method.eq('weekly_median')].set_index('proxy').mae)
    np.testing.assert_allclose(relative,trials.loss_ratio,rtol=1e-12,atol=1e-12)
    scores = trials.groupby(['method','depth','trees']).loss_ratio.mean().sort_values(kind='stable')
    selection = read(REPORT/'selected.json')
    assert selection['selected_outside_control'] == scores.index[0][0]
    assert all(selection['parameters'][method]==list(scores.loc[method].idxmin()) for method in METHODS)


def main():
    status = read(REPORT/'integrity.json')
    targets = dataframe(REPORT/'target_issues.csv')
    source = dataframe(REPORT/'source_issues.csv')
    tuning = dataframe(REPORT/'tuning_issues.csv')
    verify_source(source,tuning,targets)
    verify_selection()
    raw = ROOT/'data/bdg2/meters/raw/electricity.csv'
    target_ids = set(targets.object_id)
    signal = pd.read_csv(raw,usecols=lambda c:c=='timestamp' or c in target_ids,index_col='timestamp',parse_dates=True)
    hourly = targets.loc[targets.index.repeat(24),KEY+['station','cohort']].reset_index(drop=True)
    hourly['target_time'] = hourly.issue + pd.to_timedelta(np.tile(np.arange(24),len(targets)),unit='h')
    for index, rows in hourly.groupby('object_id'):
        hourly.loc[rows.index,'y'] = signal.loc[rows.target_time,index].to_numpy()
    path = RUN/'predictions.parquet'
    assert digest_file(path) == status['predictions_sha256']
    predictions = pd.read_parquet(path)
    configs = ['method','seed','training']
    naive = ('yesterday','last_week','weekly_median','daytype_median','local_ridge')
    expected = set(product(METHODS,SEEDS,ARMS)) | {(method,0,'naive') for method in naive}
    assert set(predictions[configs].drop_duplicates().itertuples(index=False,name=None)) == expected
    assert len(hourly)==status['target_hours'] and len(target_ids)==status['target_buildings']
    for _, rows in predictions.groupby(configs):
        pd.testing.assert_frame_equal(rows[hourly.columns].reset_index(drop=True),hourly,check_dtype=False)
    error = predictions.prediction-predictions.y
    np.testing.assert_allclose(error,predictions.error,atol=1e-12,rtol=0)
    np.testing.assert_allclose(error.abs(),predictions.absolute,atol=1e-12,rtol=0)
    results = predictions.assign(absolute=error.abs()).groupby(configs+['object_id']).absolute.mean().groupby(
        level=['method','training','object_id']).mean().groupby(level=['method','training']).mean()
    table = pd.read_csv(REPORT/'summary.csv').set_index(['method','training']).mae
    pd.testing.assert_series_equal(results,table,check_names=False,rtol=1e-11,atol=1e-11)
    write(REPORT/'independent_check.json',dict(target_rows_match_raw=True,configurations=len(expected),
        complete_disjoint_assets=True,exact_source_date_and_site_budgets=True,only_source_proxy_selection=True,
        aggregate_mae_recomputed=True))
    print(f'Verified {len(expected)} configurations on {len(hourly):,} raw target hours.')


if __name__ == '__main__':
    main()
