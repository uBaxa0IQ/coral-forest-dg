"""Rebuild the target grid, source budgets and metric tables from saved artifacts."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, read, write

REPORT = ROOT.parent / 'vkr/results/eweld_heat_v1'
SUPPORT = ROOT.parent / 'vkr/results/shift_support_v1'
KEYS = ['object_id', 'issue', 'target_time']
CONFIGURATION = ['method', 'weather', 'seed', 'training']
HOT, ORDINARY = 'publisher_heat', 'no_heat_label'


def verify_source(issues, integrity):
    source = issues[issues.role.eq('source')]
    pairs = pd.read_csv(REPORT / 'source_day_pairs.csv', parse_dates=['hot_issue', 'ordinary_issue'])
    unmatched = pd.read_csv(REPORT / 'unmatched_hot_source_days.csv', parse_dates=['hot_issue'])
    hot, ordinary = pairs.hot_issue.dt.tz_convert('Asia/Shanghai'), pairs.ordinary_issue.dt.tz_convert('Asia/Shanghai')
    if (not hot.is_unique or not ordinary.is_unique or not unmatched.hot_issue.is_unique
            or (hot.dt.year != ordinary.dt.year).any()
            or ((hot.dt.dayofweek >= 5) != (ordinary.dt.dayofweek >= 5)).any()):
        raise ValueError('Invalid source matching structure')
    observed = set(source.loc[source.regime.eq(HOT), 'issue'])
    if set(hot) & set(unmatched.hot_issue) or set(hot) | set(unmatched.hot_issue) != observed:
        raise ValueError('Unaccounted hot source dates')
    dates = source.groupby('issue')
    base = source[source.regime.eq(ORDINARY) & ~source.issue.isin(ordinary)]
    budgets = base.groupby('object_id').size().to_dict()
    exposure = 0
    for i, (hot_day, ordinary_day) in enumerate(zip(hot, ordinary)):
        left, right = dates.get_group(hot_day), dates.get_group(ordinary_day)
        common = set(left.object_id) & set(right.object_id)
        distance = abs(hot_day - ordinary_day).days
        if (not left.regime.eq(HOT).all() or not right.regime.eq(ORDINARY).all() or distance > 30
                or distance != pairs.distance_days.iat[i] or len(common) != pairs.common_meters.iat[i] or not common):
            raise ValueError(f'Incorrect source match on {hot_day}')
        for meter in common:
            budgets[meter] = budgets.get(meter, 0) + 1
        exposure += len(common)
    if (budgets != integrity['by_source_meter_days'] or exposure != integrity['exposure_meter_days']
            or len(base) != integrity['common_meter_days'] or sum(budgets.values()) * 24 != integrity['train_rows_per_arm']
            or len(pairs) != integrity['matched_hot_days'] or len(unmatched) != integrity['unmatched_hot_days']):
        raise ValueError('Source budgets did not reproduce')


def target_outcomes(issues, panel_path):
    targets = issues[issues.role.eq('target_development')]
    hourly = targets.loc[targets.index.repeat(24), ['object_id', 'issue', 'regime']].reset_index(drop=True)
    hourly['target_time'] = hourly.issue + pd.to_timedelta(np.tile(np.arange(24), len(targets)), unit='h')
    panel = pd.read_parquet(panel_path, columns=['object_id', 'timestamp', 'energy_kwh'],
                            filters=[('object_id', 'in', sorted(targets.object_id.unique()))])
    energy = panel.rename(columns={'timestamp': 'target_time', 'energy_kwh': 'y'})
    hourly = hourly.merge(energy, on=['object_id', 'target_time'], how='left', validate='one_to_one')
    if not np.isfinite(hourly.y).all():
        raise ValueError('Missing expected target labels')
    return hourly.sort_values(KEYS).reset_index(drop=True)


def main():
    integrity = read(REPORT / 'integrity.json')
    predictions_path = ROOT / 'runs/eweld_heat_v1/predictions.parquet'
    split = read(SUPPORT / 'followup_splits.json')['eweld']
    panel = read(SUPPORT / 'eweld_summary.json')['panel']
    for path, checksum in [(predictions_path, integrity['predictions_sha256']),
                           (ROOT / split['path'], split['sha256']), (ROOT / panel['file'], panel['sha256'])]:
        if digest_file(path) != checksum:
            raise ValueError(f'Changed artifact: {path.name}')
    issues = pd.read_parquet(ROOT / split['path'])
    verify_source(issues, integrity)
    expected = target_outcomes(issues, ROOT / panel['file'])
    predictions = pd.read_parquet(predictions_path)
    columns = KEYS + ['regime', 'y']
    variants = set(product(['catboost', 'lightgbm'], [True, False], [29, 73, 412], ['no_heat', 'with_heat']))
    variants.update({('profile', False, 0, 'naive'), ('ridge', True, 0, 'no_heat'), ('ridge', True, 0, 'with_heat')})
    observed = set(predictions[CONFIGURATION].drop_duplicates().itertuples(index=False, name=None))
    if variants != observed or len(expected) != integrity['target_rows'] or not np.isfinite(predictions.prediction).all():
        raise ValueError('Missing variants or invalid forecasts')
    for _, part in predictions.groupby(CONFIGURATION):
        pd.testing.assert_frame_equal(part[columns].sort_values(KEYS).reset_index(drop=True), expected[columns], check_dtype=False)
    recalculated = predictions.prediction - predictions.y
    np.testing.assert_allclose(predictions.error, recalculated, rtol=0, atol=1e-12)
    np.testing.assert_allclose(predictions.absolute, recalculated.abs(), rtol=0, atol=1e-12)
    groups = CONFIGURATION + ['regime']
    by_meter = predictions.assign(error=recalculated, absolute=recalculated.abs()).groupby(groups + ['object_id'])
    stats = by_meter.agg(mae=('absolute', 'mean'), bias=('error', 'mean'), hours=('y', 'size'))
    actual = stats.groupby(groups).agg(mae=('mae', 'mean'), bias=('bias', 'mean'), hours=('hours', 'sum'), meters=('mae', 'size'))
    reported = pd.read_csv(REPORT / 'summary.csv').set_index(groups).sort_index()[actual.columns]
    pd.testing.assert_frame_equal(actual, reported, rtol=0, atol=1e-12, check_dtype=False)
    labels = expected.groupby(['regime', 'object_id']).y.agg(mean_load='mean', hours='size')
    labels.groupby('regime').agg(mean_load=('mean_load', 'mean'), hours=('hours', 'sum'), meters=('hours', 'size')).to_csv(
        REPORT / 'target_regimes.csv')
    write(REPORT / 'independent_check.json', dict(variants=len(variants), target_rows_per_variant=len(expected),
        identical_target_hours_and_values=True, paired_source_budgets_recomputed=True, mae_and_bias_recomputed=True))
    print(f'Verified source budgets, {len(variants)} forecasts on the same {len(expected)} hours, MAE and bias.')


if __name__ == '__main__':
    main()
