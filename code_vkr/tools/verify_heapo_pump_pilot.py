"""Audit matched budgets, target outcomes, time limits and metrics for S17."""
from itertools import product

import numpy as np
import pandas as pd

from run_heapo_pump_pilot import REPORT, ROOT, RUN, SUPPORT, digest_file, feature_frame, input_matrix, read, write

KEY = ['object_id', 'issue', 'target_time']
CONFIG = ['method', 'history_hours', 'weather', 'seed', 'training']
PURE = ['air-source', 'ground-source']


def verify_matching(issues, integrity):
    source = issues[issues.role.eq('source')]
    matches = pd.read_csv(REPORT / 'source_matches.csv', parse_dates=['issue'])
    pairs = matches[['station', 'pair', 'air', 'ground']].drop_duplicates()
    if pairs[['air', 'ground', 'pair']].nunique().ne(len(pairs)).any() or matches.duplicated(['pair', 'issue']).any():
        raise ValueError('A source household or date was used twice')
    dates = source.groupby(['station', 'object_id', 'group']).issue.agg(set)
    for (station, air, ground), rows in matches.groupby(['station', 'air', 'ground']):
        common = dates.loc[(station, air, PURE[0])] & dates.loc[(station, ground, PURE[1])]
        if set(rows.issue) != common or not (rows.mixed.eq(air) | rows.mixed.eq(ground)).all():
            raise ValueError('Source pair does not contain exactly the common dates')
        if abs(rows.mixed.eq(air).sum() - rows.mixed.eq(ground).sum()) > 1:
            raise ValueError('The mixed cohort is unbalanced within a pair')
    for name, column in [(PURE[0], 'air'), (PURE[1], 'ground'), ('mixed', 'mixed')]:
        if (matches.duplicated([column, 'issue']).any() or 24 * len(matches) != integrity['train_rows_per_arm'][name]
                or matches[column].nunique() != integrity['source_homes'][name]):
            raise ValueError(f'Incorrect source budget for {name}')


def verify_history(issues, panel):
    key = issues[issues.role.eq('target_development')].iloc[[0]]
    issue, station, home = key.iloc[0][['issue', 'station', 'object_id']]
    single = panel[panel.object_id.eq(home)].copy()
    original = feature_frame(key, single)
    guard = issue - pd.Timedelta(hours=1)
    single.loc[single.timestamp.ge(guard), ['energy_kwh', 'temperature_observed_c']] += 100
    changed = feature_frame(key, single)
    pd.testing.assert_frame_equal(original.drop(columns='y'), changed.drop(columns='y'))
    np.testing.assert_allclose(changed.y - original.y, np.full(24, 100))
    assert station == original.station.iat[0]
    single.loc[single.timestamp.lt(issue - pd.Timedelta(hours=25)), 'energy_kwh'] += 100
    older = feature_frame(key, single)
    before, *old_arrays = input_matrix(changed, 24, True, .05)
    after, *new_arrays = input_matrix(older, 24, True, .05)
    pd.testing.assert_frame_equal(before, after)
    for past, new in zip(old_arrays, new_arrays):
        np.testing.assert_array_equal(past, new)
    if np.array_equal(input_matrix(changed, 168, True, .05)[1], input_matrix(older, 168, True, .05)[1]):
        raise ValueError('Perturbation failed to change the weekly anchor')


def main():
    panel_row = read(SUPPORT / 'heapo_summary.json')['panel']
    split = read(SUPPORT / 'followup_splits.json')['heapo']
    integrity = read(REPORT / 'integrity.json')
    predictions_path = RUN / 'predictions.parquet'
    for path, checksum in [(ROOT / panel_row['file'], panel_row['sha256']), (ROOT / split['path'], split['sha256']),
                           (predictions_path, integrity['predictions_sha256'])]:
        if digest_file(path) != checksum:
            raise ValueError(f'Changed artifact: {path.name}')
    issues = pd.read_parquet(ROOT / split['path'])
    verify_matching(issues, integrity)
    target = issues[issues.role.eq('target_development')]
    panel = pd.read_parquet(ROOT / panel_row['file'], filters=[('object_id', 'in', target.object_id.unique().tolist())])
    verify_history(issues, panel)
    expected = target.loc[target.index.repeat(24), ['object_id', 'issue', 'group', 'station']].reset_index(drop=True)
    expected['target_time'] = expected.issue + pd.to_timedelta(np.tile(np.arange(24), len(target)), unit='h')
    values = panel[['object_id', 'timestamp', 'energy_kwh']].rename(columns={'timestamp': 'target_time', 'energy_kwh': 'y'})
    expected = expected.merge(values, on=['object_id', 'target_time'], how='left', validate='one_to_one').sort_values(KEY)
    columns = KEY + ['group', 'station', 'y']
    if len(expected) != integrity['target_rows'] or not np.isfinite(expected.y).all():
        raise ValueError('Expected targets are incomplete')
    predictions = pd.read_parquet(predictions_path)
    arms = [*PURE, 'mixed']
    variants = {(m, h, w, s, a) for (h, w), m, s, a in product([(168, True), (168, False), (24, True)],
                ['lightgbm', 'catboost'], [29, 73, 412], arms)}
    variants.update({('profile', h, False, 0, 'naive') for h in [24, 168]})
    variants.update({('ridge', 168, True, 0, a) for a in arms})
    if set(predictions[CONFIG].drop_duplicates().itertuples(index=False, name=None)) != variants:
        raise ValueError('Missing forecast configurations')
    if not np.isfinite(predictions.prediction).all():
        raise ValueError('Nonfinite forecast')
    for _, configuration in predictions.groupby(CONFIG):
        pd.testing.assert_frame_equal(configuration[columns].sort_values(KEY).reset_index(drop=True),
                                      expected[columns].reset_index(drop=True), check_dtype=False)
    error = predictions.prediction - predictions.y
    np.testing.assert_allclose(error, predictions.error, rtol=0, atol=1e-12)
    np.testing.assert_allclose(error.abs(), predictions.absolute, rtol=0, atol=1e-12)
    by_house = predictions.assign(absolute=error.abs()).groupby(CONFIG + ['group', 'object_id']).agg(
        mae=('absolute', 'mean'), mean_load=('y', 'mean'))
    by_house['nmae'] = by_house.mae / by_house.mean_load.where(by_house.mean_load.gt(0))
    computed = by_house.groupby(CONFIG + ['group'])[['mae', 'nmae']].mean()
    summary = pd.read_csv(REPORT / 'summary.csv').set_index(CONFIG + ['group']).sort_index()
    pd.testing.assert_frame_equal(computed, summary[computed.columns], rtol=0, atol=1e-12, check_dtype=False)
    expected.groupby(['station', 'group', 'object_id']).agg(hours=('y', 'size'), mean_load=('y', 'mean'),
        first=('issue', 'min'), last=('issue', 'max')).to_csv(REPORT / 'target_support.csv')
    write(REPORT / 'independent_check.json', dict(configurations=len(variants), targets_per_configuration=len(expected),
        exact_target_hours_and_values=True, source_budget_and_coverage_reconstructed=True, mae_and_nmae_recomputed=True,
        tested_issue_cutoff_and_short_history=True))
    print(f'Verified {len(variants)} configurations on {len(expected)} target hours, source budgets and feature cutoffs.')


if __name__ == '__main__':
    main()
