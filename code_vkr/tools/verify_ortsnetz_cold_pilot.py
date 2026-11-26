"""Audit saved target cases and summarize paired differences without refitting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, read, write

REPORT = ROOT.parent / 'vkr/results/ortsnetz_cold_v1'
SUPPORT = ROOT.parent / 'vkr/results/shift_support_v1'


def main():
    integrity = read(REPORT / 'integrity.json')
    path = ROOT / 'runs/ortsnetz_cold_v1/predictions.parquet'
    if digest_file(path) != integrity['predictions_sha256']:
        raise ValueError('Predictions changed')
    predictions = pd.read_parquet(path)
    keys = ['meter', 'issue', 'target_time']
    columns = keys + ['regime', 'y']
    support = read(SUPPORT / 'ortsnetz_summary.json')
    planned = pd.read_parquet(ROOT / support['development_issue_file']).query('role == "target_development"')
    planned = planned.rename(columns={'object_id': 'meter'})
    hourly = planned.loc[planned.index.repeat(24), ['meter', 'issue', 'regime']].reset_index(drop=True)
    hourly['target_time'] = hourly.issue + pd.to_timedelta(np.tile(np.arange(24), len(planned)), unit='h')
    hourly = hourly.sort_values(keys).reset_index(drop=True)
    energy = pd.read_parquet(ROOT / support['existing_panel'], columns=['meter', 'timestamp_utc', 'y'],
                             filters=[('meter', 'in', sorted(planned.meter.unique().tolist()))])
    hourly = hourly.merge(energy.rename(columns={'timestamp_utc': 'target_time'}), on=['meter', 'target_time'],
                          how='left', validate='many_to_one')
    if hourly.y.isna().any():
        raise ValueError('Missing expected target labels')
    variants = ['method', 'weather', 'seed', 'training']
    for _, part in predictions.groupby(variants):
        pd.testing.assert_frame_equal(part[columns].sort_values(keys).reset_index(drop=True), hourly[columns], check_dtype=False)
        np.testing.assert_allclose(part.error, part.prediction-part.y, rtol=0, atol=1e-12)
        np.testing.assert_allclose(part.absolute, np.abs(part.prediction-part.y), rtol=0, atol=1e-12)
    unique = predictions[variants].drop_duplicates()
    if len(unique) != 28 or not np.isfinite(predictions.prediction).all():
        raise ValueError('Missing variants or invalid forecasts')
    target_houses = predictions.groupby(variants + ['regime', 'meter'], as_index=False).absolute.mean()
    expected = pd.read_csv(REPORT / 'summary.csv').sort_values(variants + ['regime'])
    reconstructed = target_houses.groupby(variants + ['regime']).absolute.mean().reset_index().sort_values(variants + ['regime'])
    pd.testing.assert_frame_equal(reconstructed[variants + ['regime']].reset_index(drop=True),
                                  expected[variants + ['regime']].reset_index(drop=True))
    np.testing.assert_allclose(reconstructed.absolute, expected.mae, rtol=0, atol=1e-12)

    paired = predictions[predictions.training.ne('naive')].pivot(index=variants[:-1]+keys+['regime'],
                                                                 columns='training', values='absolute').reset_index()
    paired['gain'] = paired.moderate - paired.with_cold
    day = paired.issue.dt.tz_convert('Europe/Zurich').dt.tz_localize(None).dt.normalize()
    # Windows documented for pilot homes. These reference homes were not assigned pilot control.
    paired['period'] = np.select([day.le('2024-02-27'), day.between('2024-11-19', '2024-12-19')],
                                 ['winter_before_feb28', 'published_winter_pilot'], default='other_2024')
    by_period = paired.groupby(variants[:-1] + ['regime', 'period', 'issue']).gain.mean().reset_index()
    by_period.groupby(variants[:-1] + ['regime', 'period']).gain.agg(days='size', gain='mean').to_csv(
        REPORT / 'paired_by_period.csv')
    write(REPORT / 'independent_check.json', dict(variants=len(unique), target_hours_per_variant=len(hourly),
        identical_targets_and_observed_values=True, independently_recomputed_absolute_error=True))
    print('All 28 forecasts verified on the identical target rows.')


if __name__ == '__main__':
    main()
