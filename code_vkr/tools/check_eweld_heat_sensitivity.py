"""Check meter influence and a supplementary Ridge fit in physical units."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_eweld_heat_pilot import (
    FEATURES, HOT, KEY, REPORT, WEATHER, feature_frame, load_inputs, paired_source,
)


def main():
    comparison = pd.read_csv(REPORT / 'paired_by_meter.csv').query('regime == @HOT')
    groupings = ['method', 'weather', 'object_id']
    meters = comparison.groupby(groupings)[['no_heat', 'with_heat', 'gain']].mean()
    totals = meters.groupby(level=['method', 'weather']).transform('sum')
    remaining = totals - meters
    meters.assign(gain_pct_without_meter=100 * remaining.gain / remaining.no_heat).to_csv(
        REPORT / 'leave_one_meter_out.csv')

    keys, panel, weather, _ = load_inputs()
    versions, _, _, _ = paired_source(keys)
    data = feature_frame(keys, panel, weather)
    data['log_scale'] = np.log1p(data.scale)
    source = data[data.role.eq('source')].set_index(KEY).sort_index()
    target = data[data.role.eq('target_development')].copy()
    target.groupby(['regime', 'object_id']).y.agg(hours='size', nonzero=lambda y: (y > 0).sum(),
        mean_load='mean', max_load='max').to_csv(REPORT / 'target_meter_support.csv')
    columns = FEATURES + WEATHER
    results = []
    for mode, train_keys in versions.items():
        train = source.loc[train_keys]
        fit = make_pipeline(StandardScaler(), Ridge(alpha=10))
        fit.fit(train[columns], train.y - train.profile)
        prediction = np.maximum(target.profile + fit.predict(target[columns]), 0)
        error = prediction - target.y
        by_meter = target.assign(error=error, absolute=error.abs()).groupby(['regime', 'object_id']).agg(
            mae=('absolute', 'mean'), bias=('error', 'mean'))
        results.append(by_meter.groupby('regime').mean().reset_index().assign(training=mode))
    outcome = pd.concat(results, ignore_index=True)
    outcome.to_csv(REPORT / 'ridge_raw_scale_sensitivity.csv', index=False)
    print(outcome.to_string(index=False))


if __name__ == '__main__':
    main()
