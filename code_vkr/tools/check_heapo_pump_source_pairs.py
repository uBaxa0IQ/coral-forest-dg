"""Stress-test the short-history result by dropping each matched source pair."""
import numpy as np
import pandas as pd

from run_heapo_pump_pilot import (
    KEY, PURE, REPORT, arm_data, feature_frame, fit_predict, load_inputs, source_floor,
)


def main():
    keys, panel, _ = load_inputs()
    frame = feature_frame(keys, panel)
    source = frame[frame.role.eq('source')].set_index(KEY).sort_index()
    target = frame[frame.role.eq('target_development')]
    matched = pd.read_csv(REPORT / 'source_matches.csv', parse_dates=['issue'])
    tuned = pd.read_csv(REPORT / 'source_tuning.csv').query('history_hours == 24 and weather')
    best = tuned.groupby(['method', 'depth', 'trees']).mae.mean().sort_values()
    rows = []
    for omitted in sorted(matched.pair.unique()):
        reduced = matched[matched.pair.ne(omitted)]
        train = {arm: arm_data(source, reduced, arm) for arm in PURE}
        floor = source_floor(train, 24)
        for method in ('lightgbm', 'catboost'):
            depth, trees = best.loc[method].idxmin()
            for arm, data in train.items():
                prediction = fit_predict(data, target, method, 24, True, (depth, trees), 412, floor)
                error = abs(target.y.to_numpy() - prediction)
                per_home = target.assign(error=error).groupby(['group', 'object_id']).error.mean()
                macro = per_home.groupby('group').mean()
                if not np.isfinite(macro).all() or len(data) != len(reduced) * 24:
                    raise ValueError('Invalid sensitivity result')
                for pump, mae in macro.items():
                    rows.append(dict(excluded_source_pair=omitted, method=method, group=pump,
                        arm='same' if arm == pump else 'other', mae=mae, training_hours=len(data)))
    data = pd.DataFrame(rows)
    result = data.pivot(index=['excluded_source_pair', 'method', 'group', 'training_hours'], columns='arm', values='mae')
    result.assign(penalty_pct=(result.other / result.same - 1) * 100).to_csv(REPORT / 'leave_one_source_pair_out.csv')
    print(f'Fit {len(rows) // 2} ordinary boosters with one source pair omitted.')


if __name__ == '__main__':
    main()
