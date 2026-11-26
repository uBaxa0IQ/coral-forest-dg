"""Run the paired S33 OrtsNetz development pilot on the fixed issue keys."""
from pathlib import Path
import sys
import time

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, now, read, write

DATA = ROOT / 'data'
RESULTS = ROOT.parent / 'vkr/results'
REPORT = RESULTS / 'ortsnetz_cold_v1'
RUN = ROOT / 'runs/ortsnetz_cold_v1'
SEEDS = (29, 73, 412)
ZONE = 'Europe/Zurich'
EQUIPMENT = ['ewh', 'hp', 'hp_wh', 'direct_heating', 'storage_heating']
LOAD = [f'lag{day}' for day in range(1, 8)] + ['profile', 'recent', 'mean24', 'std24', 'mean168', 'std168']
WEATHER = ['temp_recent', 'temp_mean24', 'temp_mean168', 'temp_fraction168', 'degree_hours24', 'degree_hours168',
           'temp_lag_hour', 'temp_below_3', 'temp_below_0']
CALENDAR = ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'weekend']
FEATURES = LOAD + ['log_scale', 'lag1_missing'] + CALENDAR + EQUIPMENT


def load_inputs():
    support = read(RESULTS / 'shift_support_v1/ortsnetz_summary.json')
    keys_path = ROOT / support['development_issue_file']
    energy_path = ROOT / support['existing_panel']
    weather_path = DATA / 'ortsnetz/weather_klo_2023_2024.parquet'
    cohort_path = RESULTS / 'ortsnetz_regime_audit_v1/cohort.csv'
    expected = {
        keys_path: support['development_issue_sha256'],
        energy_path: read(RESULTS / 'ortsnetz_regime_audit_v1/summary.json')['development_panel_sha256'],
        weather_path: support['weather_sha256'],
    }
    for path, checksum in expected.items():
        if digest_file(path) != checksum:
            raise ValueError(f'Changed input: {path.name}')
    keys = pd.read_parquet(keys_path)
    if keys.duplicated(['object_id', 'issue']).any():
        raise ValueError('Repeated issue key')
    source, target = (keys[keys.role.eq(role)] for role in ['source', 'target_development'])
    if set(source.object_id) & set(target.object_id) or source.issue.max() >= target.issue.min():
        raise ValueError('Source and target overlap')
    cohort = pd.read_csv(cohort_path).set_index('meter', verify_integrity=True)
    used = cohort.loc[keys.object_id.unique()]
    if used.reserved.any() or not used.scheme.eq('ripple_reference').all():
        raise ValueError('Invalid pilot cohort')
    panel = pd.read_parquet(energy_path, filters=[('meter', 'in', list(used.index))])
    weather = pd.read_parquet(weather_path).set_index('timestamp_utc').temperature_c.asfreq('h')
    hashes = {path.name: sha for path, sha in expected.items()}
    for path in [cohort_path, Path(__file__), ROOT.parent / 'vkr/ortsnetz_cold_pilot_protocol.md', ROOT / 'uv.lock']:
        hashes[path.name] = digest_file(path)
    return keys, panel, weather, used, hashes


def features(keys, panel, weather, cohort):
    pieces = []
    leads = np.arange(24)
    weather = weather.reindex(pd.date_range(weather.index.min()-pd.Timedelta(hours=168), weather.index.max(), freq='h'))
    for meter, rows in keys.groupby('object_id'):
        rows = rows.sort_values('issue')
        energy = panel[panel.meter.eq(meter)].set_index('timestamp_utc').y.sort_index().asfreq('h')
        issue = pd.DatetimeIndex(rows.issue)
        y_index = energy.index.get_indexer(issue)
        temp_index = weather.index.get_indexer(issue)
        if (y_index < 169).any() or (y_index + 23 >= len(energy)).any() or (temp_index < 169).any():
            raise ValueError(f'Issue outside the available grid: {meter}')
        history = energy.to_numpy()[y_index[:, None] + np.arange(-169, -1)]
        temp = weather.to_numpy()[temp_index[:, None] + np.arange(-169, -1)]
        target = energy.to_numpy()[y_index[:, None] + leads]
        if not np.isfinite(history).all() or not np.isfinite(target).all() or not np.isfinite(temp[:, -24:]).all():
            raise ValueError(f'Incomplete required window: {meter}')
        np.testing.assert_allclose(temp[:, -24:].mean(axis=1), rows.weather_24h_c)
        when = pd.DatetimeIndex(issue.repeat(24) + pd.to_timedelta(np.tile(leads, len(issue)), unit='h'))
        local = when.tz_convert(ZONE)
        # Hourly lag at the final lead of day one is unavailable with the issue guard.
        offsets = leads[None, :] - 24 * np.arange(1, 8)[:, None]
        lag_values = history[:, np.minimum(offsets, -2) + 169]
        lag_values[:, 0, -1] = np.nan
        previous = np.where(np.isfinite(lag_values[:, 0, :]), lag_values[:, 0, :], lag_values[:, 1, :])
        anchored = np.nanmedian(lag_values, axis=1)
        repeat = lambda values: np.repeat(values, 24)
        frame = pd.DataFrame(dict(meter=meter, issue=issue.repeat(24), target_time=when,
            regime=repeat(rows.regime.to_numpy()), role=repeat(rows.role.to_numpy()), y=target.ravel(),
            previous=previous.ravel(), profile=anchored.ravel(), recent=repeat(history[:, -1]),
            scale=repeat(np.mean(history, axis=1)), mean24=repeat(history[:, -24:].mean(axis=1)),
            std24=repeat(history[:, -24:].std(axis=1)), mean168=repeat(history.mean(axis=1)),
            std168=repeat(history.std(axis=1)), temp_recent=repeat(temp[:, -1]),
            temp_fraction168=repeat(np.isfinite(temp).mean(axis=1)),
            temp_mean24=repeat(temp[:, -24:].mean(axis=1)), temp_mean168=repeat(np.nanmean(temp, axis=1)),
            degree_hours24=repeat(np.maximum(15-temp[:, -24:], 0).sum(axis=1)),
            degree_hours168=repeat(np.nanmean(np.maximum(15-temp, 0), axis=1)*168),
            temp_lag_hour=temp[:, np.minimum(leads-24, -2)+169].ravel(),
            temp_below_3=repeat(np.maximum(3-temp[:, -24:].mean(axis=1), 0)),
            temp_below_0=repeat(np.maximum(-temp[:, -24:].mean(axis=1), 0)),
            hour_sin=np.sin(2*np.pi*local.hour/24), hour_cos=np.cos(2*np.pi*local.hour/24),
            doy_sin=np.sin(2*np.pi*local.dayofyear/365.25), doy_cos=np.cos(2*np.pi*local.dayofyear/365.25),
            weekend=local.dayofweek >= 5, lag1_missing=np.tile(leads == 23, len(issue))))
        frame['temp_lag_hour'] = np.where(frame.lag1_missing, temp[:, leads-48+169].ravel(), frame.temp_lag_hour)
        frame['temp_lag_hour'] = frame.temp_lag_hour.fillna(frame.temp_recent)
        for day in range(1, 8):
            frame[f'lag{day}'] = previous.ravel() if day == 1 else lag_values[:, day-1, :].ravel()
        for column in EQUIPMENT:
            frame[column] = bool(cohort.at[meter, column])
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True)
    observed_features = [name for name in FEATURES + WEATHER if name != 'log_scale']
    if not np.isfinite(result[observed_features].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite model inputs')
    return result


def paired_source(keys):
    source = keys[keys.role.eq('source')]
    cold = pd.DatetimeIndex(source[source.regime.eq('extreme')].issue.unique()).sort_values()
    mild = pd.DatetimeIndex(source[source.regime.eq('ordinary')].issue.unique()).sort_values()
    distance = np.abs(cold.asi8[:, None] - mild.asi8[None, :]) / pd.Timedelta(days=1).value
    same_weekend = (cold.dayofweek.to_numpy()[:, None] >= 5) == (mild.dayofweek.to_numpy()[None, :] >= 5)
    eligible = same_weekend & (distance <= 45)
    i, j = linear_sum_assignment(np.where(eligible, distance, 1e6))
    if len(i) != len(cold) or not eligible[i, j].all():
        raise ValueError('No complete matching of cold source days')
    date_homes = source.groupby('issue').object_id.agg(set)
    pairs, cold_keys, mild_keys = [], [], []
    for a, b in zip(cold[i], mild[j]):
        homes = sorted(date_homes[a] & date_homes[b])
        pairs.append(dict(cold_issue=a, moderate_issue=b, distance_days=(abs(a-b)).days, common_homes=len(homes)))
        cold_keys.extend((meter, a) for meter in homes)
        mild_keys.extend((meter, b) for meter in homes)
    base = source[source.regime.eq('ordinary') & ~source.issue.isin(mild[j])]
    common = list(zip(base.object_id, base.issue))
    return dict(moderate=common + mild_keys, with_cold=common + cold_keys), pd.DataFrame(pairs)


def matrix(frame, floor, weather):
    scale = frame.scale.to_numpy().clip(min=floor)
    cols = FEATURES + (WEATHER if weather else [])
    result = frame.reindex(columns=cols).copy()
    result['log_scale'] = np.log1p(scale)
    result[LOAD] = result[LOAD].to_numpy()/scale[:, None]
    return result.to_numpy(dtype='float32'), scale


def fit_predict(train, target, method, spec, seed, weather, floor):
    X, scale = matrix(train, floor, weather)
    T, target_scale = matrix(target, floor, weather)
    y = (train.y.to_numpy()-train.profile.to_numpy())/scale
    depth, trees = spec
    if method == 'ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    elif method == 'lightgbm':
        model = LGBMRegressor(n_estimators=trees, num_leaves=2**depth-1, max_depth=depth,
            learning_rate=.05, objective='regression_l1', min_child_samples=50,
            n_jobs=4, random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True)
    else:
        model = CatBoostRegressor(iterations=trees, depth=depth, learning_rate=.05, loss_function='MAE',
            thread_count=4, random_seed=seed, verbose=False, allow_writing_files=False)
    model.fit(X, y)
    model_input = pd.DataFrame(T, columns=model.feature_name_) if method == 'lightgbm' else T
    return np.maximum(target.profile.to_numpy()+model.predict(model_input)*target_scale, 0.)


def floor_for(frame):
    return max(.05, float(frame.drop_duplicates(['meter', 'issue']).scale.quantile(.05)))


def score(frame):
    groups = ['method', 'weather', 'seed', 'training', 'regime']
    by_house = frame.groupby(groups + ['meter'], as_index=False).agg(mae=('absolute', 'mean'), bias=('error', 'mean'))
    by_house.to_csv(REPORT / 'by_house.csv', index=False)
    by_house.groupby(groups, as_index=False).agg(mae=('mae', 'mean'), bias=('bias', 'mean'), houses=('meter', 'size')).to_csv(
        REPORT / 'summary.csv', index=False)
    compare = by_house.pivot(index=['method', 'weather', 'seed', 'regime', 'meter'], columns='training', values='mae')
    compare = compare.dropna(subset=['moderate', 'with_cold']).reset_index()
    compare['gain'] = compare.moderate - compare.with_cold
    compare.to_csv(REPORT / 'paired_houses.csv', index=False)
    by_day = frame.groupby(groups + ['issue'], as_index=False).agg(mae=('absolute', 'mean'), bias=('error', 'mean'))
    by_day.to_csv(REPORT / 'by_day.csv', index=False)
    cold = by_day[by_day.regime.eq('extreme')]
    dates = pd.DatetimeIndex(cold.issue.unique()).sort_values()
    episodes = pd.Series(np.r_[True, np.diff(dates.asi8) != pd.Timedelta(days=1).value].cumsum(), index=dates)
    comparison = cold.pivot(index=['method', 'weather', 'seed', 'issue'], columns='training', values='mae').dropna(
        subset=['moderate', 'with_cold']).reset_index()
    comparison['episode'] = comparison.issue.map(episodes)
    comparison['gain'] = comparison.moderate-comparison.with_cold
    comparison.groupby(['method', 'weather', 'seed', 'episode'], as_index=False).agg(first=('issue', 'min'),
        last=('issue', 'max'), days=('issue', 'size'), moderate=('moderate', 'mean'), with_cold=('with_cold', 'mean'),
        gain=('gain', 'mean')).to_csv(REPORT / 'paired_episodes.csv', index=False)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        write(REPORT / 'status.json', dict(state='preflight', updated_at=now()))
        keys, panel, weather, cohort, hashes = load_inputs()
        write(REPORT / 'inputs.json', hashes)
        versions, pairs = paired_source(keys)
        pairs.to_csv(REPORT / 'source_day_pairs.csv', index=False)
        frame = features(keys, panel, weather, cohort)
        source = frame[frame.role.eq('source')].set_index(['meter', 'issue']).sort_index()
        target = frame[frame.role.eq('target_development')].copy()
        train = {name: source.loc[keys].reset_index() for name, keys in versions.items()}
        left, right = train.values()
        if not left.groupby('meter').size().equals(right.groupby('meter').size()):
            raise ValueError('Paired source budgets differ')
        ordinary = source[source.regime.eq('ordinary')].reset_index()
        tune_homes = set(sorted(ordinary.meter.unique())[::4])
        tuning_train = ordinary[ordinary.issue.dt.month.le(6) & ~ordinary.meter.isin(tune_homes)]
        validation = ordinary[ordinary.issue.dt.month.ge(9) & ordinary.meter.isin(tune_homes)]
        if min(len(tuning_train), len(validation)) < 1000:
            raise ValueError('Insufficient source-only tuning data')
        floor = floor_for(ordinary)
        candidates = [(5, 230), (7, 400)]
        results, tuning = [], []
        key_columns = ['meter', 'issue', 'target_time', 'regime', 'y']

        def preserve(method, use_weather, seed, variant, predictions):
            out = target[key_columns].assign(method=method, weather=use_weather, seed=seed, training=variant,
                prediction=predictions, error=predictions-target.y.to_numpy())
            results.append(out.assign(absolute=out.error.abs()))

        for name in ['profile', 'previous']:
            preserve(name, False, 0, 'naive', target[name].to_numpy())
        for mode, learning in train.items():
            preserve('ridge', True, 0, mode, fit_predict(learning, target, 'ridge', (0, 0), 0, True, floor))
        for method in ['lightgbm', 'catboost']:
            for use_weather in [True, False]:
                evaluated = []
                for spec in candidates:
                    predicted = fit_predict(tuning_train, validation, method, spec, 412, use_weather, floor_for(tuning_train))
                    mae = float(pd.Series(abs(predicted-validation.y.to_numpy()), index=validation.meter).groupby(level=0).mean().mean())
                    evaluated.append((mae, spec))
                    tuning.append(dict(method=method, weather=use_weather, depth=spec[0], trees=spec[1], mae=mae))
                best = min(evaluated)[1]
                pd.DataFrame(tuning).to_csv(REPORT / 'source_tuning.csv', index=False)
                for seed in SEEDS:
                    for mode, learning in train.items():
                        write(REPORT / 'status.json', dict(state='running', method=method, weather=use_weather,
                             seed=seed, training=mode, updated_at=now()))
                        preserve(method, use_weather, seed, mode, fit_predict(learning, target, method, best, seed, use_weather, floor))
                print(f'{method} weather={use_weather} complete ({time.perf_counter()-started:.0f}s)', flush=True)
        predictions = pd.concat(results, ignore_index=True)
        path = RUN / 'predictions.parquet'
        predictions.to_parquet(path, index=False, compression='zstd')
        score(predictions)
        write(REPORT / 'integrity.json', dict(physical_rows={name: len(t) for name, t in train.items()},
            target_rows=len(target), source_tuning_fits=len(tuning), final_fits=len(results)-2, predictions_sha256=digest_file(path),
            target_meter_overlap=0, reserved_houses_used=0, duration_seconds=time.perf_counter()-started))
        write(REPORT / 'status.json', dict(state='complete', updated_at=now()))
    except BaseException as exc:
        write(REPORT / 'status.json', dict(state='failed', error=str(exc), updated_at=now()))
        raise


if __name__ == '__main__':
    main()
