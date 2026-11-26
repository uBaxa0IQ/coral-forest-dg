"""Run the paired EWELD S34 heat pilot on the frozen development issues."""
from pathlib import Path
import sys
import time
import zipfile

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_shift_support import series

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, now, read, write

VKR = ROOT.parent / 'vkr'
SUPPORT = VKR / 'results/shift_support_v1'
REPORT = VKR / 'results/eweld_heat_v1'
RUN = ROOT / 'runs/eweld_heat_v1'
ZONE = 'Asia/Shanghai'
HOT, ORDINARY = 'publisher_heat', 'no_heat_label'
SEEDS = (29, 73, 412)
CANDIDATES = ((5, 200), (7, 350))
LAGS = [f'lag{day}' for day in range(1, 8)]
LOAD = LAGS + ['profile', 'recent', 'mean24', 'std24', 'mean168', 'std168']
FEATURES = LOAD + ['log_scale', 'lag1_missing', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'weekend']
WEATHER = ['temp_recent', 'temp_mean24', 'temp_max24', 'temp_mean168', 'temp_coverage168',
           'temp_lag_hour', 'cooling_hours24', 'cooling_hours168', 'humidity_mean24', 'humidity_coverage24']
KEY = ['object_id', 'issue']
CONFIGURATION = ['method', 'weather', 'seed', 'training']
MODES = ('no_heat', 'with_heat')


def load_inputs():
    split = read(SUPPORT / 'followup_splits.json')['eweld']
    summary = read(SUPPORT / 'eweld_summary.json')
    keys_path = ROOT / split['path']
    panel_path = ROOT / summary['panel']['file']
    archive_path = ROOT / 'data/dataset_catalog_v1/EWELD_original.zip'
    expected = {keys_path: split['sha256'], panel_path: summary['panel']['sha256'],
                archive_path: summary['archive_sha256']}
    if any(digest_file(path) != sha for path, sha in expected.items()):
        raise ValueError('EWELD input checksum mismatch')
    keys = pd.read_parquet(keys_path)
    source = keys[keys.role.eq('source')]
    target = keys[keys.role.eq('target_development')]
    if (keys.duplicated(KEY).any() or len(source) + len(target) != len(keys)
            or set(source.object_id) & set(target.object_id) or source.issue.max() >= target.issue.min()
            or not keys.regime.isin([HOT, ORDINARY]).all() or not keys.station.eq('CT2').all()
            or not keys.issue.dt.hour.eq(0).all() or keys.groupby('issue').regime.nunique().max() != 1):
        raise ValueError('Invalid split')
    panel = pd.read_parquet(panel_path, filters=[('sector', '==', 'L'), ('object_id', 'in', list(keys.object_id.unique()))])
    with zipfile.ZipFile(archive_path) as archive:
        raw = pd.read_csv(archive.open('EWELD/Weather Data/W2.csv'), usecols=['Time', 'Temperature(F)', 'Humidity(%)'])
    quarters = (series(raw, 'Time', 'Temperature(F)', ZONE) - 32) * 5 / 9
    hourly = quarters.resample('h')
    humidity = series(raw, 'Time', 'Humidity(%)', ZONE)
    humidity = humidity.where(humidity.between(0, 100)).resample('h')
    weather = pd.DataFrame(dict(temp=hourly.max().where(hourly.count().eq(4)),
                                humidity=humidity.mean().where(humidity.count().eq(4))))
    hashes = {path.name: sha for path, sha in expected.items()}
    for path in [Path(__file__), VKR / 'eweld_heat_pilot_protocol.md', ROOT / 'uv.lock']:
        hashes[path.name] = digest_file(path)
    return keys, panel, weather, hashes


def paired_source(keys):
    source = keys[keys.role.eq('source')]
    hot, ordinary = (pd.DatetimeIndex(source[source.regime.eq(regime)].issue.unique()).sort_values()
                     for regime in (HOT, ORDINARY))
    meters_by_day = source.groupby('issue').object_id.agg(set)
    hot_day = hot.tz_localize(None).to_numpy(dtype='datetime64[D]').astype('int64')
    ordinary_day = ordinary.tz_localize(None).to_numpy(dtype='datetime64[D]').astype('int64')
    distance = abs(hot_day[:, None] - ordinary_day[None, :])
    same_year = hot.year.to_numpy()[:, None] == ordinary.year.to_numpy()[None, :]
    same_weekend = (hot.dayofweek.to_numpy()[:, None] >= 5) == (ordinary.dayofweek.to_numpy()[None, :] >= 5)
    eligible = same_year & same_weekend & (distance <= 30)
    for row, col in zip(*eligible.nonzero()):
        eligible[row, col] = bool(meters_by_day.at[hot[row]] & meters_by_day.at[ordinary[col]])
    # One missing match costs more than any possible total difference in matched distances.
    missing_cost = 30 * len(hot) + 1
    real_cost = np.where(eligible, distance, missing_cost * 2)
    rows, cols = linear_sum_assignment(np.concatenate([real_cost, np.full((len(hot), len(hot)), missing_cost)], axis=1))
    pairs, unmatched, hot_keys, ordinary_keys = [], [], [], []
    for row, col in zip(rows, cols):
        a = hot[row]
        if col >= len(ordinary):
            unmatched.append(dict(hot_issue=a, eligible_ordinary_days=int(eligible[row].sum()), meters=len(meters_by_day.at[a])))
            continue
        b = ordinary[col]
        common = sorted(meters_by_day.at[a] & meters_by_day.at[b])
        if not eligible[row, col] or not common:
            raise ValueError('Invalid source day match')
        pairs.append(dict(hot_issue=a, ordinary_issue=b, distance_days=int(distance[row, col]), common_meters=len(common)))
        hot_keys.extend((meter, a) for meter in common)
        ordinary_keys.extend((meter, b) for meter in common)
    if not pairs:
        raise ValueError('No source exposure contrast')
    base = source[source.regime.eq(ORDINARY) & ~source.issue.isin([pair['ordinary_issue'] for pair in pairs])]
    common_keys = list(base[KEY].itertuples(index=False, name=None))
    unmatched_columns = ['hot_issue', 'eligible_ordinary_days', 'meters']
    return (dict(no_heat=common_keys + ordinary_keys, with_heat=common_keys + hot_keys), pd.DataFrame(pairs),
            pd.DataFrame(unmatched, columns=unmatched_columns), len(common_keys))


def feature_frame(keys, panel, weather):
    pieces = []
    leads = np.arange(24)
    offsets = leads[None, :] - 24 * np.arange(1, 8)[:, None]
    weather = weather.reindex(pd.date_range(weather.index.min() - pd.Timedelta(hours=169), weather.index.max(), freq='h'))
    for meter, rows in keys.groupby('object_id'):
        rows = rows.sort_values('issue')
        issue = pd.DatetimeIndex(rows.issue)
        energy = panel[panel.object_id.eq(meter)].set_index('timestamp').energy_kwh.sort_index().asfreq('h')
        yi, wi = energy.index.get_indexer(issue), weather.index.get_indexer(issue)
        if (yi < 169).any() or (yi + 23 >= len(energy)).any() or (wi < 169).any():
            raise ValueError(f'Issue outside available grid: {meter}')
        history = energy.to_numpy()[yi[:, None] + np.arange(-169, -1)]
        target = energy.to_numpy()[yi[:, None] + leads]
        temp = weather.temp.to_numpy()[wi[:, None] + np.arange(-169, -1)]
        humidity = weather.humidity.to_numpy()[wi[:, None] + np.arange(-25, -1)]
        if not np.isfinite(history).all() or not np.isfinite(target).all() or not np.isfinite(temp[:, -24:]).all():
            raise ValueError(f'Incomplete required window: {meter}')
        np.testing.assert_allclose(temp[:, -24:].max(axis=1), rows.weather_24h_c)
        same_hour = history[:, np.minimum(offsets, -2) + 169]
        # At the last lead, yesterday's same-hour value falls inside the guard.
        same_hour[:, 0, -1] = np.nan
        previous = np.where(np.isfinite(same_hour[:, 0, :]), same_hour[:, 0, :], same_hour[:, 1, :])
        profile = np.nanmedian(same_hour, axis=1)
        temp_offsets = np.where(leads == 23, leads - 48, leads - 24)
        temp_lag = temp[:, temp_offsets + 169]
        temp_lag = np.where(np.isfinite(temp_lag), temp_lag, temp[:, -1, None])
        humidity_count = np.isfinite(humidity).sum(axis=1)
        # Constant fallback for fully missing humidity, accompanied by its availability.
        humidity_mean = np.divide(np.nansum(humidity, axis=1), humidity_count,
                                  out=np.full(len(issue), 50.), where=humidity_count > 0)
        when = issue.repeat(24) + pd.to_timedelta(np.tile(leads, len(issue)), unit='h')
        local = when.tz_convert(ZONE)

        def repeated(values):
            return np.repeat(values, 24)

        frame = pd.DataFrame(dict(object_id=meter, issue=issue.repeat(24), target_time=when,
            regime=repeated(rows.regime.to_numpy()), role=repeated(rows.role.to_numpy()), y=target.ravel(),
            previous=previous.ravel(), profile=profile.ravel(), recent=repeated(history[:, -1]),
            scale=repeated(history.mean(axis=1)), mean24=repeated(history[:, -24:].mean(axis=1)),
            std24=repeated(history[:, -24:].std(axis=1)), mean168=repeated(history.mean(axis=1)),
            std168=repeated(history.std(axis=1)), temp_recent=repeated(temp[:, -1]),
            temp_mean24=repeated(temp[:, -24:].mean(axis=1)), temp_max24=repeated(temp[:, -24:].max(axis=1)),
            temp_mean168=repeated(np.nanmean(temp, axis=1)), temp_coverage168=repeated(np.isfinite(temp).mean(axis=1)),
            temp_lag_hour=temp_lag.ravel(), cooling_hours24=repeated(np.maximum(temp[:, -24:] - 24, 0).sum(axis=1)),
            cooling_hours168=repeated(np.nanmean(np.maximum(temp - 24, 0), axis=1) * 168),
            humidity_mean24=repeated(humidity_mean), humidity_coverage24=repeated(humidity_count / 24),
            hour_sin=np.sin(2 * np.pi * local.hour / 24), hour_cos=np.cos(2 * np.pi * local.hour / 24),
            doy_sin=np.sin(2 * np.pi * local.dayofyear / 365.25), doy_cos=np.cos(2 * np.pi * local.dayofyear / 365.25),
            weekend=local.dayofweek >= 5, lag1_missing=np.tile(leads == 23, len(issue))))
        frame[LAGS] = np.stack([previous] + [same_hour[:, i, :] for i in range(1, 7)], axis=-1).reshape(-1, 7)
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True)
    observed = [name for name in FEATURES if name != 'log_scale'] + WEATHER
    if not np.isfinite(result[observed].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite model inputs')
    return result


def floor_for(data):
    return max(.05, float(data.drop_duplicates(KEY).scale.quantile(.05)))


def model_input(data, floor, with_weather):
    scale = data.scale.to_numpy().clip(min=floor)
    columns = FEATURES + (WEATHER if with_weather else [])
    result = data.reindex(columns=columns).copy()
    result['log_scale'] = np.log1p(scale)
    result[LOAD] = result[LOAD].to_numpy() / scale[:, None]
    return result.astype('float32'), scale


def fit_predict(train, target, method, spec, seed, with_weather, floor):
    X, scale = model_input(train, floor, with_weather)
    T, target_scale = model_input(target, floor, with_weather)
    y = (train.y.to_numpy() - train.profile.to_numpy()) / scale
    depth, trees = spec
    if method == 'ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    elif method == 'lightgbm':
        model = LGBMRegressor(n_estimators=trees, num_leaves=2**depth - 1, max_depth=depth,
            learning_rate=.05, objective='regression_l1', min_child_samples=50, n_jobs=4,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True)
    else:
        model = CatBoostRegressor(iterations=trees, depth=depth, learning_rate=.05, loss_function='MAE',
            thread_count=4, random_seed=seed, verbose=False, allow_writing_files=False)
    model.fit(X, y)
    return np.maximum(target.profile.to_numpy() + model.predict(T) * target_scale, 0.)


def score(predictions):
    groups = CONFIGURATION + ['regime']
    statistics = dict(mae=('absolute', 'mean'), bias=('error', 'mean'), hours=('absolute', 'size'))
    by_meter = predictions.groupby(groups + ['object_id'], as_index=False).agg(**statistics)
    by_meter.to_csv(REPORT / 'by_meter.csv', index=False)
    summary = by_meter.groupby(groups, as_index=False).agg(mae=('mae', 'mean'), bias=('bias', 'mean'),
        meters=('mae', 'size'), hours=('hours', 'sum'))
    summary.to_csv(REPORT / 'summary.csv', index=False)
    index = ['method', 'weather', 'seed', 'regime']
    for metric, table in [('by_meter', by_meter), ('summary', summary)]:
        groupings = index + (['object_id'] if metric == 'by_meter' else [])
        paired = table[table.training.isin(MODES)].pivot(index=groupings, columns='training', values='mae')
        paired['gain'] = paired.no_heat - paired.with_heat
        paired['gain_pct'] = paired.gain / paired.no_heat * 100
        paired.reset_index().to_csv(REPORT / f'paired_{metric}.csv', index=False)
    by_day = predictions.groupby(groups + ['issue'], as_index=False).agg(**statistics)
    by_day.to_csv(REPORT / 'by_day.csv', index=False)
    hot = by_day[by_day.regime.eq(HOT) & by_day.training.isin(MODES)]
    dates = pd.DatetimeIndex(hot.issue.unique()).sort_values()
    episodes = pd.Series(np.r_[True, (dates[1:] - dates[:-1]) != pd.Timedelta(days=1)].cumsum(), index=dates)
    compared = hot.pivot(index=index + ['issue'], columns='training', values='mae').reset_index()
    compared['episode'] = compared.issue.map(episodes)
    compared['gain'] = compared.no_heat - compared.with_heat
    compared.groupby(index + ['episode'], as_index=False).agg(first=('issue', 'min'), last=('issue', 'max'),
        days=('issue', 'size'), no_heat=('no_heat', 'mean'), with_heat=('with_heat', 'mean'),
        gain=('gain', 'mean')).to_csv(REPORT / 'paired_episodes.csv', index=False)
    hot_predictions = predictions[predictions.regime.eq(HOT) & predictions.training.isin(MODES)]
    exclusions = []
    for episode, excluded_dates in episodes.groupby(episodes):
        retained = hot_predictions[~hot_predictions.issue.isin(excluded_dates.index)]
        macro = retained.groupby(CONFIGURATION + ['object_id']).absolute.mean().groupby(CONFIGURATION).mean()
        delta = macro.unstack('training').reset_index().assign(excluded_episode=episode)
        exclusions.append(delta.assign(gain=delta.no_heat - delta.with_heat, gain_pct=(1 - delta.with_heat / delta.no_heat) * 100))
    pd.concat(exclusions, ignore_index=True).to_csv(REPORT / 'leave_one_episode_out.csv', index=False)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write(REPORT / 'status.json', dict(state='preflight', updated_at=now()))
    try:
        keys, panel, weather, hashes = load_inputs()
        write(REPORT / 'inputs.json', hashes)
        versions, pairs, unmatched, common_days = paired_source(keys)
        pairs.to_csv(REPORT / 'source_day_pairs.csv', index=False)
        unmatched.to_csv(REPORT / 'unmatched_hot_source_days.csv', index=False)
        frame = feature_frame(keys, panel, weather)
        source = frame[frame.role.eq('source')].set_index(KEY).sort_index()
        target = frame[frame.role.eq('target_development')].copy()
        train = {name: source.loc[row_keys].reset_index() for name, row_keys in versions.items()}
        no_heat, with_heat = (train[mode] for mode in MODES)
        if (not no_heat.groupby('object_id').size().equals(with_heat.groupby('object_id').size())
                or not no_heat.regime.eq(ORDINARY).all() or with_heat.regime.eq(HOT).sum() != pairs.common_meters.sum() * 24
                or any(t.duplicated(KEY + ['target_time']).any() for t in train.values())):
            raise ValueError('Source budget or exposure mismatch')
        ordinary = source[source.regime.eq(ORDINARY)].reset_index()
        tuning_meters = set(sorted(ordinary.loc[ordinary.issue.dt.year.eq(2019), 'object_id'].unique())[::4])
        tuning_train = ordinary[ordinary.issue.dt.year.lt(2019) & ~ordinary.object_id.isin(tuning_meters)]
        validation = ordinary[ordinary.issue.dt.year.eq(2019) & ordinary.object_id.isin(tuning_meters)]
        if min(len(validation), len(tuning_train)) < 1000:
            raise ValueError('Insufficient source-only tuning data')
        floor = floor_for(ordinary)
        print(f'{len(pairs)} paired hot dates, {len(unmatched)} unmatched, {len(no_heat)} rows per arm, {len(target)} target rows', flush=True)
        results, tuning = [], []
        key_columns = KEY + ['target_time', 'regime', 'y']

        def save_prediction(method, with_weather, seed, mode, prediction):
            out = target[key_columns].assign(method=method, weather=with_weather, seed=seed,
                training=mode, prediction=prediction, error=prediction - target.y.to_numpy())
            results.append(out.assign(absolute=out.error.abs()))

        save_prediction('profile', False, 0, 'naive', target.profile.to_numpy())
        for mode, learning in train.items():
            save_prediction('ridge', True, 0, mode, fit_predict(learning, target, 'ridge', (0, 0), 0, True, floor))
        for method in ['lightgbm', 'catboost']:
            for with_weather in [True, False]:
                candidates = []
                for spec in CANDIDATES:
                    prediction = fit_predict(tuning_train, validation, method, spec, 412, with_weather, floor_for(tuning_train))
                    by_meter = validation.assign(absolute=abs(prediction - validation.y)).groupby('object_id').absolute.mean()
                    mae = float(by_meter.mean())
                    candidates.append((mae, spec))
                    tuning.append(dict(method=method, weather=with_weather, depth=spec[0], trees=spec[1], mae=mae))
                best = min(candidates)[1]
                pd.DataFrame(tuning).to_csv(REPORT / 'source_tuning.csv', index=False)
                for seed in SEEDS:
                    for mode, learning in train.items():
                        write(REPORT / 'status.json', dict(state='running', method=method, weather=with_weather,
                              seed=seed, training=mode, updated_at=now()))
                        save_prediction(method, with_weather, seed, mode,
                                        fit_predict(learning, target, method, best, seed, with_weather, floor))
                print(f'{method} weather={with_weather} complete ({time.perf_counter() - started:.0f}s)', flush=True)
        predictions = pd.concat(results, ignore_index=True)
        path = RUN / 'predictions.parquet'
        predictions.to_parquet(path, index=False, compression='zstd')
        score(predictions)
        write(REPORT / 'integrity.json', dict(train_rows_per_arm=len(no_heat), common_meter_days=common_days,
            exposure_meter_days=int(pairs.common_meters.sum()), matched_hot_days=len(pairs), unmatched_hot_days=len(unmatched),
            by_source_meter_days=(no_heat.groupby('object_id').size() // 24).to_dict(), target_rows=len(target),
            tuning_source_rows=len(tuning_train), tuning_validation_rows=len(validation), tuning_source_fits=len(tuning),
            final_fits=len(results) - 1, predictions_sha256=digest_file(path), duration_seconds=time.perf_counter() - started))
        write(REPORT / 'status.json', dict(state='complete', updated_at=now()))
    except BaseException as exc:
        write(REPORT / 'status.json', dict(state='failed', error=str(exc), updated_at=now()))
        raise


if __name__ == '__main__':
    main()
