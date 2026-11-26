"""Run the HEAPO S17 matched-source development pilot."""
from hashlib import sha256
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

VKR = ROOT.parent / 'vkr'
SUPPORT = VKR / 'results/shift_support_v1'
REPORT = VKR / 'results/heapo_pump_v1'
RUN = ROOT / 'runs/heapo_pump_v1'
AIR, GROUND = 'air-source', 'ground-source'
PURE = (AIR, GROUND)
ARMS = (*PURE, 'mixed')
SEEDS = (29, 73, 412)
FEATURE_MODES = ((168, True), (168, False), (24, True))
SPECS = ((5, 200), (7, 350))
KEY = ['object_id', 'issue']
CONFIG = ['method', 'history_hours', 'weather', 'seed', 'training']
LAGS = [f'lag{d}' for d in range(2, 8)]
LOAD = ['profile', 'yesterday', 'recent', 'mean24', 'std24']
LONG_LOAD = LAGS + ['mean168', 'std168']
CALENDAR = ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'weekend', 'yesterday_missing']
WEATHER = ['temp_recent', 'temp_mean24', 'temp_mean168', 'temp_coverage168', 'temp_lag_hour',
           'heating_hours24', 'heating_hours168']


def load_inputs():
    signal = read(SUPPORT / 'heapo_summary.json')['panel']
    design = read(SUPPORT / 'followup_splits.json')['heapo']
    panel_path, keys_path = ROOT / signal['file'], ROOT / design['path']
    for path, checksum in [(panel_path, signal['sha256']), (keys_path, design['sha256'])]:
        if digest_file(path) != checksum:
            raise ValueError(f'Changed frozen input: {path.name}')
    keys = pd.read_parquet(keys_path)
    split = keys.groupby('role')
    source, target = split.get_group('source'), split.get_group('target_development')
    if (keys.duplicated(KEY).any() or len(split) != 2 or not keys.regime.eq('ordinary').all()
            or not keys.group.isin(PURE).all() or not keys.weather_24h_c.between(3, 10).all()
            or not keys.issue.dt.hour.eq(0).all() or set(source.object_id) & set(target.object_id)
            or source.issue.max() + pd.Timedelta(hours=23) >= target.issue.min()
            or keys.groupby(['role', 'station', 'issue']).group.nunique().min() != 2):
        raise ValueError('Invalid development split')
    reserve_path = VKR / 'results/heapo_visit_audit_v1/cohort.csv'
    reserve = pd.read_csv(reserve_path).query('reserved').Household_ID
    if keys.object_id.isin(reserve).any():
        raise ValueError('Reserved home in the pilot')
    panel = pd.read_parquet(panel_path, filters=[('object_id', 'in', list(keys.object_id.unique()))])
    meta = panel[['object_id', 'station', 'heat_pump_type']].drop_duplicates().rename(columns={'heat_pump_type': 'group'})
    checked = keys.merge(meta, on=['object_id', 'station', 'group'], validate='many_to_one')
    if len(checked) != len(keys) or not meta.object_id.is_unique:
        raise ValueError('Input metadata mismatch')
    paths = [panel_path, keys_path, reserve_path, ROOT / 'uv.lock', Path(__file__), VKR / 'heapo_pump_pilot_protocol.md']
    return keys, panel, {p.name: digest_file(p) for p in paths}


def source_matches(keys):
    source = keys[keys.role.eq('source')]
    rows = []
    for station, part in source.groupby('station'):
        dates = part.groupby('object_id').issue.agg(set)
        air, ground = (sorted(part.loc[part.group.eq(pump), 'object_id'].unique()) for pump in PURE)
        overlap = np.asarray([[len(dates[a] & dates[g]) for g in ground] for a in air])
        ii, jj = linear_sum_assignment(overlap, maximize=True)
        for i, j in zip(ii, jj):
            a, g = int(air[i]), int(ground[j])
            pair = f'{a}-{g}'
            common = dates[a] & dates[g]
            if not common:
                raise ValueError(f'Assigned source pair has no common coverage: {pair}')
            order = sorted(common, key=lambda when: sha256(f'heapo-s17-mix:{pair}:{when.isoformat()}'.encode()).digest())
            for index, issue in enumerate(order):
                rows.append(dict(station=station, pair=pair, issue=issue, air=a, ground=g, mixed=(a, g)[index % 2]))
    return pd.DataFrame(rows).sort_values(['station', 'pair', 'issue']).reset_index(drop=True)


def feature_frame(keys, panel):
    pieces = []
    leads = np.arange(24)
    lags = leads[None, :] - 24 * np.arange(1, 8)[:, None]
    for station, station_keys in keys.groupby('station'):
        panel_station = panel[panel.station.eq(station)]
        temp_series = panel_station[['timestamp', 'temperature_observed_c']].drop_duplicates().set_index(
            'timestamp', verify_integrity=True).temperature_observed_c.sort_index().asfreq('h')
        for home, rows in station_keys.groupby('object_id'):
            rows = rows.sort_values('issue')
            issues = pd.DatetimeIndex(rows.issue)
            energy = panel_station[panel_station.object_id.eq(home)].set_index('timestamp').energy_kwh.sort_index().asfreq('h')
            ei, wi = energy.index.get_indexer(issues), temp_series.index.get_indexer(issues)
            if (ei < 169).any() or (ei + 23 >= len(energy)).any() or (wi < 169).any():
                raise ValueError(f'Issue outside available grid: {home}')
            history = energy.to_numpy()[ei[:, None] + np.arange(-169, -1)]
            target = energy.to_numpy()[ei[:, None] + leads]
            temp = temp_series.to_numpy()[wi[:, None] + np.arange(-169, -1)]
            if not (np.isfinite(history).all() and np.isfinite(target).all() and np.isfinite(temp[:, -24:]).all()):
                raise ValueError(f'Incomplete forecast window: {home}')
            np.testing.assert_allclose(temp[:, -24:].mean(axis=1), rows.weather_24h_c)
            past_load = history[:, np.minimum(lags, -2) + 169]
            past_load[:, 0, -1] = np.nan
            previous = past_load[:, 0, :].copy()
            previous[:, -1] = history[:, -1]
            profile = np.nanmedian(past_load, axis=1)
            temp_at_lead = temp[:, np.minimum(leads - 24, -2) + 169]
            when = issues.repeat(24) + pd.to_timedelta(np.tile(leads, len(issues)), unit='h')
            local = when.tz_convert('Europe/Zurich')

            def repeat(values):
                return np.repeat(values, 24)

            result = pd.DataFrame(dict(object_id=home, issue=issues.repeat(24), target_time=when, station=station,
                group=repeat(rows.group.to_numpy()), role=repeat(rows.role.to_numpy()), y=target.ravel(),
                profile168=profile.ravel(), yesterday=previous.ravel(), recent=repeat(history[:, -1]),
                mean24=repeat(history[:, -24:].mean(axis=1)), std24=repeat(history[:, -24:].std(axis=1)),
                mean168=repeat(history.mean(axis=1)), std168=repeat(history.std(axis=1)),
                hour_sin=np.sin(2 * np.pi * local.hour / 24), hour_cos=np.cos(2 * np.pi * local.hour / 24),
                doy_sin=np.sin(2 * np.pi * local.dayofyear / 365.25), doy_cos=np.cos(2 * np.pi * local.dayofyear / 365.25),
                weekend=local.dayofweek >= 5, yesterday_missing=np.tile(leads == 23, len(issues)),
                temp_recent=repeat(temp[:, -1]), temp_mean24=repeat(temp[:, -24:].mean(axis=1)),
                temp_mean168=repeat(np.nanmean(temp, axis=1)), temp_coverage168=repeat(np.isfinite(temp).mean(axis=1)),
                temp_lag_hour=temp_at_lead.ravel(), heating_hours24=repeat(np.maximum(15 - temp[:, -24:], 0).sum(axis=1)),
                heating_hours168=repeat(np.nanmean(np.maximum(15 - temp, 0), axis=1) * 168)))
            result[LAGS] = past_load[:, 1:, :].transpose(0, 2, 1).reshape(-1, len(LAGS))
            pieces.append(result)
    return pd.concat(pieces, ignore_index=True)


def arm_data(source, matches, arm):
    arm_column = {AIR: 'air', GROUND: 'ground', 'mixed': 'mixed'}[arm]
    return source.loc[list(matches[[arm_column, 'issue']].itertuples(index=False, name=None))].reset_index()


def input_matrix(frame, hours, weather, floor, normalize=True):
    long = hours == 168
    anchor = frame['profile168' if long else 'yesterday'].to_numpy()
    scale = frame[f'mean{hours}'].to_numpy().clip(min=floor) if normalize else np.ones(len(frame))
    load = LOAD + (LONG_LOAD if long else [])
    columns = load + CALENDAR + (WEATHER if weather else []) + ['log_scale']
    features = frame.reindex(columns=columns).copy()
    features['profile'] = anchor
    features['log_scale'] = np.log1p(frame[f'mean{hours}'].to_numpy().clip(min=floor))
    features[load] = features[load].to_numpy() / scale[:, None]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite feature values')
    return features.astype('float32'), anchor, scale


def fit_predict(train, target, method, hours, weather, spec, seed, floor):
    ridge = method == 'ridge'
    x, anchor, scale = input_matrix(train, hours, weather, floor, normalize=not ridge)
    test, target_anchor, target_scale = input_matrix(target, hours, weather, floor, normalize=not ridge)
    residual = (train.y.to_numpy() - anchor) / scale
    depth, trees = spec
    if ridge:
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    elif method == 'lightgbm':
        model = LGBMRegressor(n_estimators=trees, num_leaves=2**depth - 1, max_depth=depth,
            learning_rate=.05, objective='regression_l1', min_child_samples=50, n_jobs=4,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True)
    else:
        model = CatBoostRegressor(iterations=trees, depth=depth, learning_rate=.05, loss_function='MAE',
            thread_count=4, random_seed=seed, verbose=False, allow_writing_files=False)
    model.fit(x, residual)
    return np.maximum(target_anchor + target_scale * model.predict(test), 0.)


def source_floor(arms, hours):
    values = pd.concat([data.drop_duplicates(KEY)[f'mean{hours}'] for data in arms.values()], ignore_index=True)
    return max(.05, float(values.quantile(.05)))


def score(predictions):
    stats = dict(mae=('absolute', 'mean'), bias=('error', 'mean'), mean_load=('y', 'mean'), hours=('y', 'size'))
    by_home = predictions.groupby(CONFIG + ['group', 'station', 'object_id'], as_index=False).agg(**stats)
    by_home['nmae'] = by_home.mae.div(by_home.mean_load.where(by_home.mean_load.gt(0)))
    by_home.to_csv(REPORT / 'by_home.csv', index=False)
    summary = by_home.groupby(CONFIG + ['group'], as_index=False).agg(mae=('mae', 'mean'), bias=('bias', 'mean'),
        nmae=('nmae', 'mean'), homes=('mae', 'size'), positive_scale_homes=('nmae', 'count'), hours=('hours', 'sum'))
    summary.to_csv(REPORT / 'summary.csv', index=False)
    pure = predictions[predictions.training.isin(PURE)].copy()
    pure['exposure'] = np.where(pure.training.eq(pure.group), 'same', 'other')
    pair_idx = CONFIG[:-1] + ['group', 'station', 'object_id']
    paired = pure.groupby(pair_idx + ['exposure']).absolute.mean().unstack('exposure').reset_index()
    paired['penalty'] = paired.other - paired.same
    paired.to_csv(REPORT / 'paired_homes.csv', index=False)
    blocks = pure.groupby(CONFIG[:-1] + ['station', 'issue', 'group', 'exposure', 'object_id']).absolute.mean()
    blocks = blocks.groupby(level=CONFIG[:-1] + ['station', 'issue', 'group', 'exposure']).mean().unstack('exposure')
    blocks.assign(penalty=blocks.other - blocks.same).to_csv(REPORT / 'paired_station_days.csv')
    influence = []
    for group, houses in paired.groupby('group'):
        for home in sorted(houses.object_id.unique()):
            metrics = houses[houses.object_id.ne(home)].groupby(CONFIG[:-1])[['same', 'other']].mean().reset_index()
            influence.append(metrics.assign(group=group, excluded_home=home, penalty=metrics.other - metrics.same))
    pd.concat(influence, ignore_index=True).to_csv(REPORT / 'leave_one_home_out.csv', index=False)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write(REPORT / 'status.json', dict(state='preflight', updated_at=now()))
    try:
        keys, panel, hashes = load_inputs()
        write(REPORT / 'inputs.json', hashes)
        matches = source_matches(keys)
        matches.to_csv(REPORT / 'source_matches.csv', index=False)
        frame = feature_frame(keys, panel)
        source = frame[frame.role.eq('source')].set_index(KEY).sort_index()
        target = frame[frame.role.eq('target_development')].copy()
        train = {arm: arm_data(source, matches, arm) for arm in ARMS}
        for arm, data in train.items():
            if len(data) != 24 * len(matches) or data.duplicated(KEY + ['target_time']).any():
                raise ValueError(f'Invalid budget for {arm}')
            if arm in PURE and not data.group.eq(arm).all():
                raise ValueError(f'Crossed source classes for {arm}')
        cutoff = pd.Timestamp('2021-09-01', tz='UTC')
        autumn_hg = matches[matches.issue.ge(cutoff) & matches.station.eq('Hg')]
        validation_pairs = autumn_hg.groupby('pair').size().sort_values(ascending=False, kind='stable').head(2).index
        tuning_matches = matches[matches.issue.lt(cutoff) & ~matches.pair.isin(validation_pairs)]
        validation_matches = autumn_hg[autumn_hg.pair.isin(validation_pairs)]
        if min(len(tuning_matches), len(validation_matches)) < 40:
            raise ValueError('Insufficient source-only tuning coverage')
        tuning = {arm: arm_data(source, tuning_matches, arm) for arm in PURE}
        validation = {arm: arm_data(source, validation_matches, arm) for arm in PURE}
        print(f'{matches.pair.nunique()} matched home pairs, {24 * len(matches)} rows per source arm, {len(target)} target rows', flush=True)
        results, tuning_scores = [], []
        columns = KEY + ['target_time', 'station', 'group', 'y']

        def store_predictions(method, hours, weather, seed, arm, forecast):
            result = target[columns].assign(method=method, history_hours=hours, weather=weather, seed=seed,
                training=arm, prediction=forecast, error=np.asarray(forecast) - target.y.to_numpy())
            results.append(result.assign(absolute=result.error.abs()))

        for hours, profile in [(168, 'profile168'), (24, 'yesterday')]:
            store_predictions('profile', hours, False, 0, 'naive', target[profile])
        for arm, data in train.items():
            floor = source_floor({pump: train[pump] for pump in PURE}, 168)
            prediction = fit_predict(data, target, 'ridge', 168, True, (0, 0), 0, floor)
            store_predictions('ridge', 168, True, 0, arm, prediction)
        pure_train = {pump: train[pump] for pump in PURE}
        for hours, weather in FEATURE_MODES:
            floor = source_floor(pure_train, hours)
            tuning_floor = source_floor(tuning, hours)
            for method in ('lightgbm', 'catboost'):
                candidates = []
                for spec in SPECS:
                    scores = []
                    for arm, val in validation.items():
                        predicted = fit_predict(tuning[arm], val, method, hours, weather, spec, 412, tuning_floor)
                        mae = val.assign(err=abs(val.y - predicted)).groupby('object_id').err.mean().mean()
                        tuning_scores.append(dict(method=method, history_hours=hours, weather=weather, source_type=arm,
                            depth=spec[0], trees=spec[1], mae=mae))
                        scores.append(float(mae))
                    candidates.append((float(np.mean(scores)), spec))
                spec = min(candidates)[1]
                pd.DataFrame(tuning_scores).to_csv(REPORT / 'source_tuning.csv', index=False)
                for seed in SEEDS:
                    for arm, learning in train.items():
                        write(REPORT / 'status.json', dict(state='running', method=method, history_hours=hours,
                            weather=weather, seed=seed, training=arm, updated_at=now()))
                        store_predictions(method, hours, weather, seed, arm,
                            fit_predict(learning, target, method, hours, weather, spec, seed, floor))
                print(f'{method} history={hours} weather={weather} complete ({time.perf_counter() - started:.0f}s)', flush=True)
        predictions = pd.concat(results, ignore_index=True)
        path = RUN / 'predictions.parquet'
        predictions.to_parquet(path, index=False, compression='zstd')
        score(predictions)
        write(REPORT / 'integrity.json', dict(train_rows_per_arm={arm: len(data) for arm, data in train.items()},
            source_homes={arm: data.object_id.nunique() for arm, data in train.items()}, target_rows=len(target),
            target_homes=target.object_id.nunique(), tuning_validation_pairs=validation_pairs.tolist(),
            tuning_days_per_arm=len(tuning_matches), validation_days_per_arm=len(validation_matches),
            tuning_fits=len(tuning_scores), final_fits=len(results) - 2, predictions_sha256=digest_file(path),
            duration_seconds=time.perf_counter() - started))
        write(REPORT / 'status.json', dict(state='complete', updated_at=now()))
    except BaseException as exc:
        write(REPORT / 'status.json', dict(state='failed', error=str(exc), updated_at=now()))
        raise


if __name__ == '__main__':
    main()
