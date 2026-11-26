"""Common matched-budget forecast controls for the development screening batch."""
from hashlib import sha256
from pathlib import Path
import sys
import time

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, now, write

VKR = ROOT.parent / 'vkr'
REPORT = VKR / 'results/shift_screen_v1'
RUN = ROOT / 'runs/shift_screen_v1'
KEY = ['object_id', 'issue']
WEATHER = ['temp_recent', 'temp24', 'temp168', 'heat24', 'cool24', 'temp_lag', 'temp_coverage', 'humidity24']
CALENDAR = ['hour_sin', 'hour_cos', 'year_sin', 'year_cos', 'weekend']
LOAD = ['recent', 'mean24', 'std24', 'yesterday', 'profile']
LONG = [f'lag{day}' for day in range(2, 8)] + ['mean168', 'std168']


def rank(tag, value):
    return sha256(f'{tag}:{value}'.encode()).digest()


def eligible_issues(energy, midnight_zone=None):
    grid = energy.asfreq('h')
    observed = grid.notna()
    good = observed.rolling(168).sum().shift(2).eq(168) & observed.rolling(24).sum().shift(-23).eq(24)
    local = grid.index.tz_convert(midnight_zone) if midnight_zone else grid.index
    return grid.index[good & (local.hour == 0)]


def match_domains(source, levels, strata, tag, max_per_block=8):
    """Use identical counts per matching block and date in both source arms."""
    chosen = {name: [] for name in levels}
    for _, rows in source.groupby([*strata, 'issue'], sort=True):
        groups = {name: rows[rows.group.eq(name)].copy() for name in levels}
        n = min(max_per_block, *(len(g) for g in groups.values()))
        if not n:
            continue
        for name, group in groups.items():
            order = group.object_id.map(lambda oid: rank(tag, oid))
            chosen[name].append(group.loc[order.sort_values().index[:n]])
    return {name: pd.concat(value, ignore_index=True) if value else source.iloc[:0].copy() for name, value in chosen.items()}


def match_events(source, event, control, tag, window=45):
    """Replace matched control meter-days by event meter-days from the same meters."""
    by_day = source.groupby('issue').object_id.agg(set)
    extreme = pd.DatetimeIndex(source.loc[source.group.eq(event), 'issue'].unique()).sort_values()
    ordinary = pd.DatetimeIndex(source.loc[source.group.eq(control), 'issue'].unique()).sort_values()
    columns = ['event_issue', 'control_issue', 'days_apart', 'common_objects']
    if extreme.empty or ordinary.empty:
        return {}, pd.DataFrame(columns=columns)
    day = lambda dates: dates.tz_localize(None).to_numpy(dtype='datetime64[D]').astype('int64')
    distance = np.abs(day(extreme)[:, None] - day(ordinary)[None, :])
    same_year = extreme.year.to_numpy()[:, None] == ordinary.year.to_numpy()[None, :]
    same_weekend = (extreme.dayofweek.to_numpy()[:, None] >= 5) == (ordinary.dayofweek.to_numpy()[None, :] >= 5)
    valid = (distance <= window) & same_year & same_weekend
    for i, j in zip(*valid.nonzero()):
        valid[i, j] = bool(by_day.loc[extreme[i]] & by_day.loc[ordinary[j]])
    miss = len(extreme) * window + 1
    cost = np.c_[np.where(valid, distance, 2 * miss), np.full((len(extreme), len(extreme)), miss)]
    i, j = linear_sum_assignment(cost)
    paired, exposed, unexposed = [], [], []
    index = source.set_index(KEY)
    for a, b in zip(i, j):
        if b >= len(ordinary):
            continue
        t, u = extreme[a], ordinary[b]
        common = sorted(by_day.loc[t] & by_day.loc[u])
        paired.append((t, u, int(distance[a, b]), len(common)))
        exposed.extend((oid, t) for oid in common)
        unexposed.extend((oid, u) for oid in common)
    pairs = pd.DataFrame(paired, columns=columns)
    if pairs.empty:
        return {}, pairs
    base = source[source.group.eq(control) & ~source.issue.isin(pairs.control_issue)].copy()
    # Cap the common pool reproducibly. Preserve every eligible weather contrast.
    limit = max(3500 - len(exposed), 0)
    if len(base) > limit:
        order = [rank(tag, f'{oid}:{date}') for oid, date in base[KEY].itertuples(index=False, name=None)]
        base = base.iloc[sorted(range(len(base)), key=order.__getitem__)[:limit]]
    arms = {event: pd.concat([base, index.loc[exposed].reset_index()], ignore_index=True),
            control: pd.concat([base, index.loc[unexposed].reset_index()], ignore_index=True)}
    return arms, pairs


def build_features(cases, energy, temperatures, zone, humidity=None):
    pieces = []
    leads = np.arange(24)
    offsets = leads[None, :] - 24 * np.arange(1, 8)[:, None]
    for oid, part in cases.groupby('object_id'):
        part = part.sort_values('issue')
        issues = pd.DatetimeIndex(part.issue)
        signal = energy[oid].asfreq('h')
        yi = signal.index.get_indexer(issues)
        if (yi < 169).any() or (yi + 23 >= len(signal)).any():
            raise ValueError(f'Issue outside the grid: {oid}')
        past = signal.to_numpy()[yi[:, None] + np.arange(-169, -1)]
        y = signal.to_numpy()[yi[:, None] + leads]
        if not np.isfinite(past).all() or not np.isfinite(y).all():
            raise ValueError(f'Incomplete forecast window: {oid}')
        aligned = past[:, np.minimum(offsets, -2) + 169]
        aligned[:, 0, -1] = np.nan
        yesterday = aligned[:, 0, :].copy()
        yesterday[:, -1] = past[:, -1]
        weekly = np.nanmedian(aligned, axis=1)
        when = issues.repeat(24) + pd.to_timedelta(np.tile(leads, len(issues)), unit='h')
        local = when.tz_convert(zone) if zone else when

        def repeat(values):
            return np.repeat(values, 24)

        frame = part.loc[part.index.repeat(24)].reset_index(drop=True)
        frame = frame.assign(target_time=when, y=y.ravel(), yesterday=yesterday.ravel(), weekly=weekly.ravel(),
            recent=repeat(past[:, -1]), mean24=repeat(past[:, -24:].mean(axis=1)),
            std24=repeat(past[:, -24:].std(axis=1)), mean168=repeat(past.mean(axis=1)), std168=repeat(past.std(axis=1)),
            hour_sin=np.sin(2*np.pi*local.hour/24), hour_cos=np.cos(2*np.pi*local.hour/24),
            year_sin=np.sin(2*np.pi*local.dayofyear/365.25), year_cos=np.cos(2*np.pi*local.dayofyear/365.25),
            weekend=local.dayofweek >= 5)
        frame[LONG[:-2]] = aligned[:, 1:, :].transpose(0, 2, 1).reshape(-1, 6)
        if temperatures is not None:
            grid = (issues.to_numpy()[:, None] + pd.to_timedelta(np.arange(-169, -1), unit='h').to_numpy()[None, :]
                    if issues.tz is None else issues.asi8[:, None] + pd.to_timedelta(np.arange(-169, -1), unit='h').asi8[None, :])
            hourly = pd.DatetimeIndex(grid.ravel(), tz=issues.tz)
            station = part.station.iat[0]
            temp = temperatures[station].reindex(hourly).to_numpy().reshape(len(part), 168)
            count = np.isfinite(temp).sum(axis=1)
            recent = np.where(np.isfinite(temp[:, -1]), temp[:, -1], 15.)
            daily = temp[:, -24:]
            daily_count = np.isfinite(daily).sum(axis=1)
            day_mean = np.divide(np.nansum(daily, axis=1), daily_count, out=recent.copy(), where=daily_count > 0)
            week_mean = np.divide(np.nansum(temp, axis=1), count, out=day_mean.copy(), where=count > 0)
            lagged = temp[:, np.minimum(leads-24, -2)+169]
            features = dict(temp_recent=repeat(recent), temp24=repeat(day_mean), temp168=repeat(week_mean),
                temp_coverage=repeat(count/168), temp_lag=np.where(np.isfinite(lagged),lagged,recent[:, None]).ravel(),
                heat24=repeat(np.maximum(15 - day_mean, 0) * 24), cool24=repeat(np.maximum(day_mean - 24, 0) * 24))
            if humidity is not None:
                humid = humidity[station].reindex(hourly).to_numpy().reshape(len(part), 168)[:, -24:]
                n = np.isfinite(humid).sum(axis=1)
                features['humidity24'] = repeat(np.divide(np.nansum(humid, axis=1), n, out=np.full(len(n), 50.), where=n > 0))
            frame = frame.assign(**features)
        pieces.append(frame)
    return pd.concat(pieces, ignore_index=True).set_index(KEY).sort_index()


def matrix(frame, history, floor, extra):
    if not history:
        return frame[CALENDAR + extra], np.zeros(len(frame)), np.ones(len(frame))
    anchor = frame['weekly' if history == 168 else 'yesterday'].to_numpy()
    scale = frame[f'mean{history}'].to_numpy().clip(min=floor)
    load = LOAD + (LONG if history == 168 else [])
    result = frame.reindex(columns=load + CALENDAR + extra + ['log_scale']).copy()
    result['profile'] = anchor
    result['log_scale'] = np.log1p(scale)
    result[load] = result[load].to_numpy() / scale[:, None]
    return result.astype('float32'), anchor, scale


def forecast(train, target, method, history, floor, extra, seed=412, depth=5, trees=180):
    x, anchor, scale = matrix(train, history, floor, extra)
    xt, a, s = matrix(target, history, floor, extra)
    if method == 'lightgbm':
        model = LGBMRegressor(n_estimators=trees, num_leaves=2**depth-1, max_depth=depth, learning_rate=.05,
            objective='regression_l1', min_child_samples=40, n_jobs=2, random_state=seed, verbosity=-1,
            deterministic=True, force_col_wise=True)
    else:
        model = CatBoostRegressor(iterations=trees, depth=depth, learning_rate=.05, loss_function='MAE',
            thread_count=2, random_seed=seed, verbose=False, allow_writing_files=False)
    model.fit(x, (train.y.to_numpy() - anchor) / scale)
    return np.maximum(a + model.predict(xt) * s, 0.)


def run_case(name, arms, target_cases, energy, temperatures=None, zone=None, humidity=None, histories=(24, 168),
             extras=(), pairs=None, evaluation=None, seed=412, depth=5, trees=180, weather_modes=(True,)):
    out = REPORT / name
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    source_sizes = {arm: len(rows) for arm, rows in arms.items()}
    if pairs is not None:
        pairs.to_csv(out / 'source_pairs.csv', index=False)
    if not source_sizes or min(source_sizes.values()) == 0 or target_cases.empty:
        write(out / 'status.json', dict(state='insufficient_support', source_sizes=source_sizes, targets=len(target_cases)))
        return
    if len(set(source_sizes.values())) != 1:
        raise ValueError(f'Unbalanced source budgets: {name}')
    source = pd.concat(arms.values(), ignore_index=True)
    if set(source.object_id) & set(target_cases.object_id) or source.issue.max() >= target_cases.issue.min():
        raise ValueError(f'Overlapping source and target objects or times: {name}')
    cases = pd.concat([source, target_cases], ignore_index=True).drop_duplicates(KEY)
    features = build_features(cases, energy, temperatures, zone, humidity)
    target = features.loc[list(target_cases[KEY].itertuples(index=False, name=None))].reset_index()
    learning = {arm: features.loc[list(design[KEY].itertuples(index=False, name=None))].reset_index() for arm, design in arms.items()}
    for frame in [target, *learning.values()]:
        if frame.duplicated(KEY + ['target_time']).any():
            raise ValueError(f'Repeated case in {name}')
    target_cols = KEY + ['target_time', 'group', 'station', 'y']
    results = []

    def save(method, history, arm, predicted, weather):
        errors = predicted - target.y.to_numpy()
        results.append(target[target_cols].assign(method=method, history=history, weather=weather, training=arm,
            prediction=predicted, error=errors, absolute=np.abs(errors)))

    for history in histories:
        if history:
            field = 'yesterday' if history == 24 else 'weekly'
            save('profile', history, 'naive', target[field].to_numpy(), False)
            floor = max(.05, float(source_feature_quantile(learning, f'mean{history}')))
        else:
            floor = .05
        for with_weather in weather_modes if temperatures is not None else (False,):
            weather = [w for w in WEATHER if with_weather and w in target.columns]
            columns = weather + list(extras)
            for method in ['lightgbm', 'catboost']:
                for arm, train in learning.items():
                    prediction = forecast(train, target, method, history, floor, columns, seed, depth, trees)
                    save(method, history, arm, prediction, with_weather)
    predictions = pd.concat(results, ignore_index=True)
    if not np.isfinite(predictions.prediction).all():
        raise ValueError(f'Invalid forecast values in {name}')
    pred_path = RUN / name / 'predictions.parquet'
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(pred_path, index=False, compression='zstd')
    metrics = ['method', 'history', 'weather', 'group', 'training']
    by_home = predictions.groupby(metrics + ['object_id', 'station'], as_index=False).agg(mae=('absolute', 'mean'),
        bias=('error', 'mean'), mean_load=('y', 'mean'), hours=('y', 'size'))
    by_home['nmae'] = by_home.mae / by_home.mean_load.where(by_home.mean_load.gt(0))
    summary = by_home.groupby(metrics, as_index=False).agg(mae=('mae', 'mean'), nmae=('nmae', 'mean'), bias=('bias', 'mean'),
        homes=('mae', 'size'), p90=('mae', lambda x: x.quantile(.9)), hours=('hours', 'sum'))
    by_home.to_csv(out / 'by_home.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    target_cases.to_csv(out / 'target_issues.csv', index=False)
    pd.concat([frame.assign(arm=arm) for arm, frame in arms.items()], ignore_index=True).to_csv(out / 'source_issues.csv', index=False)
    write(out / 'status.json', dict(state='complete', name=name, source_day_budgets=source_sizes,
        source_objects={a: t.object_id.nunique() for a,t in arms.items()}, target_hours=len(target),
        target_objects=target.object_id.nunique(), target_dates=target.issue.nunique(), evaluation=evaluation,
        fits=len(results)-sum(bool(h) for h in histories), seed=seed, depth=depth, trees=trees,
        predictions_sha256=digest_file(pred_path), duration_seconds=time.perf_counter()-start, completed=now()))
    print(f'{name}: {len(target)} target hours, {len(results)} variants, {time.perf_counter()-start:.1f}s', flush=True)


def source_feature_quantile(learning, column):
    unique = pd.concat([frame[KEY + [column]] for frame in learning.values()]).drop_duplicates(KEY)
    return unique[column].quantile(.05)
