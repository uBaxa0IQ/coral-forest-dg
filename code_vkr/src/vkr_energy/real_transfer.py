"""Causal meter-only day-ahead forecasting for LCL and gross-metered Ausgrid."""
from hashlib import sha256
import numpy as np
import pandas as pd


def rank_id(value, salt):
    return sha256(f'{salt}:{value}'.encode()).hexdigest()


def ausgrid_hourly(frame):
    """One customer's publisher rows; GC + optional CL, never subtract GG."""
    times = [f'{i // 2}:{30 if i % 2 else 0:02d}' for i in range(1, 48)] + ['0:00']
    if frame.duplicated(['date', 'Consumption Category']).any():
        raise ValueError('Duplicate Ausgrid channel/day')
    dates = pd.date_range('2012-07-01', '2013-06-30', freq='D')
    channels = set(frame['Consumption Category'])
    if 'GC' not in channels or not channels.issubset({'GC', 'CL', 'GG'}):
        raise ValueError('Unexpected electricity channels')
    total = np.zeros((len(dates), 48))
    for name in ['GC'] + (['CL'] if 'CL' in channels else []):
        part = frame[frame['Consumption Category'].eq(name)].copy()
        part.index = pd.to_datetime(part.date, dayfirst=True, errors='raise')
        part = part.reindex(dates)
        array = part[times].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        actual = part['Row Quality'].eq('').to_numpy()
        array[~actual] = np.nan
        array[~np.isfinite(array) | (array < 0)] = np.nan
        total += array
    local_ends = pd.DatetimeIndex(np.repeat(dates.to_numpy(), 48)) + pd.to_timedelta(np.tile(np.arange(1, 49), len(dates)) * 30, unit='min')
    zoned = local_ends.tz_localize('Australia/Sydney', ambiguous='NaT', nonexistent='NaT')
    bad_day = np.asarray(zoned.isna()).reshape(-1, 48).any(axis=1)
    # Whole transition days are excluded; their 48-column clock is ambiguous.
    total[bad_day] = np.nan
    good = ~zoned.isna()
    series = pd.Series(total.reshape(-1)[good], index=zoned[good].tz_convert('UTC'))
    if series.index.has_duplicates:
        raise ValueError('Duplicated UTC half-hours')
    hour = series.resample('h', label='right', closed='right').agg(['sum', 'count'])
    return pd.DataFrame({'timestamp': hour.index, 'y': hour['sum'].where(hour['count'].eq(2)).to_numpy()})


def feature_columns():
    return [f'lag_{i}' for i in range(168)] + ['log_scale', 'day_anchor_scaled', 'week_anchor_scaled',
        'mean24_scaled', 'std168_scaled', 'lead', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos']


def daily_features(panel, home, collection, zone):
    series = panel.set_index('timestamp').y.sort_index()
    if series.index.tz is None or series.index.has_duplicates:
        raise ValueError('Expected unique aware interval ends')
    series = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq='h'))
    origins = pd.date_range('2013-01-08', '2013-06-30', freq='D', tz=zone).tz_convert('UTC')
    history_index = pd.DatetimeIndex(np.repeat(origins.asi8, 168), tz='UTC') - pd.to_timedelta(np.tile(np.arange(168), len(origins)), unit='h')
    target_index = pd.DatetimeIndex(np.repeat(origins.asi8, 24), tz='UTC') + pd.to_timedelta(np.tile(np.arange(1, 25), len(origins)), unit='h')
    history = series.reindex(history_index).to_numpy().reshape(-1, 168)
    targets = series.reindex(target_index).to_numpy().reshape(-1, 24)
    day = series.reindex(target_index - pd.Timedelta(hours=24)).to_numpy().reshape(-1, 24)
    week = series.reindex(target_index - pd.Timedelta(hours=168)).to_numpy().reshape(-1, 24)
    scale = history.mean(axis=1)
    # Origins must describe exactly 24 real hours of a local calendar day.
    ends_local = (origins + pd.Timedelta(hours=24)).tz_convert(zone)
    valid = (np.isfinite(history).all(axis=1) & np.isfinite(targets).all(axis=1)
             & np.isfinite(day).all(axis=1) & np.isfinite(week).all(axis=1)
             & (scale > 1e-4) & (ends_local.hour == 0))
    origins, history, targets, day, week, scale = origins[valid], history[valid], targets[valid], day[valid], week[valid], scale[valid]
    if not len(origins):
        return pd.DataFrame()
    future = pd.DatetimeIndex(np.repeat(origins.asi8, 24), tz='UTC') + pd.to_timedelta(np.tile(np.arange(1, 25), len(origins)), unit='h')
    matrix = np.repeat(history / scale[:, None], 24, axis=0).astype(np.float32)
    result = pd.DataFrame(matrix, columns=[f'lag_{i}' for i in range(168)])
    result['scale'] = np.repeat(scale, 24)
    result['log_scale'] = np.log1p(result.scale).astype(np.float32)
    result['day_anchor'] = day.reshape(-1)
    result['week_anchor'] = week.reshape(-1)
    result['day_anchor_scaled'] = (result.day_anchor / result.scale).astype(np.float32)
    result['week_anchor_scaled'] = (result.week_anchor / result.scale).astype(np.float32)
    result['mean24_scaled'] = np.repeat(history[:, :24].mean(axis=1) / scale, 24).astype(np.float32)
    result['std168_scaled'] = np.repeat(history.std(axis=1) / scale, 24).astype(np.float32)
    result['lead'] = np.tile(np.arange(1, 25), len(origins)).astype(np.float32)
    calendar = (future - pd.Timedelta(hours=1)).tz_convert(zone)
    for name, value, period in [('hour', calendar.hour, 24), ('dow', calendar.dayofweek, 7), ('doy', calendar.dayofyear, 365.25)]:
        result[name + '_sin'] = np.sin(2 * np.pi * value / period).astype(np.float32)
        result[name + '_cos'] = np.cos(2 * np.pi * value / period).astype(np.float32)
    result['issue'] = pd.DatetimeIndex(np.repeat(origins.asi8, 24), tz='UTC')
    result['timestamp'] = future
    result['y'] = targets.reshape(-1)
    result['home'], result['collection'] = str(home), collection
    return result


def balanced_days(frame, homes, days, salt):
    pieces = []
    for home in homes:
        part = frame[frame.home.eq(home)]
        origins = part.issue.drop_duplicates().tolist()
        if len(origins) < days:
            raise ValueError(f'Not enough days for {home}: {len(origins)} < {days}')
        chosen = sorted(origins, key=lambda t: rank_id(t.isoformat(), salt + home))[:days]
        pieces.append(part[part.issue.isin(chosen)])
    result = pd.concat(pieces, ignore_index=True)
    if len(result) != len(homes) * days * 24:
        raise ValueError('Incomplete daily block')
    return result


def complete_blocks(frame):
    """A UTC cutoff may cut a local day; drop that entire forecast block."""
    if frame.empty:
        return frame
    return frame[frame.groupby(['home', 'issue']).home.transform('size').eq(24)]


def normalized_error(frame, prediction):
    errors = pd.DataFrame({'home': frame.home.to_numpy(), 'error': np.abs(frame.y.to_numpy() - prediction) / frame.scale.to_numpy()})
    return float(errors.groupby('home').error.mean().mean())
