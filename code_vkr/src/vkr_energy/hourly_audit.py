"""Physical hourly conversion with explicit missingness; no model fitting."""
import numpy as np
import pandas as pd


def unique_measurements(timestamp, value):
    frame = pd.DataFrame({'timestamp': timestamp, 'value': np.asarray(value, dtype=float)})
    invalid_times = int(frame.timestamp.isna().sum())
    frame = frame.dropna(subset=['timestamp'])
    frame['value'] = frame.value.where(np.isfinite(frame.value) & frame.value.ge(0))
    grouped = frame.groupby('timestamp', sort=True).value
    counts = grouped.size()
    distinct = grouped.nunique(dropna=False)
    # A timestamp with inconsistent readings remains missing; don't average it.
    result = grouped.first().where(distinct.eq(1))
    return result, dict(rows=len(timestamp), invalid_timestamps=invalid_times,
                        duplicate_rows=int((counts - 1).sum()),
                        conflicting_timestamps=int(distinct.gt(1).sum()))


def energy_halfhours(frame, start='2013-01-01', end='2014-01-01'):
    """LCL labels mark interval ends in GMT. Sum only two known half-hours."""
    dates = pd.to_datetime(frame.DateTime, format='mixed', errors='coerce', utc=True)
    values = pd.to_numeric(frame['KWH/hh (per half hour)'], errors='coerce').astype(float)
    series, facts = unique_measurements(dates, values)
    on_grid = (series.index.minute % 30 == 0) & (series.index.second == 0) & (series.index.microsecond == 0)
    facts['off_grid_timestamps'] = int((~on_grid).sum())
    series = series.loc[on_grid]
    begin, finish = pd.Timestamp(start, tz='UTC'), pd.Timestamp(end, tz='UTC')
    index = pd.date_range(begin + pd.Timedelta(minutes=30), finish, freq='30min')
    aligned = series.reindex(index)
    values = aligned.to_numpy().reshape(-1, 2)
    count = np.isfinite(values).sum(axis=1)
    hourly = pd.DataFrame({'timestamp': index[1::2], 'y': np.where(count == 2, values.sum(axis=1), np.nan),
                           'coverage_seconds': count * 1800})
    facts.update(expected_hours=len(hourly), complete_hours=int(hourly.y.notna().sum()),
                 observed_energy_kwh=float(np.nansum(values)),
                 complete_hour_energy_kwh=float(hourly.y.sum()),
                 complete_fraction=float(hourly.y.notna().mean()))
    return hourly, facts


def power_to_hourly(frame, maximum_hold_seconds=16):
    """Causal zero-order hold, max 16s by default. Only fully covered hours get y.

    A reading lasts until its replacement or its age limit, whichever comes first.
    No backward interpolation, gap scaling, or extrapolation of the final row.
    """
    if not 0 < maximum_hold_seconds <= 3600:
        raise ValueError('Invalid causal hold limit')
    unix = pd.to_numeric(frame.Unix, errors='coerce').astype(float)
    timestamps = pd.to_datetime(unix, unit='s', errors='coerce', utc=True)
    power = pd.to_numeric(frame.Aggregate, errors='coerce').astype(float)
    series, facts = unique_measurements(timestamps, power)
    if len(series) < 2:
        raise ValueError('Fewer than two valid timestamp keys')
    seconds = series.index.as_unit('ns').asi8.astype(np.float64) / 1e9
    delta = np.diff(seconds)
    duration = np.minimum(delta, maximum_hold_seconds)
    valid = np.isfinite(series.to_numpy()[:-1]) & (duration > 0)
    t, dt, watts = seconds[:-1][valid], duration[valid], series.to_numpy()[:-1][valid]
    first = int(np.floor(seconds[0] / 3600))
    last = int(np.floor(seconds[-1] / 3600))
    if last - first > 24 * 366 * 20 or last <= first:
        raise ValueError('Unexpected REFIT timestamp span')
    energy, covered = np.zeros(last - first + 1), np.zeros(last - first + 1)
    slot = np.floor(t / 3600).astype(np.int64) - first
    head = np.minimum(dt, (np.floor(t / 3600) + 1) * 3600 - t)
    np.add.at(energy, slot, watts * head / 3_600_000)
    np.add.at(covered, slot, head)
    tail = dt - head
    crosses = tail > 0
    np.add.at(energy, slot[crosses] + 1, watts[crosses] * tail[crosses] / 3_600_000)
    np.add.at(covered, slot[crosses] + 1, tail[crosses])
    if np.any(covered > 3600 + 1e-5):
        raise AssertionError('Overlapping coverage after duplicate resolution')
    full = np.isclose(covered, 3600, atol=1e-6, rtol=0)
    hourly = pd.DataFrame({'timestamp': pd.to_datetime((np.arange(first, last + 1) + 1) * 3600, unit='s', utc=True),
                          'y': np.where(full, energy, np.nan), 'coverage_seconds': covered,
                          'observed_energy_kwh': energy})
    # Never extend beyond the final observed timestamp.
    hourly = hourly[hourly.timestamp <= series.index[-1]].reset_index(drop=True)
    facts.update(first_timestamp=series.index[0].isoformat(), last_timestamp=series.index[-1].isoformat(),
                 interval_median_seconds=float(np.median(delta)), gaps_over_hold_limit=int((delta > maximum_hold_seconds).sum()),
                 expected_hours=len(hourly), complete_hours=int(hourly.y.notna().sum()),
                 complete_fraction=float(hourly.y.notna().mean()),
                 at_least_95pct_covered_hours=int(hourly.coverage_seconds.ge(3420).sum()),
                 maximum_hold_seconds=maximum_hold_seconds)
    return hourly, facts
