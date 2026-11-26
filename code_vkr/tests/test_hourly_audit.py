import numpy as np
import pandas as pd
import pytest
from vkr_energy.hourly_audit import energy_halfhours, power_to_hourly


def test_halfhour_energy_end_labels_and_conservation():
    frame = pd.DataFrame({'DateTime': ['2013-01-01 00:30', '2013-01-01 01:00'],
                          'KWH/hh (per half hour)': [.2, .3]})
    hourly, facts = energy_halfhours(frame, end='2013-01-02')
    assert hourly.timestamp.iloc[0] == pd.Timestamp('2013-01-01 01:00', tz='UTC')
    assert hourly.y.iloc[0] == pytest.approx(.5)
    assert hourly.y.notna().sum() == 1
    assert facts['observed_energy_kwh'] == pytest.approx(.5)


def test_duplicate_readings_are_not_double_counted_and_conflicts_stay_missing():
    frame = pd.DataFrame({'DateTime': ['2013-01-01 00:30'] * 2 + ['2013-01-01 01:00'] * 2,
                          'KWH/hh (per half hour)': [.2, .2, .3, .4]})
    hourly, facts = energy_halfhours(frame, end='2013-01-02')
    assert facts['duplicate_rows'] == 2 and facts['conflicting_timestamps'] == 1
    assert hourly.y.isna().all()


def power(seconds, watts):
    return pd.DataFrame({'Unix': 1356998400 + np.asarray(seconds), 'Aggregate': watts})


def test_constant_one_kw_produces_one_kwh_per_full_hour():
    hourly, facts = power_to_hourly(power(np.arange(0, 7201, 8), 1000))
    np.testing.assert_allclose(hourly.y, [1., 1.])
    np.testing.assert_allclose(hourly.coverage_seconds, [3600., 3600.])
    assert facts['complete_hours'] == 2


def test_boundaries_split_energy_and_do_not_extrapolate_last_sample():
    hourly, _ = power_to_hourly(power([3596, 3604, 7200], [1000, 2000, 999999]))
    np.testing.assert_allclose(hourly.observed_energy_kwh, [4 / 3600, (4 + 2 * 16) / 3600])
    assert hourly.y.isna().all()


def test_long_gap_not_bridged_or_rescaled():
    hourly, _ = power_to_hourly(power([0, 8, 3592, 3600], 1000))
    assert hourly.coverage_seconds.iloc[0] == 32
    assert hourly.y.isna().all()


def test_future_power_changes_cannot_change_past_hour():
    frame = power(np.arange(0, 7201, 8), 1000)
    before, _ = power_to_hourly(frame)
    frame.loc[frame.Unix >= 1357002000, 'Aggregate'] = 100000
    after, _ = power_to_hourly(frame)
    assert before.y.iloc[0] == after.y.iloc[0]


def test_nan_reading_interrupts_coverage_and_zero_is_a_real_reading():
    frame = power(np.arange(0, 3601, 8), 0.)
    clean, _ = power_to_hourly(frame)
    assert clean.y.iloc[0] == 0
    frame.loc[10, 'Aggregate'] = np.nan
    broken, _ = power_to_hourly(frame)
    assert broken.y.isna().all() and broken.coverage_seconds.iloc[0] == 3592
