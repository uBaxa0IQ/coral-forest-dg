"""Prepare split candidates for HEAPO equipment and the EWELD heat label."""
from hashlib import sha256
from pathlib import Path
import sys
import zipfile

import pandas as pd

from prepare_shift_support import CATALOG, OUT, REPORT, issue_support, issue_weather, series

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vkr_energy.study.common import digest_file, read, write

ROOT = Path(__file__).resolve().parents[1]


def frozen_panel(summary_name):
    summary = read(REPORT / f'{summary_name}_summary.json')['panel']
    path = ROOT / summary['file']
    if digest_file(path) != summary['sha256']:
        raise ValueError(f'Unexpected input panel: {path.name}')
    return pd.read_parquet(path)


def rank(tag, object_id):
    return sha256(f'{tag}:{object_id}'.encode()).hexdigest()


def save_split(name, frame):
    if frame.duplicated(['object_id', 'issue']).any():
        raise ValueError(f'Duplicate issue keys in {name}')
    source, target = (frame[frame.role.eq(role)] for role in ['source', 'target_development'])
    if source.empty or target.empty or set(source.object_id) & set(target.object_id):
        raise ValueError(f'Insufficient or overlapping partitions in {name}')
    if source.issue.max() + pd.Timedelta(hours=23) >= target.issue.min():
        raise ValueError(f'Temporal contamination in {name}')
    path = OUT / f'{name}_development_issues.parquet'
    tmp = path.with_suffix('.partial')
    frame.to_parquet(tmp, index=False, compression='zstd')
    tmp.replace(path)
    counts = frame.groupby(['role', 'group', 'regime'], as_index=False).agg(objects=('object_id', 'nunique'),
        days=('issue', 'nunique'), object_days=('object_id', 'size'))
    counts.to_csv(REPORT / f'{name}_split_support.csv', index=False)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest_file(path), support=counts.to_dict('records'))


def heapo():
    panel = frozen_panel('heapo').query('station in ["8jB", "Hg"]')
    metadata = panel[['object_id', 'station', 'heat_pump_type']].drop_duplicates().set_index('object_id', verify_integrity=True)
    target_homes = set()
    for _, cohort in metadata.groupby(['station', 'heat_pump_type']):
        ordered = sorted(cohort.index, key=lambda oid: rank('heapo_s17', oid))
        target_homes.update(ordered[:max(1, round(len(ordered)/3))])
    weather = {}
    for station, part in panel.groupby('station'):
        values = part[['timestamp', 'temperature_observed_c']].drop_duplicates().set_index('timestamp', verify_integrity=True)
        weather[station] = issue_weather(values.sort_index().temperature_observed_c.asfreq('h'), 0, cold=True)
    cases = []
    for oid, part in panel.groupby('object_id'):
        station, pump = metadata.loc[oid]
        energy = part.set_index('timestamp').energy_kwh.sort_index()
        days = issue_support(energy, weather[station], 0, station, oid, pump)
        cases.append(days[days.regime.eq('ordinary')])
    frame = pd.concat(cases, ignore_index=True)
    source = frame[frame.issue.dt.year.le(2021) & ~frame.object_id.isin(target_homes)].assign(role='source')
    target = frame[frame.issue.dt.year.ge(2022) & frame.object_id.isin(target_homes)].assign(role='target_development')
    rows = pd.concat([source, target], ignore_index=True)
    supported = rows.groupby(['role', 'station', 'issue']).group.transform('nunique').eq(2)
    result = save_split('heapo_s17', rows[supported].copy())
    result['conditions'] = 'Common station, date and moderate weather within role. Provisional hourly time convention.'
    return result


def published_event_dates(path):
    heat, compound = set(), set()
    names = {'02High temperature_interval.csv': heat, '04High heat and humidty_interval.csv': compound}
    with zipfile.ZipFile(path) as archive:
        for name, dates in names.items():
            intervals = pd.read_csv(archive.open(f'EWELD/Extreme Weather/EW_CT2/{name}'), usecols=[1, 2])
            for start, end in intervals.itertuples(index=False, name=None):
                a, b = (pd.Timestamp(t).normalize().tz_localize('Asia/Shanghai') for t in (start, end))
                dates.update(pd.date_range(a, b, freq='D'))
    return heat, compound


def eweld():
    panel = frozen_panel('eweld').query('sector == "L"')
    path = CATALOG / 'EWELD_original.zip'
    if digest_file(path) != read(path.with_suffix('.zip.download.json'))['sha256']:
        raise ValueError('EWELD source archive changed')
    heat, compound = published_event_dates(path)
    with zipfile.ZipFile(path) as archive:
        raw = pd.read_csv(archive.open('EWELD/Weather Data/W2.csv'), usecols=['Time', 'Temperature(F)'])
    quarters = (series(raw, 'Time', 'Temperature(F)', 'Asia/Shanghai')-32)*5/9
    weather = quarters.resample('h').max().where(quarters.resample('h').count().eq(4))
    days = issue_weather(weather, 0, cold=False)
    complete_event_label = weather.resample('D').count().eq(24)
    days = days[complete_event_label.reindex(days.index, fill_value=False) & days.index.month.isin(range(5, 10))].copy()
    days['regime'] = 'no_heat_label'
    days.loc[days.index.isin(compound), 'regime'] = 'compound_heat'
    days.loc[days.index.isin(heat), 'regime'] = 'publisher_heat'
    days = days[~days.regime.eq('compound_heat')]
    cases = []
    for oid, part in panel.groupby('object_id'):
        energy = part.set_index('timestamp').energy_kwh.sort_index()
        cases.append(issue_support(energy, days, 0, 'CT2', oid, 'real_estate'))
    frame = pd.concat(cases, ignore_index=True)
    ordered = sorted(frame.object_id.unique(), key=lambda oid: rank('eweld_s34', oid))
    target_homes = set(ordered[:round(len(ordered)/3)])
    source = frame[frame.issue.dt.year.le(2019) & ~frame.object_id.isin(target_homes)].assign(role='source')
    target = frame[frame.issue.dt.year.eq(2020) & frame.object_id.isin(target_homes)].assign(role='target_development')
    result = save_split('eweld_s34', pd.concat([source, target], ignore_index=True))
    result['conditions'] = 'CT2 real-estate accounts, May to September. Publisher heat label is for evaluation strata only. Provisional hour convention.'
    return result


def schools():
    panel = frozen_panel('schools')
    path = CATALOG / 'PSS_original_v1.zip'
    if digest_file(path) != read(path.with_suffix('.zip.download.json'))['sha256']:
        raise ValueError('PSS source archive changed')
    school_names = sorted(panel.object_id.unique(), key=lambda oid: rank('pss_s31', oid))
    target_homes = set(school_names[:round(len(school_names)/3)])
    calendars = []
    invalid_calendar_rows = 0
    with zipfile.ZipFile(path) as archive:
        members = {Path(name).stem: name for name in archive.namelist() if '/enhanced_data/' in name and name.endswith('.csv')}
        for school in school_names:
            labels = pd.read_csv(archive.open(members[school]), usecols=['timestamp', 'holidayType', 'schoolDay'])
            labels['date'] = pd.to_datetime(labels.pop('timestamp'), errors='raise').dt.normalize()
            # S46 has repeated strings such as 'yesyes'; use the consistent labels from other schools.
            valid_label = labels.schoolDay.isin(['yes', 'no']) & labels.holidayType.str.fullmatch(
                r'No Holiday|Country Holiday|Term [1-4] Holiday', na=False)
            invalid_calendar_rows += int((~valid_label).sum())
            labels = labels.loc[valid_label]
            labels = labels.drop_duplicates()
            if not labels.date.is_unique:
                raise ValueError(f'Unexpected calendar labels in {school}')
            calendars.append(labels.assign(object_id=school))
    common = pd.concat(calendars, ignore_index=True)
    if common.groupby('date')[['holidayType', 'schoolDay']].nunique().gt(1).any().any():
        raise ValueError('Calendar differs between PSS schools')
    common = common.drop_duplicates('date').set_index('date')
    common.index = pd.DatetimeIndex(common.index).tz_localize('Africa/Johannesburg')
    school_day = common.schoolDay.eq('yes') & common.holidayType.eq('No Holiday')
    vacation = common.holidayType.str.fullmatch(r'Term [1-4] Holiday') & (common.index.dayofweek < 5)
    regimes = pd.concat([common.loc[school_day].assign(regime='school_day'), common.loc[vacation].assign(regime='vacation')])
    cases = []
    for school, part in panel.groupby('object_id'):
        part = part.set_index('timestamp').sort_index().asfreq('h')
        available = part.energy_kwh.notna()
        positive = part.complete_if_zero_masked.eq(True)
        valid = available.rolling(168).sum().shift(2).eq(168) & available.rolling(24).sum().shift(-23).eq(24)
        strict = positive.rolling(168).sum().shift(2).eq(168) & positive.rolling(24).sum().shift(-23).eq(24)
        matching = regimes.loc[regimes.index.intersection(part.index[valid & (part.index.hour == 0)])]
        matching = matching.rename_axis('issue')
        cases.append(matching.reset_index().assign(object_id=school, group='school', all_positive=strict.reindex(matching.index).to_numpy()))
    rows = pd.concat(cases, ignore_index=True)
    cutoff = pd.Timestamp('2023-08-01', tz='Africa/Johannesburg')
    source = rows[rows.issue.lt(cutoff) & ~rows.object_id.isin(target_homes)].assign(role='source')
    target = rows[rows.issue.ge(cutoff) & rows.object_id.isin(target_homes)].assign(role='target_development')
    frame = pd.concat([source, target], ignore_index=True)
    result = save_split('pss_s31', frame)
    strict = frame[frame.all_positive].groupby(['role', 'regime'], as_index=False).agg(
        schools=('object_id', 'nunique'), days=('issue', 'nunique'), object_days=('object_id', 'size'))
    strict.to_csv(REPORT / 'pss_s31_positive_sensitivity.csv', index=False)
    result['conditions'] = 'Raw energy, published weekday vacation and school calendars. Positive-only coverage is a separate sensitivity.'
    result['malformed_calendar_rows_ignored'] = invalid_calendar_rows
    return result


if __name__ == '__main__':
    result = dict(heapo=heapo(), eweld=eweld(), schools=schools(), model_fits=0)
    write(REPORT / 'followup_splits.json', result)
    print(result)
