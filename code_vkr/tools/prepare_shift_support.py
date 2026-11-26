"""Prepare development panels and count cross-domain support without fitting models."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import digest_file, read, write

DATA = ROOT / 'data'
CATALOG = DATA / 'dataset_catalog_v1'
OUT = DATA / 'shift_support_v1'
REPORT = ROOT.parent / 'vkr/results/shift_support_v1'


def verify(path):
    sha = digest_file(path)
    if sha != read(path.with_suffix(path.suffix + '.download.json'))['sha256']:
        raise ValueError(f'Download checksum differs: {path.name}')
    return sha


def series(frame, time, value, zone):
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame[time], errors='raise'))
    timestamps = timestamps.tz_localize(zone) if timestamps.tz is None else timestamps.tz_convert(zone)
    if not timestamps.is_unique:
        # Some school meters have conflicting duplicates. Mask every copy.
        distinct = ~timestamps.duplicated(keep=False)
        frame, timestamps = frame.loc[distinct], timestamps[distinct]
    result = pd.Series(pd.to_numeric(frame[value], errors='coerce').to_numpy(), index=timestamps).sort_index()
    return result.where(np.isfinite(result))


def hourly(energy, minutes, interval_end=False):
    frequency = f'{minutes}min'
    if not energy.index.floor(frequency).equals(energy.index):
        raise ValueError('Energy rows are off the original time grid')
    if interval_end:
        energy = energy.shift(freq=f'-{minutes}min')
    return energy.where(energy.ge(0)).resample('h').sum(min_count=60 // minutes).rename('energy_kwh')


def save_panel(name, panels):
    panel = pd.concat(panels, ignore_index=True)
    if panel.duplicated(['object_id', 'timestamp']).any():
        raise ValueError(f'Duplicate panel keys: {name}')
    path = OUT / f'{name}_hourly.parquet'
    temporary = path.with_suffix('.partial')
    panel.to_parquet(temporary, index=False, compression='zstd')
    temporary.replace(path)
    return dict(file=path.relative_to(ROOT).as_posix(), rows=len(panel), objects=int(panel.object_id.nunique()), sha256=digest_file(path))


def issue_weather(weather, issue_hour, cold):
    # Completed hours only. One-hour lag also guards unknown weather label latency.
    trailing = weather.rolling(24, min_periods=24)
    value = (trailing.mean() if cold else trailing.max()).shift(2)
    value = value[value.index.hour == issue_hour]
    if cold:
        extreme, ordinary = value.le(0), value.between(3, 10)
    else:
        extreme, ordinary = value.ge(35), value.between(22, 30)
    return pd.DataFrame(dict(weather_24h_c=value, regime=np.select([extreme, ordinary], ['extreme', 'ordinary'], default='other')))


def issue_support(energy, weather_days, issue_hour, station, object_id, group):
    valid = energy.reindex(pd.date_range(energy.index.min(), energy.index.max(), freq='h')).notna()
    # Forecast 24 hours. Use 168 contiguous past hours ending two hours before issue.
    has_history = valid.rolling(168).sum().shift(2).eq(168)
    has_targets = valid.rolling(24).sum().shift(-23).eq(24)
    valid = has_history & has_targets
    issues = valid.index[valid & (valid.index.hour == issue_hour)]
    eligible = weather_days.reindex(issues).dropna()
    eligible.index.name = 'issue'
    return eligible.reset_index().assign(station=station, object_id=object_id, group=group)


def summarize(name, cases):
    records = pd.concat(cases, ignore_index=True)
    records['year'] = records.issue.dt.year
    daily = records.groupby(['year', 'station', 'group', 'regime', 'issue'], as_index=False).object_id.nunique()
    daily = daily.rename(columns={'object_id': 'objects'})
    # Join contiguous days into episodes per station. Report year and group support,
    # without treating simultaneous observations from many meters as separate events.
    episodes = []
    for (year, station, group), frame in daily[daily.regime.eq('extreme')].groupby(['year', 'station', 'group']):
        frame = frame.sort_values('issue').copy()
        days = frame.issue.dt.tz_localize(None).dt.normalize()
        frame['episode'] = days.diff().ne(pd.Timedelta(days=1)).cumsum()
        for _, block in frame.groupby('episode'):
            episodes.append(dict(year=year, station=station, group=group, start=block.issue.iloc[0].isoformat(),
                                 days=len(block), min_objects=int(block.objects.min()), max_objects=int(block.objects.max())))
    daily.to_csv(REPORT / f'{name}_eligible_days.csv', index=False)
    pd.DataFrame(episodes, columns=['year', 'station', 'group', 'start', 'days', 'min_objects', 'max_objects']).to_csv(
        REPORT / f'{name}_extreme_episodes.csv', index=False)
    records.groupby(['year', 'station', 'group', 'regime']).agg(
        objects=('object_id', 'nunique'), issue_days=('issue', 'nunique'), object_days=('object_id', 'size')
    ).reset_index().to_csv(REPORT / f'{name}_support.csv', index=False)
    if name == 'heapo':
        pairs = daily.pivot(index=['year', 'station', 'regime', 'issue'], columns='group', values='objects').fillna(0)
        pairs.reset_index().to_csv(REPORT / 'heapo_pump_overlap.csv', index=False)
    return dict(eligible_object_days=len(records), extreme_object_days=int(records.regime.eq('extreme').sum()),
                station_group_extreme_episodes=len(episodes), groups=sorted(records.group.unique()))


def eweld():
    path = CATALOG / 'EWELD_original.zip'
    archive_hash = verify(path)
    panels, cases, sensitivity, event_dates = [], [], [], {}
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        city = pd.read_csv(archive.open('EWELD/User Location/U_CT2.csv')).iloc[:, 0].astype(str)
        city_ids = set(city)
        weather_frame = pd.read_csv(archive.open('EWELD/Weather Data/W2.csv'), usecols=['Time', 'Temperature(F)'])
        weather = (series(weather_frame, 'Time', 'Temperature(F)', 'Asia/Shanghai') - 32) * (5 / 9)
        weather = weather.resample('h').max().where(weather.resample('h').count().eq(4))
        weather_days = issue_weather(weather, 0, cold=False)
        event_directory = 'EWELD/Extreme Weather/EW_CT2/'
        for event, prefixes in {'publisher_heat': ('02',), 'publisher_typhoon': ('10', '11', '12')}.items():
            days = set()
            for member in members:
                if not member.startswith(event_directory) or not Path(member).name.startswith(prefixes):
                    continue
                intervals = pd.read_csv(archive.open(member), usecols=[1, 2])
                for start, stop in intervals.itertuples(index=False, name=None):
                    first = pd.Timestamp(start).normalize().tz_localize('Asia/Shanghai')
                    last = pd.Timestamp(stop).normalize().tz_localize('Asia/Shanghai')
                    days.update(pd.date_range(first, last, freq='D'))
            event_dates[event] = days
        candidates = [n for n in members if n.startswith('EWELD/Electricity Consumption/')
                      and n.endswith('.csv') and Path(n).stem in city_ids
                      and n.split('/')[2] in {'G', 'I', 'L', 'P', 'Q'}]
        for member in candidates:
            oid, sector = Path(member).stem, member.split('/')[2]
            if int(sha256(f'shift_support_v1:{oid}'.encode()).hexdigest()[:8], 16) % 4 == 0:
                continue
            raw = series(pd.read_csv(archive.open(member)), 'Time', 'Value', 'Asia/Shanghai')
            raw = raw[raw.index.year <= 2020]
            if raw.empty:
                continue
            # :15 is the first sample in the release. Compare both conventions
            # before assigning final hour labels in a frozen experiment.
            end = hourly(raw, 15, interval_end=True)
            start = hourly(raw, 15)
            support = issue_support(end, weather_days, 0, 'CT2', oid, sector)
            cases.append(support)
            alternative = issue_support(start, weather_days, 0, 'CT2', oid, sector)
            sensitivity.append(dict(object_id=oid, sector=sector, complete_hours_end=int(end.notna().sum()),
                complete_hours_start=int(start.notna().sum()), hot_days_end=int(support.regime.eq('extreme').sum()),
                hot_days_start=int(alternative.regime.eq('extreme').sum())))
            panels.append(end.to_frame().assign(object_id=oid, sector=sector, temperature_observed_c=weather.reindex(end.index))
                          .dropna(subset=['energy_kwh']).rename_axis('timestamp').reset_index())
    pd.DataFrame(sensitivity).to_csv(REPORT / 'eweld_interval_sensitivity.csv', index=False)
    keys = pd.concat(cases, ignore_index=True)
    events = []
    for event, days in event_dates.items():
        selected = keys[keys.issue.isin(days)]
        for (year, sector), frame in selected.groupby([selected.issue.dt.year, 'group']):
            events.append(dict(event=event, year=year, sector=sector, objects=int(frame.object_id.nunique()),
                               issue_days=int(frame.issue.nunique()), object_days=len(frame)))
    pd.DataFrame(events, columns=['event', 'year', 'sector', 'objects', 'issue_days', 'object_days']).to_csv(
        REPORT / 'eweld_publisher_event_support.csv', index=False)
    return dict(archive_sha256=archive_hash, eligible_sector_candidates=len(candidates),
                panel=save_panel('eweld_ct2_dev', panels), support=summarize('eweld', cases),
                interval_semantics='Provisional interval-end convention, alternative counted. Observed weather requires a lag when used in forecasts.')


def heapo():
    path = DATA / 'heapo_original/heapo_data.zip'
    archive_hash = verify(path)
    earlier = ROOT.parent / 'vkr/results/research_reset_v1/heapo_metadata/previsit_quality.csv'
    reserves = ROOT.parent / 'vkr/results/heapo_visit_audit_v1/cohort.csv'
    cohort = pd.read_csv(earlier)
    reserve = pd.read_csv(reserves).query('reserved').Household_ID
    candidates = cohort[cohort.eligible & cohort.heat_pump_type.notna()]
    development = candidates[~candidates.household_id.isin(reserve)].copy()
    panels, cases, alignment = [], [], []
    with zipfile.ZipFile(path) as archive:
        weather = {}
        for row in development.itertuples(index=False):
            station, oid = row.weather_id, row.household_id
            if station not in weather:
                frame = pd.read_csv(archive.open(f'heapo_data/weather_data/hourly/{station}.csv'), sep=';')
                temp = series(frame, 'Timestamp', 'Temperature_avg_hourly', 'UTC').asfreq('h')
                weather[station] = temp, issue_weather(temp, 0, cold=True)
            temp, weather_days = weather[station]
            source = f'heapo_data/smart_meter_data/15min/{oid}.csv'
            raw = series(pd.read_csv(archive.open(source), sep=';', usecols=['Timestamp', 'kWh_received_Total']),
                         'Timestamp', 'kWh_received_Total', 'UTC')
            raw = raw.loc[(raw.index >= pd.Timestamp(row.window_start)) & (raw.index < pd.Timestamp(row.window_end))]
            energy = hourly(raw, 15)
            cases.append(issue_support(energy, weather_days, 0, station, oid, row.heat_pump_type))
            panels.append(energy.to_frame().assign(object_id=oid, station=station, heat_pump_type=row.heat_pump_type,
                temperature_observed_c=temp.reindex(energy.index)).dropna(subset=['energy_kwh']).rename_axis('timestamp').reset_index())
            daily_path = f'heapo_data/smart_meter_data/daily/{oid}.csv'
            if daily_path in archive.namelist():
                daily = series(pd.read_csv(archive.open(daily_path), sep=';', usecols=['Timestamp', 'kWh_received_Total']),
                               'Timestamp', 'kWh_received_Total', 'UTC')
                # The published daily files are labeled at 23:59:59 UTC.
                if not daily.index.equals(daily.index.normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)):
                    continue
                measured = daily.set_axis(daily.index.normalize())
                start = energy.resample('D').sum(min_count=24)
                end = hourly(raw, 15, interval_end=True).resample('D').sum(min_count=24)
                joined = pd.concat([measured.rename('measured'), start.rename('start'), end.rename('end')], axis=1).dropna()
                if len(joined):
                    alignment.append(dict(object_id=oid, matched_days=len(joined),
                        start_median_absolute_kwh=float((joined.start - joined.measured).abs().median()),
                        end_median_absolute_kwh=float((joined.end - joined.measured).abs().median())))
    pd.DataFrame(alignment).to_csv(REPORT / 'heapo_interval_alignment.csv', index=False)
    return dict(archive_sha256=archive_hash, known_pump_eligible=len(candidates), reserved_excluded=len(candidates)-len(development),
                panel=save_panel('heapo_previsit_dev', panels), support=summarize('heapo', cases),
                feature_note='Reported heat pump class for grouping. Historical availability of survey fields requires separate verification.')


def ortsnetz():
    path = DATA / 'ortsnetz/development_hourly.parquet'
    weather_file = DATA / 'ortsnetz/weather_klo_2023_2024.parquet'
    cohort = pd.read_csv(ROOT.parent / 'vkr/results/ortsnetz_regime_audit_v1/cohort.csv', dtype={'equipment': str})
    cohort = cohort.query('eligible_winter and not reserved and scheme == "ripple_reference"')
    known = set(cohort.meter)
    panel = pd.read_parquet(path, filters=[('meter', 'in', list(known))])
    if set(panel.meter) != known:
        raise ValueError('Unexpected OrtsNetz reference cohort')
    temp = pd.read_parquet(weather_file).set_index('timestamp_utc').temperature_c.asfreq('h')
    weather_days = issue_weather(temp, 0, cold=True)
    cases = [issue_support(part.set_index('timestamp_utc').y.sort_index(), weather_days, 0, 'Kloten', meter, 'reference')
             for meter, part in panel.groupby('meter')]
    target_meters = {int(meter) for meter in known
                     if int(sha256(f'ortsnetz_cold_development:{meter}'.encode()).hexdigest()[:8], 16) % 4 == 0}
    issues = pd.concat(cases, ignore_index=True)
    issues = issues[issues.regime.isin(['ordinary', 'extreme'])]
    source = issues[issues.issue.dt.year.eq(2023) & ~issues.object_id.isin(target_meters)]
    target = issues[issues.issue.dt.year.eq(2024) & issues.object_id.isin(target_meters)]
    if set(source.object_id) & set(target.object_id) or not (source.issue.max() < target.issue.min()):
        raise ValueError('OrtsNetz split overlaps in homes or time')
    pilot = pd.concat([source.assign(role='source'), target.assign(role='target_development')], ignore_index=True)
    if pilot.duplicated(['object_id', 'issue']).any():
        raise ValueError('OrtsNetz split has duplicate issues')
    pilot_path = OUT / 'ortsnetz_cold_development_issues.parquet'
    temporary = pilot_path.with_suffix('.partial')
    pilot.to_parquet(temporary, index=False, compression='zstd')
    temporary.replace(pilot_path)
    pilot.groupby(['role', 'regime']).agg(objects=('object_id', 'nunique'), issue_days=('issue', 'nunique'),
        object_days=('object_id', 'size')).reset_index().to_csv(REPORT / 'ortsnetz_development_split_support.csv', index=False)
    return dict(existing_panel=path.relative_to(ROOT).as_posix(), objects=len(known), weather_sha256=digest_file(weather_file),
                development_issue_file=pilot_path.relative_to(ROOT).as_posix(), development_issue_sha256=digest_file(pilot_path),
                support=summarize('ortsnetz', cases), scope='Development reference houses without pilot HP/WH control flags')


def schools():
    path = CATALOG / 'PSS_original_v1.zip'
    archive_hash = verify(path)
    panels, quality = [], []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        raw_names = [n for n in names if re.search(r'/raw_data/S\d+\.csv$', n)]
        for member in raw_names:
            oid = Path(member).stem
            if not re.fullmatch(r'S(?:[1-9]|[1-4]\d|5[0-3])', oid):
                continue
            if int(sha256(f'shift_support_v1:{oid}'.encode()).hexdigest()[:8], 16) % 4 == 0:
                continue
            raw_frame = pd.read_csv(archive.open(member))
            raw = series(raw_frame, 'timestamp', 'kWh', 'Africa/Johannesburg')
            clean = series(pd.read_csv(archive.open(member.replace('/raw_data/', '/clean_data/'))),
                           'timestamp', 'kWh', 'Africa/Johannesburg')
            raw = raw.where(raw.ge(0))
            timestamps = clean.dropna().index.intersection(raw.dropna().index)
            equal = np.isclose(raw.reindex(timestamps), clean.reindex(timestamps), rtol=0, atol=1e-8)
            observations = hourly(raw, 30)
            nonzero = hourly(raw.where(raw.gt(0)), 30)
            quality.append(dict(school=oid, raw_rows=len(raw_frame), ambiguous_duplicate_rows=len(raw_frame)-len(raw),
                raw_zero_half_hours=int(raw.eq(0).sum()), raw_complete_hours=int(observations.notna().sum()),
                complete_hours_if_zero_masked=int(nonzero.notna().sum()), clean_changes_on_comparable_half_hours=int((~equal).sum()),
                clean_new_valid_timestamps=int(clean.dropna().index.difference(raw.dropna().index).size)))
            panels.append(observations.to_frame().assign(object_id=oid, complete_if_zero_masked=nonzero.notna())
                          .dropna(subset=['energy_kwh']).rename_axis('timestamp').reset_index())
        metadata = next(n for n in names if n.endswith('/metadata.xlsx'))
        (OUT / 'pss_original_metadata.xlsx').write_bytes(archive.read(metadata))
    frame = pd.DataFrame(quality)
    frame.to_csv(REPORT / 'pss_quality.csv', index=False)
    bdg = pd.read_csv(DATA / 'bdg2/metadata/metadata.csv')
    used = pd.read_csv(ROOT.parent / 'vkr/results/forecast_1h_budget_v2/cohort.csv', usecols=['building_id'])
    subtypes = ['K-12 School', 'Primary/Secondary Classroom', 'School']
    school_meters = bdg[bdg.sub_primaryspaceusage.isin(subtypes) & bdg.electricity.eq('Yes')].copy()
    school_meters['previous_forecast_cohort'] = school_meters.building_id.isin(used.building_id)
    school_meters.groupby(['site_id', 'sub_primaryspaceusage', 'previous_forecast_cohort']).size().rename('meter_columns').to_csv(
        REPORT / 'bdg2_school_metadata_counts.csv')
    dgs_file = next((CATALOG / 'energybench').rglob('DGS-1H.parquet'))
    import pyarrow.parquet as pq
    dgs = [name for name in pq.ParquetFile(dgs_file).schema.names if re.search(r'\b(elementary|middle|high)\s+(school|sch)\b', name, re.I)]
    pd.DataFrame({'candidate_column': dgs}).to_csv(REPORT / 'dgs_school_name_candidates.csv', index=False)
    return dict(archive_sha256=archive_hash, panel=save_panel('pss_raw_dev', panels),
        raw_schools=len(raw_names), pss_development=len(frame), bdg2_school_like_electric_meter_columns=len(school_meters),
        dgs_school_name_matches=len(dgs), pss_changed_half_hours=int(frame.clean_changes_on_comparable_half_hours.sum()),
        scope='PSS raw, provisional labels. DGS names and BDG2 metadata counts are upper bounds before school identity and channel audit.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = dict(eweld=eweld, heapo=heapo, ortsnetz=ortsnetz, schools=schools)
    parser.add_argument('dataset', choices=tasks)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    result = tasks[args.dataset]()
    write(REPORT / f'{args.dataset}_summary.json', result | {'model_fits': 0, 'forecast_errors_read': False})
    print(result, flush=True)


if __name__ == '__main__':
    main()
