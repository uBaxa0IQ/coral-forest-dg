"""Run data-supported EWELD, HEAPO and PSS hypotheses in the screening batch."""
import argparse
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from shift_screen import REPORT, ROOT, VKR, digest_file, eligible_issues, match_domains, match_events, rank, run_case, write
from prepare_shift_followups import frozen_panel
from prepare_shift_support import hourly, series
from vkr_energy.study.common import read

DATA = ROOT / 'data'
PREPARED = VKR / 'results/shift_support_v1'
EWELD = DATA / 'dataset_catalog_v1/EWELD_original.zip'
HEAPO = DATA / 'heapo_original/heapo_data.zip'
CT2_ZONE = 'Asia/Shanghai'


def load_split(name):
    source = read(PREPARED / 'followup_splits.json')[name]
    path = ROOT / source['path']
    if digest_file(path) != source['sha256']:
        raise ValueError(f'Changed frozen split: {path.name}')
    return pd.read_parquet(path)


def energy_series(panel):
    return {oid: part.set_index('timestamp').energy_kwh.sort_index() for oid, part in panel.groupby('object_id')}


def event_screen(name, cases, energy, temperatures, zone, hot, ordinary, description, humidity=None, extras=(), histories=(24,168)):
    source = cases[cases.role.eq('source')]
    target = cases[cases.role.eq('target_development')]
    arms, pairs = match_events(source, hot, ordinary, name)
    selection = dict(kind='event', event=hot, control=ordinary, description=description)
    out = REPORT / name
    out.mkdir(parents=True, exist_ok=True)
    cases.groupby(['role', 'group', 'station'], as_index=False).agg(objects=('object_id', 'nunique'), dates=('issue', 'nunique'),
        object_days=('issue', 'size')).to_csv(out / 'available_support.csv', index=False)
    if not target.group.eq(hot).any():
        write(out / 'status.json', dict(state='insufficient_support', reason='zero target event dates', evaluation=selection))
        return
    run_case(name, arms, target, energy, temperatures, zone, humidity, histories=histories,
             extras=extras, pairs=pairs, evaluation=selection)


def pss():
    panel = frozen_panel('schools')
    keys = load_split('schools').rename(columns={'regime': 'group'}).drop(columns='group').assign(
        group=lambda f: np.where(f.holidayType.eq('No Holiday'), 'school_day', 'vacation'), station='Western Cape')
    keys['known_vacation'] = keys.group.eq('vacation').astype(int)
    energy = energy_series(panel)
    for suffix, cases, extra in [('', keys, ()), ('_calendar', keys, ('known_vacation',)),
                                 ('_positive', keys[keys.all_positive], ('known_vacation',))]:
        event_screen('S31_pss' + suffix, cases, energy, None, 'Africa/Johannesburg', 'vacation', 'school_day',
            'Publisher weekday school calendar; positive-only windows are a sensitivity to ambiguous zero readings.',
            extras=extra, histories=(24,168) if suffix != '_positive' else (168,))


def pss_early_terms():
    panel = frozen_panel('schools')
    energy = energy_series(panel)
    roles = load_split('schools')[['object_id','role']].drop_duplicates().set_index('object_id',verify_integrity=True)
    path = DATA/'dataset_catalog_v1/PSS_original_v1.zip'
    if digest_file(path) != read(PREPARED/'schools_summary.json')['archive_sha256']:
        raise ValueError('Changed PSS original input')
    labels = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if '/enhanced_data/' not in member or not member.endswith('.csv'):
                continue
            raw = pd.read_csv(archive.open(member),usecols=['timestamp','schoolDay','holidayType'])
            raw = raw[raw.schoolDay.isin(['yes','no']) & raw.holidayType.str.fullmatch(
                r'No Holiday|Country Holiday|Term [1-4] Holiday',na=False)].copy()
            raw['issue'] = pd.to_datetime(raw.pop('timestamp')).dt.normalize().dt.tz_localize('Africa/Johannesburg')
            labels.append(raw.drop_duplicates())
    cal = pd.concat(labels,ignore_index=True).drop_duplicates()
    if not cal.issue.is_unique:
        raise ValueError('Published school calendars conflict')
    regular = cal.schoolDay.eq('yes') & cal.holidayType.eq('No Holiday')
    holidays = cal.holidayType.str.fullmatch(r'Term [1-4] Holiday') & cal.issue.dt.dayofweek.lt(5)
    cal = cal[regular | holidays].assign(group=lambda rows:np.where(rows.holidayType.eq('No Holiday'),'school_day','vacation'))
    cases = loads_to_cases({o:e for o,e in energy.items() if o in roles.index}, roles.assign(station='Western Cape'),
        pd.Timestamp('2022',tz='Africa/Johannesburg'),pd.Timestamp('2024',tz='Africa/Johannesburg'))
    cases = cases.merge(cal[['issue','group','holidayType']],on='issue',validate='many_to_one')
    cases['known_vacation'] = cases.group.eq('vacation').astype(int)
    for term, month, bounds in [(1,4,('2023-04-01','2023-05-01')),(2,6,('2023-06-26','2023-08-01'))]:
        a,b = (pd.Timestamp(d,tz='Africa/Johannesburg') for d in bounds)
        source = cases[cases.role.eq('source') & cases.issue.lt(a)]
        target = cases[cases.role.eq('target_development') & cases.issue.ge(a) & cases.issue.lt(b)]
        target = target[target.group.eq('school_day') | target.holidayType.eq(f'Term {term} Holiday')]
        event_screen(f'S31_pss_term{term}',pd.concat([source,target],ignore_index=True),energy,None,'Africa/Johannesburg',
            'vacation','school_day',f'Earlier held-out Term {term} in month {month}; training through the previous day.',
            extras=('known_vacation',))


def eweld_weather(archive):
    raw = pd.read_csv(archive.open('EWELD/Weather Data/W2.csv'), usecols=['Time', 'Temperature(F)', 'Humidity(%)'])
    hourly_temp = ((series(raw, 'Time', 'Temperature(F)', CT2_ZONE) - 32) * 5 / 9).resample('h')
    humid = series(raw, 'Time', 'Humidity(%)', CT2_ZONE)
    hourly_humid = humid.where(humid.between(0, 100)).resample('h')
    temp = hourly_temp.max().where(hourly_temp.count().eq(4))
    humidity = hourly_humid.mean().where(hourly_humid.count().eq(4))
    events = {}
    for member in archive.namelist():
        if not member.startswith('EWELD/Extreme Weather/EW_CT2/') or not member.endswith('.csv'):
            continue
        code = int(Path(member).name[:2])
        rows = pd.read_csv(archive.open(member), usecols=[1, 2])
        events[code] = {day for a,b in rows.itertuples(index=False, name=None) for day in pd.date_range(
            pd.Timestamp(a).normalize().tz_localize(CT2_ZONE), pd.Timestamp(b).normalize().tz_localize(CT2_ZONE), freq='D')}
    return {'CT2': temp}, {'CT2': humidity}, events


def loads_to_cases(energy, metadata, first, last):
    frames = []
    for oid, load in energy.items():
        if load.empty:
            continue
        full = eligible_issues(load)
        full = full[(full >= first) & (full < last)]
        data = dict(object_id=oid, issue=full)
        data.update(metadata.loc[oid].to_dict())
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def eweld():
    checksum = read(PREPARED / 'eweld_summary.json')['archive_sha256']
    if digest_file(EWELD) != checksum:
        raise ValueError('EWELD original archive has changed')
    panel = frozen_panel('eweld').query('sector == "L"')
    frozen = load_split('eweld')
    ids = frozen[['object_id', 'role']].drop_duplicates().set_index('object_id', verify_integrity=True)
    loads = energy_series(panel[panel.object_id.isin(ids.index)])
    with zipfile.ZipFile(EWELD) as archive:
        weather, humidity, events = eweld_weather(archive)
    first, last = [pd.Timestamp(str(year), tz=CT2_ZONE) for year in (2016, 2021)]
    pool = loads_to_cases(loads, ids.assign(station='CT2'), first, last)
    pool = pool[pool.issue.dt.month.between(4, 10) & ((pool.issue.dt.year < 2020) == pool.role.eq('source'))]
    temp = weather['CT2']
    days = temp.index[(temp.index.hour == 0) & temp.rolling(24).count().shift(2).eq(24)]
    pool = pool[pool.issue.isin(days)].copy()
    typhoon = set().union(*(events.get(c,set()) for c in (10, 11, 12)))
    rainy = set().union(*(events.get(c,set()) for c in (14, 16, 18)))
    inclement = set().union(*(events.get(c,set()) for c in range(5,19)))

    def classified(source, positive, clean, event, other):
        is_event = source.issue.isin(positive)
        accepted = is_event | source.issue.isin(clean)
        return source[accepted].assign(group=np.where(is_event[accepted], event, other))

    for ident, event_dates, event, other in [('S35_typhoon', typhoon, 'typhoon', 'calm'),
                                             ('S36_windy_rain', rainy, 'windy_rain', 'calm')]:
        ordinary = set(pool.issue) - inclement
        event_screen(ident, classified(pool, event_dates, ordinary, event, other), loads, weather, CT2_ZONE,
            event, other, 'CT2 real estate; publisher event and dates without wind, rain or tropical storm labels.', humidity)
    if not pool[pool.role.eq('target_development')].issue.isin(typhoon).any():
        early = loads_to_cases(loads, ids.assign(station='CT2'), first, pd.Timestamp('2019', tz=CT2_ZONE))
        early = early[((early.issue.dt.year < 2018) == early.role.eq('source')) & early.issue.dt.month.between(5,10)]
        clean = set(early.issue) - inclement
        event_screen('S35_typhoon_early', classified(early, typhoon, clean, 'typhoon', 'calm'), loads, weather, CT2_ZONE,
            'typhoon', 'calm', 'Secondary 2018 window due to zero events in 2020; same development house IDs.', humidity)
    event_screen('S38_compound_heat', classified(pool, events.get(4,set()), events.get(2,set()), 'humid_heat', 'heat'),
        loads, weather, CT2_ZONE, 'humid_heat', 'heat', 'Publisher compound heat/humidity versus high temperature alone.', humidity)
    change = temp.rolling(24, min_periods=24).mean().shift(2).diff(24).abs()
    by_date = pool[['issue', 'role']].drop_duplicates().assign(change=lambda d: d.issue.map(change))
    thresholds = by_date.loc[by_date.role.eq('source'), 'change'].quantile([.5,.85])
    changes = pool.issue.map(change)
    jump = pool[changes.ge(thresholds.loc[.85]) | changes.le(thresholds.loc[.5])].copy()
    jump['group'] = np.where(jump.issue.map(change).ge(thresholds.loc[.85]), 'rapid', 'stable')
    event_screen('S37_temperature_change', jump, loads, weather, CT2_ZONE, 'rapid', 'stable',
        f'Causal absolute change in adjacent trailing 24-hour means; source quantiles 0.50={thresholds.loc[.5]:.2f} and 0.85={thresholds.loc[.85]:.2f} C.', humidity)


def eweld_sectors(fold=0):
    summary = read(PREPARED / 'eweld_summary.json')
    if digest_file(EWELD) != summary['archive_sha256']:
        raise ValueError('Changed EWELD input')
    known = frozen_panel('eweld').query('sector == "L"')
    loads = energy_series(known)
    metadata = {oid: 'real_estate' for oid in loads}
    with zipfile.ZipFile(EWELD) as archive:
        weather, humidity, events = eweld_weather(archive)
        city = set(pd.read_csv(archive.open('EWELD/User Location/U_CT2.csv')).iloc[:,0].astype(str))
        candidates = [m for m in archive.namelist() if m.startswith('EWELD/Electricity Consumption/C/')
                      and m.endswith('.csv') and Path(m).stem in city]
        allowed = [m for m in candidates if int(rank('shift_support_v1', Path(m).stem).hex()[:8],16) % 4]
        selected = sorted(allowed, key=lambda m: rank('eweld-s13-selection', Path(m).stem))[:48]
        for member in selected:
            key = Path(member).stem
            quarters = series(pd.read_csv(archive.open(member)), 'Time', 'Value', CT2_ZONE)
            restricted = quarters[quarters.index.year.isin([2019, 2020])]
            if restricted.empty:
                continue
            loads[key] = hourly(restricted, 15, interval_end=True)
            metadata[key] = 'manufacturing'
    meta = pd.Series(metadata, name='group').to_frame().assign(station='CT2')
    first, last = [pd.Timestamp(str(year), tz=CT2_ZONE) for year in (2019, 2021)]
    pool = loads_to_cases(loads, meta, first, last)
    pool = pool[pool.issue.dt.month.between(5,9)]
    groups = ('real_estate','manufacturing')
    ids = pool[pool.issue.dt.year.eq(2020)].groupby('group').object_id.agg(lambda v: set(v))
    ranking = {group:sorted(ids.get(group,set()),key=lambda o:rank('eweld-s13-holdout',o)) for group in groups}
    held = {oid for group in groups for oid in ranking[group][10*fold:10*(fold+1)]}
    prior = {oid for group in groups for oid in ranking[group][:10*fold]}
    source = pool[pool.issue.dt.year.eq(2019) & ~pool.object_id.isin(held | prior)]
    target = pool[pool.issue.dt.year.eq(2020) & pool.object_id.isin(held)]
    arms = match_domains(source, groups, ['station'], 'eweld-s13-train', max_per_block=9)
    label = 'S13_eweld_sectors' if fold == 0 else 'S13_eweld_sectors_repeat'
    run_case(label, arms, target, loads, weather, CT2_ZONE, humidity, histories=(0,24,168) if fold == 0 else (24,168),
        evaluation=dict(kind='domain', description='CT2 real estate and manufacturing. Same station/day budgets, held-out 2020 meters.'),
        weather_modes=(True,) if fold == 0 else (True,False), depth=5 if fold == 0 else 7, trees=180 if fold == 0 else 250)
    if fold != 1:
        return
    hot, compound = events.get(2,set()), events.get(4,set())
    source = source[source.issue.isin(hot) | ~source.issue.isin(compound)].copy()
    target = target[target.issue.isin(hot) | ~target.issue.isin(compound)].copy()
    source['is_manufacturing'] = source.group.eq('manufacturing').astype(int)
    target['is_manufacturing'] = target.group.eq('manufacturing').astype(int)
    source_rank = source.object_id.map(lambda oid:rank('eweld-s43-train',oid))
    source = source.loc[source_rank.sort_values().index]
    for sector, other in [('real_estate','manufacturing'),('manufacturing','real_estate')]:
        arms = {'without_cell':[],'with_cell':[]}
        for issue, rows in source.groupby('issue'):
            site, donor = rows[rows.group.eq(sector)],rows[rows.group.eq(other)]
            if min(len(site),len(donor)//2) < 2:
                continue
            if issue in hot:
                common = donor.head(2)
                arms['without_cell'].append(pd.concat([common,donor.iloc[2:4]]))
                arms['with_cell'].append(pd.concat([common,site.head(2)]))
            else:
                common = pd.concat([donor.head(2),site.head(2)])
                for arm in arms.values():
                    arm.append(common)
        frames = {name:pd.concat(rows,ignore_index=True) for name,rows in arms.items() if rows}
        subset = target[target.group.eq(sector)].copy()
        subset['group'] = np.where(subset.issue.isin(hot),'hot','ordinary')
        run_case(f'S43_eweld_{sector}',frames,subset,loads,weather,CT2_ZONE,humidity,extras=('is_manufacturing',),
            evaluation=dict(kind='event',event='hot',control_arm='without_cell',exposed_arm='with_cell',
                description='Fixed source sector/date budgets on ordinary days; same-day replacement in the missing sector × heat cell.'))


def heapo():
    summary = read(PREPARED / 'heapo_summary.json')
    if digest_file(HEAPO) != summary['archive_sha256']:
        raise ValueError('Changed HEAPO input')
    panel = frozen_panel('heapo')
    loads = energy_series(panel)
    temp = {station: rows[['timestamp','temperature_observed_c']].drop_duplicates().set_index('timestamp',verify_integrity=True)
            .temperature_observed_c.sort_index().asfreq('h') for station, rows in panel.groupby('station')}
    labels = panel[['object_id','station','heat_pump_type']].drop_duplicates().set_index('object_id',verify_integrity=True)
    with zipfile.ZipFile(HEAPO) as archive:
        survey = pd.read_csv(archive.open('heapo_data/meta_data/meta_data.csv'), sep=';').set_index('Household_ID',verify_integrity=True)
    survey = survey.loc[labels.index]
    floor, radiator = survey.Survey_HeatDistribution_System_FloorHeating, survey.Survey_HeatDistribution_System_Radiator
    dhw = survey[['Survey_DHW_Production_ByHeatPump','Survey_DHW_Production_ByElectricWaterHeater','Survey_DHW_Production_BySolar']].eq(True)
    size = survey.Survey_Building_LivingArea
    occupancy = survey.Survey_Building_Residents
    surveys = [
        ('S18_heapo_emitters', floor.eq(True)&radiator.eq(False), floor.eq(False)&radiator.eq(True), 'floor', 'radiator'),
        ('S19_heapo_hot_water', dhw.iloc[:,0]&dhw.sum(axis=1).eq(1), dhw.iloc[:,1]&dhw.sum(axis=1).eq(1), 'pump_dhw', 'electric_dhw'),
        ('S16_heapo_occupancy', occupancy.le(2), occupancy.ge(4), 'two_or_fewer', 'four_or_more'),
        ('S22_heapo_area', size.le(150), size.ge(200), 'up_to_150m2', 'at_least_200m2'),
    ]
    first, cutoff, last = [pd.Timestamp(str(year), tz='UTC') for year in (2018,2022,2025)]
    pool = loads_to_cases(loads, labels, first, last)
    for station, frame in pool.groupby('station'):
        mean = temp[station].rolling(24,min_periods=24).mean().shift(2)
        pool.loc[frame.index, 'prev_temperature'] = frame.issue.map(mean)
    pool = pool[pool.prev_temperature.between(3,10)].copy()
    for name, one, two, level1, level2 in surveys:
        domains = {**dict.fromkeys(one[one].index, level1), **dict.fromkeys(two[two].index, level2)}
        candidates = pool[pool.object_id.isin(domains)].assign(group=lambda f:f.object_id.map(domains))
        early = candidates[candidates.issue.lt(cutoff)]
        late = candidates[candidates.issue.ge(cutoff)]
        keep = set()
        for _, cohort in late.groupby(['group','station','heat_pump_type']):
            ids = sorted(cohort.object_id.unique(), key=lambda oid: (oid in set(early.object_id), rank(name,oid)))
            keep.update(ids[:max(1,round(len(ids)/3))])
        source = early[~early.object_id.isin(keep)]
        raw_target = late[late.object_id.isin(keep)]
        blocks = ['station','heat_pump_type','issue']
        target = raw_target[raw_target.groupby(blocks).group.transform('nunique').eq(2)]
        arms = match_domains(source, (level1,level2), blocks[:-1], name, max_per_block=5)
        out = REPORT / name
        out.mkdir(parents=True, exist_ok=True)
        pd.concat([source.assign(role='source_pool'),raw_target.assign(role='target_pool'),target.assign(role='matched_target')])\
            .groupby(['role','group','station','heat_pump_type'],as_index=False).agg(homes=('object_id','nunique'),
                dates=('issue','nunique'),object_days=('issue','size')).to_csv(out/'available_support.csv',index=False)
        run_case(name, arms, target, loads, temp, 'Europe/Zurich',
            evaluation=dict(kind='domain', description='HEAPO report groups; same source dates/stations/heat pump type; target restricted to the same common blocks.'))


if __name__ == '__main__':
    tasks = dict(pss=pss, pss_early=pss_early_terms, eweld=eweld, sectors=eweld_sectors,
                 sectors_repeat=lambda:eweld_sectors(fold=1), heapo=heapo)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=tasks)
    tasks[parser.parse_args().task]()
