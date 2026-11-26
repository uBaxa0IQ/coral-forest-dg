"""Screen regional, building use, compositional, seasonal and temporal transfer."""
import argparse
from hashlib import md5

import numpy as np
import pandas as pd

from shift_screen import REPORT, ROOT, digest_file, eligible_issues, match_domains, match_events, rank, run_case, write

DATA = ROOT / 'data'
BDG2 = DATA / 'bdg2'
CEEW = DATA / 'dataset_catalog_v1/ceew_original'
CEEW_INPUTS = {'Bareilly': (5425310, 'd1ede7431f8e3fdcc222cb6a79b7c953'),
               'Mathura': (5425313, 'b36680e009fa8879e2757b27e64d6043')}


def ceew():
    energy, cases, manifests = {}, [], []
    for city, (accession, checksum) in CEEW_INPUTS.items():
        path = CEEW / f'{city}_2020.csv'
        with path.open('rb') as handle:
            from hashlib import file_digest
            expected = file_digest(handle, md5).hexdigest()
        if expected != checksum:
            raise ValueError(f'CEEW original input hash failed: {path.name}')
        raw = pd.read_csv(path, usecols=['meter','x_Timestamp','t_kWh'], dtype={'meter':'category'})
        timestamps = pd.to_datetime(raw.pop('x_Timestamp'), format='%Y-%m-%d %H:%M:%S', errors='raise')
        raw['timestamp'] = timestamps
        duplicate = raw.duplicated(['meter','timestamp'], keep=False)
        on_grid = timestamps.eq(timestamps.dt.floor('3min')) & timestamps.dt.year.eq(2020)
        usable = raw[~duplicate & on_grid & raw.t_kWh.ge(0) & np.isfinite(raw.t_kWh)].copy()
        usable['hour'] = usable.timestamp.dt.floor('h')
        grouped = usable.groupby(['meter','hour'], observed=True).t_kWh.agg(['size','sum'])
        valid = grouped[grouped['size'].eq(20)]['sum']
        for meter, load in valid.groupby(level='meter', observed=True):
            oid = f'{city}:{meter}'
            values = load.droplevel('meter').sort_index()
            values.index = values.index.tz_localize('Asia/Kolkata')
            energy[oid] = values
            eligible = eligible_issues(values)
            cases.append(pd.DataFrame(dict(object_id=oid, station=city, group=city, issue=eligible)))
        manifests.append(dict(city=city, original_url=f'https://dataverse.harvard.edu/api/access/datafile/{accession}',
            md5=checksum, raw_rows=len(raw), meters=raw.meter.nunique(), duplicate_rows=int(duplicate.sum()),
            out_of_grid_or_year=int((~on_grid).sum()), hours=len(valid), observed_zero_hours=int(valid.eq(0).sum())))
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifests).to_csv(REPORT/'ceew_source_audit.csv', index=False)
    pool = pd.concat(cases, ignore_index=True)
    train_window = pool[pool.issue.dt.month.le(8)]
    test_window = pool[pool.issue.dt.month.ge(9)]
    groups = tuple(CEEW_INPUTS)
    held = set()
    for group, rows in test_window.groupby('group'):
        capable = rows.groupby('object_id').size().loc[lambda n:n.ge(35)].index
        held.update(sorted(capable,key=lambda oid:rank(f'ceew-holdout:{group}',oid))[:12])
    target = test_window[test_window.object_id.isin(held)]
    source = train_window[~train_window.object_id.isin(held)]
    arms = match_domains(source, groups, [], 'ceew-site', max_per_block=8)
    run_case('S07_ceew_districts', arms, target, energy, zone='Asia/Kolkata', histories=(0,24,168),
        evaluation=dict(kind='domain', description='CEEW primary 2020 files; complete 20 samples/hour; matched source local dates.'))


def bdg2_inputs():
    paths = [BDG2/'metadata/metadata.csv', BDG2/'meters/raw/electricity.csv', BDG2/'weather/weather.csv']
    meta = pd.read_csv(paths[0]).query('electricity == "Yes" and sqm > 0').set_index('building_id',verify_integrity=True)
    energy_file = pd.read_csv(paths[1], usecols=lambda c:c=='timestamp' or c in meta.index, index_col='timestamp',parse_dates=True)
    if not energy_file.index.is_unique or not energy_file.index.is_monotonic_increasing:
        raise ValueError('BDG2 timestamp grid is invalid')
    raw_weather = pd.read_csv(paths[2], usecols=['timestamp','site_id','airTemperature'],parse_dates=['timestamp'])
    weather = {}
    for site, part in raw_weather.groupby('site_id'):
        part = part.drop_duplicates(['timestamp','airTemperature']).drop_duplicates('timestamp',keep=False)
        weather[site] = part.set_index('timestamp').airTemperature.sort_index()
    series, cases = {}, []
    columns = dict(site_id='station', primaryspaceusage='usage', sub_primaryspaceusage='subusage')
    info = meta[list(columns)+['sqm','yearbuilt']].rename(columns=columns)
    for oid, values in energy_file.items():
        series[oid] = values.where(values.ge(0)&np.isfinite(values))
        days = eligible_issues(series[oid])
        # Remove all-zero histories as inactive meters using only pre-issue observations.
        activity = series[oid].asfreq('h').rolling(168,min_periods=168).sum().shift(2).reindex(days)
        days = days[activity.gt(0)]
        fields = info.loc[oid].to_dict()
        cases.append(pd.DataFrame(dict(object_id=oid, issue=days, **fields)))
    pool = pd.concat(cases, ignore_index=True)
    pool['log_area'] = np.log1p(pool.sqm)
    pool['subusage'] = pool.subusage.fillna('').str.strip()
    REPORT.mkdir(parents=True, exist_ok=True)
    write(REPORT/'bdg2_inputs.json', {p.name:digest_file(p) for p in paths})
    return series, weather, pool


def stratified_holdout(pool, tag, test_size=6, eligibility=25):
    take = set()
    for (site, label), rows in pool.groupby(['station','group']):
        counts = rows.groupby('object_id').size()
        good = list(counts[counts.ge(eligibility)].index)
        k = min(test_size,len(good)//2)
        take.update(sorted(good,key=lambda o:rank(f'{tag}:{site}:{label}',o))[:k])
    return take


def bdg2_domain(name, pool, energy, temperature, levels, former=(), histories=(0,24,168),
                extras=('log_area',), split_name=None, depth=5, trees=180, min_cases=25):
    pool = pool[pool.group.isin(levels)].copy()
    pool = pool[~pool.object_id.isin(former)]
    source_pool = pool[pool.issue.dt.year.eq(2016) & pool.issue.dt.dayofyear.mod(3).eq(0)]
    target_pool = pool[pool.issue.dt.year.eq(2017) & pool.issue.dt.dayofyear.mod(4).eq(0)]
    tag = split_name or name
    held = stratified_holdout(target_pool,tag,eligibility=min_cases)
    source = source_pool[~source_pool.object_id.isin(held)]
    arms = match_domains(source, levels, ['station'], tag, max_per_block=4)
    common_sites = set(arms[levels[0]].station)
    target = target_pool[target_pool.object_id.isin(held) & target_pool.station.isin(common_sites)]
    in_common = target.groupby(['station','issue']).group.transform('nunique').eq(2)
    run_case(name, arms, target[in_common], energy, temperature, histories=histories, extras=extras, depth=depth, trees=trees,
        evaluation=dict(kind='domain', description='Published building category; same within-site source days; distinct 2017 targets.'))


def bdg2_interactions(pool, energy, temperature):
    groups = ('Education','Office')
    pool = pool[pool.group.isin(groups)].copy()
    pool['is_office'] = pool.group.eq('Office').astype(int)
    target = pool[pool.issue.dt.year.eq(2017) & pool.issue.dt.dayofyear.mod(4).eq(0)]
    held = stratified_holdout(target,'bdg2-s41',test_size=6)
    source = pool[pool.issue.dt.year.eq(2016) & pool.issue.dt.dayofyear.mod(3).eq(0) & ~pool.object_id.isin(held)]
    source = source.assign(rank=source.object_id.map(lambda o:rank('s41-source',o))).sort_values('rank')
    site_support = source.groupby(['station','group']).object_id.nunique().unstack(fill_value=0).reindex(columns=groups,fill_value=0)
    sites = site_support.min(axis=1).sort_values(ascending=False,kind='stable').head(4).index
    for site in sites:
        day_groups = {day:rows for day,rows in source.groupby('issue',sort=True)}
        for focus in groups:
            arms = {'without_cell': [], 'with_cell': []}
            for _, day in day_groups.items():
                at_site = day.station.eq(site)
                target_type = day.group.eq(focus)
                same_other, donor_other = day[at_site & ~target_type], day[~at_site & ~target_type]
                same_type, donor_type = day[at_site & target_type], day[~at_site & target_type]
                if min(len(same_other),len(donor_other),len(same_type))<2 or len(donor_type)<4:
                    continue
                base = pd.concat([same_other.head(2),donor_other.head(2),donor_type.head(2)])
                arms['without_cell'].append(pd.concat([base,donor_type.iloc[2:4]]))
                arms['with_cell'].append(pd.concat([base,same_type.head(2)]))
            frames = {name:pd.concat(rows,ignore_index=True).drop(columns='rank') for name,rows in arms.items() if rows}
            validation = target[target.object_id.isin(held) & target.station.eq(site) & target.group.eq(focus)]
            run_case(f'S41_{site}_{focus.lower()}', frames, validation, energy, temperature, extras=('log_area','is_office'),
                evaluation=dict(kind='event', event=focus, control_arm='without_cell', exposed_arm='with_cell',
                    description='Fixed base in three cells; replacement of two same-use donor building-days with two in-site examples.'))


def bdg2_time(pool, energy, temperature):
    pool = pool[pool.group.eq('Education') & pool.station.isin(['Hog','Bull','Eagle','Fox','Panther','Cockatoo','Robin'])].copy()
    eval_all = pool[pool.issue.dt.year.eq(2017) & pool.issue.dt.month.ge(9) & pool.issue.dt.dayofyear.mod(4).eq(0)]
    held = stratified_holdout(eval_all, 'bdg2-s40', test_size=4,eligibility=12)
    src = pool[pool.issue.dt.month.le(8) & ~pool.object_id.isin(held)].copy()
    src = src[src.issue.dt.dayofweek.isin([0,3])]
    fresh = src[src.issue.dt.year.eq(2017)].copy()
    stale = src[src.issue.dt.year.eq(2016)].copy()
    fresh['old_date'] = fresh.issue-pd.Timedelta(days=364)
    joined = fresh.merge(stale[['object_id','issue']].rename(columns={'issue':'old_date'}), on=['object_id','old_date'],validate='one_to_one')
    joined = joined.assign(rank=joined.object_id.map(lambda o:rank('s40-source',o))).sort_values('rank')
    joined = joined.groupby(['station','issue'],sort=False).head(6).drop(columns='rank')
    train = {'recent':joined.drop(columns='old_date'), 'older':joined.drop(columns='issue').rename(columns={'old_date':'issue'})}
    subset = eval_all[eval_all.object_id.isin(held)]
    run_case('S40_bdg2_year', train, subset, energy, temperature, extras=('log_area',),
        evaluation=dict(kind='event',event='Education',control_arm='older',exposed_arm='recent',
            description='Prior vs current year; same assets and weekdays 364 days apart; recent source also precedes every target issue.'))
    full2017 = pool[pool.issue.dt.year.eq(2017) & pool.issue.dt.dayofyear.mod(4).eq(0)].copy()
    season_held = stratified_holdout(full2017, 'bdg2-s39', test_size=4)
    sample = pool[pool.issue.dt.year.eq(2016) & ~pool.object_id.isin(season_held) & pool.issue.dt.dayofyear.mod(4).eq(0)].copy()
    sample['group'] = np.where(sample.issue.dt.month.between(6,8),'summer','other_season')
    sample = sample.assign(rank=sample.object_id.map(lambda o:rank('s39-source',o))).sort_values('rank')
    sample = sample.groupby(['station','issue'],sort=False).head(7).drop(columns='rank')
    arms, pairs = match_events(sample,'summer','other_season','bdg2-s39',window=110)
    target = full2017[full2017.object_id.isin(season_held)].copy()
    target['group'] = np.where(target.issue.dt.month.between(6,8),'summer','other_season')
    run_case('S39_bdg2_summer', arms, target, energy, temperature, extras=('log_area',),pairs=pairs,
        evaluation=dict(kind='event',event='summer',control='other_season',
            description='Summer versus other controls in 2016, matched weekdays and assets; disjoint 2017 test assets.'))


def bdg2():
    energy, temperature, pool = bdg2_inputs()
    use = pool.assign(group=pool.usage)
    bdg2_domain('S09_bdg2_education_office',use,energy,temperature,('Education','Office'))
    bdg2_domain('S10_bdg2_teaching_lab',pool.assign(group=pool.subusage),energy,temperature,('College Classroom','College Laboratory'))
    dorm = pool[pool.usage.eq('Office') | pool.subusage.isin(['Dormitory','Residence Hall','Residence Hall/Dormitory'])].copy()
    dorm['group'] = np.where(dorm.usage.eq('Office'),'Office','Dormitory')
    bdg2_domain('S12_bdg2_office_dorm',dorm,energy,temperature,('Office','Dormitory'))
    bdg2_interactions(use,energy,temperature)
    bdg2_time(use,energy,temperature)


def bdg2_sensitivity():
    energy, temperature, pool = bdg2_inputs()
    dorm = pool[pool.usage.eq('Office') | pool.subusage.isin(['Dormitory','Residence Hall','Residence Hall/Dormitory'])].copy()
    dorm['group'] = np.where(dorm.usage.eq('Office'),'Office','Dormitory')
    initial = pd.read_csv(REPORT/'S12_bdg2_office_dorm/target_issues.csv')
    bdg2_domain('S12_bdg2_office_dorm_repeat',dorm,energy,temperature,('Office','Dormitory'),
        former=initial.object_id.unique(),histories=(24,168),depth=7,trees=250)
    bdg2_domain('S53_bdg2_area_ablated',dorm,energy,temperature,('Office','Dormitory'),
        histories=(24,168),extras=(),split_name='S12_bdg2_office_dorm')
    name = 'S14_bdg2_portfolio'
    classes = ('Education','Office')
    both = pool[pool.usage.isin(classes)].assign(group=lambda rows:rows.usage)
    test = both[both.issue.dt.year.eq(2017) & both.issue.dt.dayofyear.mod(5).eq(0)]
    held = stratified_holdout(test,name,test_size=4)
    source = both[both.issue.dt.year.eq(2016) & both.issue.dt.dayofyear.mod(4).eq(0) & ~both.object_id.isin(held)]
    balanced = match_domains(source,classes,['station'],name,max_per_block=6)
    arms = {focus: [] for focus in classes}
    for a,b in zip(*(t.groupby(['station','issue'],sort=True) for t in balanced.values())):
        key, left = a
        other_key, right = b
        if key != other_key or len(left) != len(right):
            raise ValueError('Mixture source grid mismatch')
        if len(left) < 3:
            continue
        arms[classes[0]].append(pd.concat([left.head(3),right.head(1)]))
        arms[classes[1]].append(pd.concat([left.head(1),right.head(3)]))
    source = {arm:pd.concat(rows,ignore_index=True) for arm,rows in arms.items()}
    target = test[test.object_id.isin(held) & test.station.isin(source[classes[0]].station)].copy()
    target['is_office'] = target.group.eq('Office').astype(int)
    for frame in source.values():
        frame['is_office'] = frame.group.eq('Office').astype(int)
    run_case(name,source,target,energy,temperature,extras=('log_area','is_office'),
        evaluation=dict(kind='domain',description='Both types represented; source mixture is 75:25 versus 25:75 on common site-days.'))


def school_transfer():
    from run_prepared_shift_screen import energy_series, frozen_panel, load_split

    source_path = BDG2/'meters/raw/electricity.csv'
    meta = pd.read_csv(BDG2/'metadata/metadata.csv')
    school = meta.query('site_id == "Rat" and sub_primaryspaceusage == "K-12 School" and electricity == "Yes"')
    source_ids = set(school.building_id)
    meters = pd.read_csv(source_path,usecols=lambda c:c=='timestamp' or c in source_ids,index_col='timestamp',parse_dates=True)
    existing = load_split('schools')
    local = existing[['object_id','issue','role','regime']].copy()
    local['issue'] = local.issue.dt.tz_localize(None)
    local['station'] = 'Western Cape'
    local['group'] = 'pss'
    local = local.assign(aligned=local.issue)
    energy = energy_series(frozen_panel('schools'))
    for name, load in energy.items():
        energy[name] = load.tz_localize(None)
    treated = local[local.role.eq('source')]
    target = local[local.role.eq('target_development')].copy()
    target['group'] = target.pop('regime')
    # 313 whole weeks ensures equal weekday and near-identical month/day.
    gap = pd.Timedelta(weeks=313)
    desired = pd.DatetimeIndex(treated.issue.unique()) - gap
    donor = []
    for oid, values in meters.items():
        load = values.where(values.ge(0) & np.isfinite(values))
        energy[oid] = load
        usable = eligible_issues(load).intersection(desired)
        recent_sum = load.asfreq('h').rolling(168,min_periods=168).sum().shift(2).reindex(usable)
        usable = usable[recent_sum.gt(0)]
        donor.append(pd.DataFrame(dict(object_id=oid, issue=usable, aligned=usable+gap, station='Rat',group='bdg2')))
    pool = pd.concat([treated,pd.concat(donor,ignore_index=True)],ignore_index=True)
    arms = {'bdg2':[],'pss':[]}
    for _, day in pool.groupby('aligned'):
        levels = {name:day[day.group.eq(name)] for name in arms}
        count = min(10,*(len(block) for block in levels.values()))
        for name,block in levels.items():
            order = block.object_id.map(lambda o:rank('s05-school-train',o)).sort_values().index
            arms[name].append(block.loc[order[:count]])
    source = {name:pd.concat(rows,ignore_index=True) for name,rows in arms.items()}
    run_case('S05_bdg2_to_pss_schools',source,target,energy,histories=(24,168),
        evaluation=dict(kind='event',event='school_day',control_arm='bdg2',exposed_arm='pss',
                         description='BDG2 Rat K-12 to PSS schools; matched weekdays offset by 313 whole weeks.'))


def bdg2_age():
    energy, temperature, pool = bdg2_inputs()
    name = 'S23_bdg2_building_age'
    labels = ('pre_1980','since_2000')
    cases = pool[pool.yearbuilt.lt(1980) | pool.yearbuilt.ge(2000)].copy()
    cases['group'] = np.where(cases.yearbuilt.lt(1980),*labels)
    source = cases[cases.issue.dt.year.eq(2016) & cases.issue.dt.dayofyear.mod(4).eq(0)]
    test = cases[cases.issue.dt.year.eq(2017) & cases.issue.dt.dayofyear.mod(5).eq(0)]
    held = set()
    for _,rows in test.groupby(['station','usage','group']):
        keep = rows.groupby('object_id').size().loc[lambda n:n.ge(20)].index
        held.update(sorted(keep,key=lambda oid:rank(name,oid))[:min(4,len(keep)//2)])
    arms = match_domains(source[~source.object_id.isin(held)],labels,['station','usage'],name,max_per_block=4)
    available = arms[labels[0]][['station','usage']].drop_duplicates()
    test = test[test.object_id.isin(held)].merge(available,on=['station','usage'],validate='many_to_one')
    test = test[test.groupby(['station','usage','issue']).group.transform('nunique').eq(2)]
    run_case(name,arms,test,energy,temperature,extras=('log_area',),
        evaluation=dict(kind='domain',description='Known construction years before 1980 versus since 2000. Exact sources by site, use and date.'))


def bdg2_diverse_sources(repeat=False):
    energy, temperature, pool = bdg2_inputs()
    is_dorm = pool.subusage.isin(['Dormitory','Residence Hall','Residence Hall/Dormitory'])
    pool = pool[is_dorm | pool.usage.isin(['Office','Education'])].copy()
    pool['group'] = np.where(pool.subusage.isin(['Dormitory','Residence Hall','Residence Hall/Dormitory']),
                             'Dormitory',pool.usage)
    first = pd.read_csv(REPORT/'S12_bdg2_office_dorm/target_issues.csv',parse_dates=['issue'])
    saved = pd.read_csv(REPORT/'S12_bdg2_office_dorm_repeat'/'target_issues.csv',parse_dates=['issue']) if repeat else first
    excluded = set(first.object_id) | set(saved.object_id)
    source = pool[pool.issue.dt.year.eq(2016) & pool.issue.dt.dayofyear.mod(3).eq(0)
                  & ~pool.object_id.isin(excluded) & pool.station.isin(saved.station)].copy()
    source['rank'] = source.object_id.map(lambda oid:rank('s12-diverse-source',oid))
    source = source.sort_values('rank')
    directions = [('Dormitory','Office')] if repeat else [('Dormitory','Office'),('Office','Dormitory')]
    for kind, alternate in directions:
        arms = {'without_kind':[],'with_kind':[]}
        for _,rows in source.groupby(['station','issue']):
            own = rows[rows.group.eq(kind)]
            other = rows[rows.group.eq(alternate)]
            education = rows[rows.group.eq('Education')]
            if len(own) < 2 or min(len(education),len(other)) < 3:
                continue
            common = pd.concat([education.head(2),other.head(2)])
            arms['without_kind'].append(pd.concat([common,education.iloc[2:3],other.iloc[2:3]]))
            arms['with_kind'].append(pd.concat([common,own.head(2)]))
        training = {arm:pd.concat(rows,ignore_index=True).drop(columns='rank') for arm, rows in arms.items()}
        target = saved[saved.group.eq(kind) & saved.station.isin(training['with_kind'].station)]
        name = f'S12_bdg2_diverse_{kind.lower()}' + ('_repeat' if repeat else '')
        run_case(name,training,target,energy,temperature,extras=('log_area',),depth=7,trees=250,
            evaluation=dict(kind='event',event=kind,control_arm='without_kind',exposed_arm='with_kind',
                description='Held-out building use; both arms include Education and another use, matched on each site and date.'))


if __name__ == '__main__':
    tasks = dict(ceew=ceew,bdg2=bdg2,bdg2_sensitivity=bdg2_sensitivity,schools=school_transfer,age=bdg2_age,
                 diverse=bdg2_diverse_sources,diverse_repeat=lambda:bdg2_diverse_sources(repeat=True))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=tasks)
    tasks[parser.parse_args().task]()
