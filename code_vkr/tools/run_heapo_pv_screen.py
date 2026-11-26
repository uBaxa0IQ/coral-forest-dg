"""Compare source solar-generation cohorts on physically common HEAPO grid imports."""
import zipfile

import pandas as pd

from audit_heapo_intervention import read_csv, read_weather
from prepare_shift_support import hourly, series
from shift_screen import REPORT, ROOT, VKR, digest_file, eligible_issues, match_domains, rank, run_case
from vkr_energy.study.common import read


def main():
    archive_path = ROOT/'data/heapo_original/heapo_data.zip'
    summary = read(VKR/'results/shift_support_v1/heapo_summary.json')
    if digest_file(archive_path) != summary['archive_sha256']:
        raise ValueError('Changed HEAPO archive')
    reserve = pd.read_csv(VKR/'results/heapo_visit_audit_v1/cohort.csv').query('reserved').Household_ID
    cutoff = pd.Timestamp('2023',tz='UTC')
    loads, temps, pieces = {}, {}, []
    with zipfile.ZipFile(archive_path) as archive:
        homes = read_csv(archive,'meta_data/households.csv', ['Household_ID','Weather_ID','Installation_HasPVSystem',
            'SmartMeterData_Available_15min','Protocols_HasMultipleVisits'])
        pumps = read_csv(archive,'meta_data/meta_data.csv',['Household_ID','Survey_HeatPump_Installation_Type'])
        visits = read_csv(archive,'reports/protocols.csv',['Household_ID','Visit_Date'])
        visits['visit'] = pd.to_datetime(visits.Visit_Date,utc=True,errors='coerce')
        cohort = homes.merge(pumps,on='Household_ID',validate='one_to_one').merge(
            visits.groupby('Household_ID',as_index=False).visit.min(),on='Household_ID',validate='one_to_one')
        cohort = cohort[cohort.SmartMeterData_Available_15min.eq(True) & cohort.Protocols_HasMultipleVisits.eq(False)
                        & cohort.Installation_HasPVSystem.notna() & cohort.Weather_ID.notna() & cohort.visit.notna()
                        & cohort.Survey_HeatPump_Installation_Type.isin(['air-source','ground-source'])
                        & ~cohort.Household_ID.isin(reserve) & cohort.Household_ID.ne(100101)]
        cohort = cohort[cohort.Installation_HasPVSystem.eq(False) | cohort.Household_ID.map(
            lambda oid:int(rank('heapo-pv-reserve',oid).hex()[:8],16)%4!=0)]
        for row in cohort.itertuples(index=False):
            oid, station = row.Household_ID,row.Weather_ID
            if station not in temps:
                temps[station] = read_weather(archive,station).sort_index().asfreq('h')
            raw = read_csv(archive,f'smart_meter_data/15min/{oid}.csv',['Timestamp','kWh_received_Total','AffectsTimePoint'])
            valid = raw[raw.AffectsTimePoint.eq('before visit')]
            quarters = series(valid,'Timestamp','kWh_received_Total','UTC')
            end = row.visit-pd.Timedelta(days=2)
            quarters = quarters[(quarters.index >= end-pd.Timedelta(days=365)) & (quarters.index < end)]
            if quarters.empty:
                continue
            load = hourly(quarters,15)
            good = eligible_issues(load)
            good = good[good.dayofyear%3==0]
            if good.empty:
                continue
            loads[oid] = load
            prev = temps[station].rolling(24,min_periods=24).mean().shift(2).reindex(good)
            pieces.append(pd.DataFrame(dict(object_id=oid,station=station,issue=good,prev_temp=prev.to_numpy(),
                visit=row.visit,heat_pump_type=row.Survey_HeatPump_Installation_Type,
                group='pv' if row.Installation_HasPVSystem else 'no_pv')))
    cases = pd.concat(pieces,ignore_index=True)
    cases = cases[cases.prev_temp.between(3,22)].copy()
    groups = ('no_pv','pv')
    test_candidates = cases[cases.issue.ge(cutoff)]
    held = set()
    for _,rows in test_candidates.groupby(['station','heat_pump_type','group']):
        ids = rows.groupby('object_id').size().loc[lambda n:n.ge(10)].index
        held.update(sorted(ids,key=lambda oid:rank('heapo-pv-target',oid))[:max(1,round(len(ids)/3))])
    source = cases[cases.issue.lt(cutoff) & ~cases.object_id.isin(held)]
    target = test_candidates[test_candidates.object_id.isin(held)].copy()
    blocks = ['station','heat_pump_type','issue']
    target = target[target.groupby(blocks).group.transform('nunique').eq(2)]
    arms = match_domains(source,groups,blocks[:-1],'heapo-pv-train',max_per_block=4)
    out = REPORT/'S20_heapo_pv'
    out.mkdir(parents=True,exist_ok=True)
    pd.concat([source.assign(role='source_pool'),test_candidates.assign(role='target_pool'),target.assign(role='matched_target')])\
        .groupby(['role','station','heat_pump_type','group']).agg(homes=('object_id','nunique'),
            dates=('issue','nunique'),object_days=('issue','size')).to_csv(out/'available_support.csv')
    run_case('S20_heapo_pv',arms,target,loads,temps,'Europe/Zurich',
        evaluation=dict(kind='domain',description='Same grid import channel; documented PV status, no known installation dates; exact site/day/pump strata.'))


if __name__ == '__main__':
    main()
