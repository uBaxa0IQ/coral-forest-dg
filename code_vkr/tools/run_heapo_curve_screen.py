"""Forecast after documented HEAPO visits using before/after matched source cases."""
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from audit_heapo_intervention import hourly_energy, read_csv, read_weather
from shift_screen import REPORT, ROOT, VKR, digest_file, eligible_issues, run_case
from vkr_energy.study.common import read


def match_home(pre, post):
    pre, post = pre.sort_values('issue'), post.sort_values('issue')
    delta = abs(pre.temp.to_numpy()[:, None] - post.temp.to_numpy()[None, :])
    same_weekend = pre.weekend.to_numpy()[:, None] == post.weekend.to_numpy()[None, :]
    viable = same_weekend & (delta <= 3)
    n = len(pre)
    missing = 3 * n + 1
    cost = np.c_[np.where(viable, delta, 2 * missing), np.full((n,n),missing)]
    i, j = linear_sum_assignment(cost)
    good = j < len(post)
    return pre.iloc[i[good]], post.iloc[j[good]]


def main():
    audit = VKR / 'results/heapo_visit_audit_v1'
    path = ROOT/'data/heapo_original/heapo_data.zip'
    if digest_file(path) != read(audit/'summary.json')['source_sha256']:
        raise ValueError('Changed HEAPO archive')
    cohort = pd.read_csv(audit/'cohort.csv',parse_dates=['visit']).query('not reserved')
    quality = pd.read_csv(audit/'development_quality.csv').query('relative_change_pct.notna()')
    cohort = cohort.merge(quality[['household_id','other_change_documented']],left_on='Household_ID',right_on='household_id',
        validate='one_to_one')
    loads, temps, windows = {}, {}, []
    cutoff = pd.Timestamp('2022',tz='UTC')
    with zipfile.ZipFile(path) as archive:
        home_info = read_csv(archive,'meta_data/households.csv',['Household_ID','Weather_ID']).set_index('Household_ID',verify_integrity=True)
        for row in cohort.itertuples(index=False):
            home, visit, group = row.Household_ID, row.visit, row.group
            station = home_info.loc[home,'Weather_ID']
            if station not in temps:
                temps[station] = read_weather(archive,station).sort_index().asfreq('h')
            histories = hourly_energy(archive,home,visit)
            if histories is None:
                continue
            loads[home] = pd.concat(histories).sort_index()
            temp = temps[station].rolling(24,min_periods=24).mean().shift(2)
            for side, history in zip(['before','after'],histories):
                issues = eligible_issues(history)
                windows.append(pd.DataFrame(dict(object_id=home,station=station,group=group,side=side,visit=visit,
                    issue=issues,temp=temp.reindex(issues).to_numpy(),weekend=issues.dayofweek>=5,
                    other_documented_change=row.other_change_documented)))
    cases = pd.concat(windows,ignore_index=True).dropna(subset=['temp'])
    out = REPORT/'S25_heapo_curve'
    out.mkdir(parents=True,exist_ok=True)
    cases.groupby([cases.visit.dt.year,'group','side']).agg(homes=('object_id','nunique'),days=('issue','nunique'),
        object_days=('issue','size')).to_csv(out/'available_support.csv')
    source = cases[cases.group.eq('curve_changed') & cases.visit.lt(cutoff) & cases.issue.lt(cutoff)
                   & ~cases.other_documented_change]
    targets = cases[cases.visit.ge(cutoff) & cases.side.eq('after') & ~cases.other_documented_change]
    matches = {'before':[],'after':[]}
    for _, rows in source.groupby('object_id'):
        before, after = match_home(rows[rows.side.eq('before')],rows[rows.side.eq('after')])
        matches['before'].append(before)
        matches['after'].append(after)
    train = {side:pd.concat(rows,ignore_index=True) for side,rows in matches.items() if rows}
    run_case('S25_heapo_curve',train,targets,loads,temps,'Europe/Zurich',
        evaluation=dict(kind='event',event='curve_changed',control_arm='before',exposed_arm='after',
            description='Documented heating-curve-only cases; within-home source exposure matched on prior temperature and weekdays.'))


if __name__ == '__main__':
    main()
