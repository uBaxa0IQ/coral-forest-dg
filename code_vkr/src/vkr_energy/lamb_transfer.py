"""Ordinary profile features and controlled source replacements for Lamb."""
from itertools import combinations
import numpy as np
import pandas as pd
from .data import seed_for
from .scenarios.data import balanced_exact


VARIANTS = ['base', 'profile']
CONDITIONS = ['north_america', 'other_europe', 'lamb_known']


def profile_columns():
    return [f'scaled_aligned_day_{d}' for d in range(1, 8)] + [
        'scaled_profile_mean', 'scaled_profile_median', 'scaled_profile_std',
        'scaled_profile_min', 'scaled_profile_max', 'profile_observed_days']


def add_profile(frame):
    """Cached lag 1 ends at issue; for lead h, d-day anchor is lag 24*d-h+1."""
    lead = frame.lead_hour.to_numpy()
    if not (np.isfinite(lead).all() and np.equal(lead, lead.astype(int)).all()
            and ((lead >= 1) & (lead <= 24)).all()):
        raise ValueError('Invalid lead')
    history = frame[[f'scaled_load_lag_{i}' for i in range(1, 169)]].to_numpy()
    indices = 24 * np.arange(1, 8)[None, :] - lead.astype(int)[:, None]
    aligned = np.take_along_axis(history, indices, axis=1)
    count = np.isfinite(aligned).sum(axis=1)
    if (count < 2).any() or np.isinf(aligned).any():
        raise ValueError('Insufficient/nonfinite profile history')
    # Original day/week anchors must agree with the available history exactly up to float32.
    np.testing.assert_allclose(aligned[:, 0], frame.scaled_day_anchor, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(aligned[:, 6], frame.scaled_week_anchor, rtol=2e-6, atol=1e-7)
    values = np.column_stack([aligned, np.nanmean(aligned, axis=1), np.nanmedian(aligned, axis=1),
        np.nanstd(aligned, axis=1), np.nanmin(aligned, axis=1), np.nanmax(aligned, axis=1), count])
    return pd.concat([frame, pd.DataFrame(values.astype(np.float32), columns=profile_columns(), index=frame.index)], axis=1)


def make_cases(cohort, old_manifest, regions, seed=11):
    """Reuse six historical portfolios; add 3 matched pairs of shared NA sites.

    Matched cases have 62 + 62 + 26 buildings. All IDs selected without labels.
    These capacities preserve 150 buildings despite only 26 available on Wolf.
    """
    excluded = set(old_manifest['target_plan']['target_buildings'])
    allowed = cohort[~cohort.building_id.isin(excluded)]
    counts = allowed.groupby('site_id').size().to_dict()
    cases = []
    for old in old_manifest['cases']:
        if old['source_count'] != 3 or 'Lamb' in old['sources']:
            continue
        condition = 'other_europe' if any(regions[s]=='Europe' for s in old['sources']) else 'north_america'
        cases.append(dict(key='historical_'+old['key'], stage='historical', condition=condition,
            pair=None, sources=old['sources'], buildings=old['buildings'], inner_sites=old['inner_sites'],
            old_key=old['key']))
    if len(cases) != 6:
        raise ValueError('Expected six historical Lamb-excluded portfolios')
    large = sorted(s for s,n in counts.items() if n>=62 and regions[s]=='North America')
    pairs = sorted(combinations(large,2), key=lambda x: seed_for(seed,'lamb_shared_sites',*x))[:3]
    european = sorted(s for s,n in counts.items() if n>=26 and regions[s]=='Europe' and s!='Lamb')
    if len(pairs)!=3 or len(european)!=2 or counts.get('Lamb',0)<26:
        raise ValueError('Insufficient capacities for registered paired design')
    for pi, shared in enumerate(pairs):
        north = sorted((s for s,n in counts.items() if n>=26 and regions[s]=='North America' and s not in shared),
                       key=lambda s: seed_for(seed,'lamb_replacement',pi,s))[0]
        europe = european[pi % len(european)]
        common = {}
        for site in shared:
            ids = allowed.loc[allowed.site_id.eq(site),'building_id'].astype(str).tolist()
            common[site] = sorted(ids,key=lambda b:seed_for(seed,'lamb_common_buildings',pi,site,b))[:62]
        for condition, replacement in zip(CONDITIONS, [north,europe,'Lamb']):
            ids = allowed.loc[allowed.site_id.eq(replacement),'building_id'].astype(str).tolist()
            chosen = sorted(ids,key=lambda b:seed_for(seed,'lamb_replacement_buildings',pi,replacement,b))[:26]
            by_site = {**common,replacement:chosen}
            cases.append(dict(key=f'paired_p{pi}_{condition}',stage='paired',pair=pi,condition=condition,
                sources=list(shared)+[replacement], shared_sites=list(shared), replacement=replacement,
                by_site=by_site, buildings=sorted(sum(by_site.values(),[])), inner_sites=list(shared)))
    for case in cases:
        if len(case['buildings'])!=150 or len(set(case['buildings']))!=150 or set(case['buildings']) & excluded:
            raise ValueError('Invalid source membership')
    return cases


def sample_matched(pool, case, rows_per_building, seed):
    """Fixed site budgets keep both shared-site samples identical after replacement."""
    parts = []
    for site in case['sources']:
        ids = case['by_site'][site]
        frame = pool[pool.site_id.eq(site) & pool.building_id.isin(ids)]
        cap = len(ids) * rows_per_building
        part = balanced_exact(frame,cap,seed_for(seed,'paired_final',case['pair'],site))
        if len(part)!=cap or set(part.building_id)!=set(ids):
            raise ValueError('Matched site budget or membership mismatch')
        parts.append(part)
    return pd.concat(parts,ignore_index=True)


def final_specs(cases, selections, seeds):
    jobs = []
    for case in cases:
        for variant in VARIANTS:
            policies = ['own'] + (['shared_na'] if case['stage']=='paired' and case['condition']!='north_america' else [])
            for policy in policies:
                source_key = case['key'] if policy=='own' else f'paired_p{case["pair"]}_north_america'
                selected = selections[f'{source_key}__{variant}']
                for seed in seeds:
                    jobs.append(dict(key=f'final__{case["key"]}__{variant}__{policy}__s{seed}',
                        case=case['key'],variant=variant,policy=policy,seed=seed,selection=selected))
    return jobs


def gate_summary(summary, minimum_pp=1., minimum_relative=10., minimum_positive=5):
    """Operational development gate, not a significance test or domain-wide claim."""
    paired = summary[summary.stage.eq('paired') & summary.variant.eq('profile')]
    rows = []
    for policy in ['own','shared_na']:
        for control in ['other_europe','lamb_known']:
            unknown = paired[paired.condition.eq('north_america') & paired.policy.eq('own')]
            known = paired[paired.condition.eq(control) & paired.policy.eq(policy)]
            joined = unknown.merge(known,on=['pair','seed'],suffixes=('_unseen','_control'),validate='one_to_one')
            if len(joined)!=6: raise ValueError('Incomplete paired gate')
            a,b = joined.wape_pct_unseen,joined.wape_pct_control
            delta, relative = float(a.mean()-b.mean()), float(100*(a.mean()/b.mean()-1))
            positives = int((a>b).sum())
            rows.append(dict(policy=policy,control=control,gap_pp=delta,relative_pct=relative,
                positive_repetitions=positives,total_repetitions=6,
                passes=bool(delta>=minimum_pp and relative>=minimum_relative and positives>=minimum_positive)))
    return rows
