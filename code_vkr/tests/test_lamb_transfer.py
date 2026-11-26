import joblib
import numpy as np
import pandas as pd
import pytest
from vkr_energy.lamb_transfer import (add_profile,profile_columns,make_cases,sample_matched,
                                      final_specs,gate_summary,VARIANTS,CONDITIONS)
from vkr_energy.scenarios.data import balanced_exact
from vkr_energy.scenarios.models import ScenarioModel,candidates


def history(n=24):
    lead=np.resize(np.arange(1,25),n)
    frame=pd.DataFrame(np.tile(np.arange(1,169,dtype=float),(n,1)),columns=[f'scaled_load_lag_{i}' for i in range(1,169)])
    frame['lead_hour']=lead
    frame['scaled_day_anchor']=25-lead
    frame['scaled_week_anchor']=169-lead
    return frame


def test_all_profile_offsets_match_one_based_lag_convention():
    frame=history()
    result=add_profile(frame)
    for h in range(1,25):
        expected=[24*d-h+1 for d in range(1,8)]
        np.testing.assert_array_equal(result.loc[h-1,[f'scaled_aligned_day_{d}' for d in range(1,8)]],expected)
    assert result.profile_observed_days.eq(7).all()
    changed=frame.assign(y=1e9,building_id='other',site_id='other',timestamp='2099-01-01')
    np.testing.assert_array_equal(result[profile_columns()],add_profile(changed)[profile_columns()])


def test_missing_intermediate_history_is_not_filled_or_dropped():
    frame=history()
    frame.loc[0,'scaled_load_lag_48']=np.nan
    result=add_profile(frame)
    assert len(result)==24 and result.profile_observed_days.iloc[0]==6
    assert pd.isna(result.scaled_aligned_day_2.iloc[0])
    assert result.scaled_profile_mean.iloc[0]==pytest.approx(np.mean([24,72,96,120,144,168]))
    frame.loc[0,'scaled_day_anchor']=999
    with pytest.raises(AssertionError):add_profile(frame)


@pytest.mark.parametrize('lead',[0,25,1.5,np.nan])
def test_invalid_leads_fail(lead):
    frame=history();frame['lead_hour']=frame.lead_hour.astype(float);frame.loc[0,'lead_hour']=lead
    with pytest.raises(ValueError):add_profile(frame)


def example_plan():
    counts=dict(A=80,B=80,C=80,D=80,E=40,Lamb=60,Robin=38,Wolf=26)
    cohort=pd.DataFrame([dict(site_id=s,building_id=f'{s}_{i}') for s,n in counts.items() for i in range(n)])
    targets=[f'{s}_test' for s in counts]
    cohort=pd.concat([cohort,pd.DataFrame(dict(site_id=list(counts),building_id=targets))],ignore_index=True)
    regions={s:('Europe' if s in ['Lamb','Robin','Wolf'] else 'North America') for s in counts}
    old=[]
    for i,sources in enumerate([['A','B','C'],['A','C','D'],['B','C','D'],['A','B','Robin'],['A','C','Wolf'],['B','D','Robin']]):
        allowed=cohort[cohort.site_id.isin(sources) & ~cohort.building_id.isin(targets)]
        # Allocate evenly by site for a small valid historical fixture.
        chosen=balanced_exact(allowed.assign(building_id=allowed.site_id),150,11)
        counts_by_site=chosen.groupby('site_id').size()
        ids=sum([allowed.loc[allowed.site_id.eq(s),'building_id'].head(int(counts_by_site[s])).tolist() for s in sources],[])
        old.append(dict(key=f'old{i}',source_count=3,sources=sources,buildings=ids,inner_sites=sources[:2]))
    manifest=dict(cases=old,target_plan=dict(target_buildings=targets))
    return cohort,manifest,regions


def test_plan_is_label_free_deterministic_and_preserves_common_buildings():
    cohort,old,regions=example_plan()
    cases=make_cases(cohort,old,regions)
    assert cases==make_cases(cohort.sample(frac=1,random_state=3).assign(y=1e12),old,regions)
    assert len(cases)==15
    for case in cases:
        assert len(case['buildings'])==150 and not set(case['buildings']) & set(old['target_plan']['target_buildings'])
    for pair in range(3):
        group=[c for c in cases if c['stage']=='paired' and c['pair']==pair]
        assert len(group)==3
        for site in group[0]['shared_sites']:
            assert all(c['by_site'][site]==group[0]['by_site'][site] for c in group)
            assert len(group[0]['by_site'][site])==62
        assert [c['condition'] for c in group]==CONDITIONS
        assert all(len(c['by_site'][c['replacement']])==26 for c in group)


def test_shared_row_sample_survives_replacement_with_different_capacities():
    pool=pd.DataFrame([dict(site_id=s,building_id=f'{s}{b}',row=i) for s,n in [('A',17),('B',25),('R',7),('S',30)]
                       for b in range(2) for i in range(n)])
    def case(replacement):
        return dict(pair=0,sources=['A','B',replacement],by_site={s:[f'{s}{b}' for b in range(2)] for s in ['A','B',replacement]})
    a=sample_matched(pool,case('R'),6,11)
    b=sample_matched(pool,case('S'),6,11)
    assert len(a)==len(b)==36
    pd.testing.assert_frame_equal(a[a.site_id.isin(['A','B'])],b[b.site_id.isin(['A','B'])])


def test_final_jobs_share_selected_parameters_without_duplicate_na_fits():
    cohort,old,regions=example_plan();cases=make_cases(cohort,old,regions)
    selections={f'{c["key"]}__{v}':dict(specification={'marker':c['key']},rounds=17) for c in cases for v in VARIANTS}
    jobs=final_specs(cases,selections,[11,29])
    assert len(jobs)==84 and len({j['key'] for j in jobs})==84
    for job in jobs:
        if job['policy']=='shared_na':
            case=next(c for c in cases if c['key']==job['case'])
            assert job['selection']==selections[f'paired_p{case["pair"]}_north_america__{job["variant"]}']
    assert not any('north_america__' in j['case'] and j['policy']=='shared_na' for j in jobs)


def test_gate_requires_magnitude_and_repetition_in_both_parameter_policies():
    rows=[]
    for pair in range(3):
        for seed in [11,29]:
            for condition in CONDITIONS:
                for policy in (['own'] if condition=='north_america' else ['own','shared_na']):
                    rows.append(dict(stage='paired',variant='profile',pair=pair,seed=seed,condition=condition,policy=policy,
                        wape_pct=23. if condition=='north_america' else 20.))
    summary=pd.DataFrame(rows)
    assert all(r['passes'] for r in gate_summary(summary))
    summary.loc[summary.condition.eq('north_america') & summary.pair.eq(0),'wape_pct']=19.
    result=gate_summary(summary)
    assert all(not r['passes'] and r['positive_repetitions']==4 for r in result)


@pytest.mark.parametrize('variant',VARIANTS)
def test_profile_model_fit_reload_and_prediction_do_not_read_future_labels(tmp_path,variant):
    frame=history(240)
    rng=np.random.default_rng(11)
    # Vary all lag rows but keep anchors consistent for the causal profile check.
    for name in [f'scaled_load_lag_{i}' for i in range(1,169)]:frame[name]*=rng.uniform(.9,1.1,len(frame))
    values=frame[[f'scaled_load_lag_{i}' for i in range(1,169)]].to_numpy()
    frame['scaled_day_anchor']=values[np.arange(len(frame)),24-frame.lead_hour.to_numpy()]
    frame['scaled_week_anchor']=values[np.arange(len(frame)),168-frame.lead_hour.to_numpy()]
    frame=add_profile(frame).assign(usage='Office',scale=2.,last1=2.)
    frame['day_anchor']=frame.scaled_day_anchor*2
    frame['y']=frame.day_anchor+rng.normal(0,.2,len(frame))
    features=['usage','lead_hour','scaled_load_lag_1']+(profile_columns() if variant=='profile' else [])
    model=ScenarioModel(candidates()[1],features,threads=1).fit(frame.iloc[:192],frame.iloc[192:],rounds=4)
    expected=model.predict(frame)
    np.testing.assert_array_equal(expected,model.predict(frame.assign(y=1e12)))
    path=tmp_path/'model.joblib';joblib.dump(model,path)
    np.testing.assert_array_equal(expected,joblib.load(path).predict(frame))
