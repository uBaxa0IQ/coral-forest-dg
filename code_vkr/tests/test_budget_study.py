import json
from pathlib import Path
import numpy as np
import pandas as pd
from vkr_energy.study.data import sample_sites
from vkr_energy.study.design import candidates, folds
from vkr_energy.study.calibration import estimate

CONFIG=json.loads((Path(__file__).resolve().parents[1]/'configs/forecast_1h_budget.json').read_text())


def test_budget_counts_and_candidate_space_are_exact():
    sites=list('ABCDEFGHIJKL')
    count=0
    for outer in sites:
        count+=12*len(CONFIG['methods'])*len(folds(sites,outer,CONFIG['search']['stages'][0],CONFIG['inner_windows']))
    assert count==2592
    assert len(sites)*(len(CONFIG['methods'])+len(CONFIG['paired_controls']))*len(CONFIG['final_seeds'])==108
    for method in CONFIG['methods']:
        choices=candidates(method,12,CONFIG['search']['seed'],CONFIG['search']['space'])
        assert len({json.dumps(p,sort_keys=True) for p in choices})==12
        assert all(p['rounds'] in [50,100] for p in choices)
        assert all(p.get('leaves',0)<=31 and p.get('depth',0)<=6 for p in choices)


def test_global_fit_cap_preserves_sites_and_buildings():
    parts=[]
    for site in 'ABCD':
        parts.append(pd.DataFrame(dict(site_id=site,building_id=np.repeat([site+'1',site+'2'],100),x=np.arange(200))))
    result=sample_sites(parts,100,927)
    assert len(result)==100
    assert result.site_id.nunique()==4
    assert result.building_id.nunique()==8
    pd.testing.assert_frame_equal(result,sample_sites(parts,100,927))


def test_runtime_gate_rejects_slow_measurements():
    checks=[]
    for method in CONFIG['methods']:
        for n in CONFIG['calibration']['training_sizes']:
            checks.append(dict(task=dict(method=method,training_cap=n),wall_seconds=100000.,seconds=100000.,
                               fit_seconds=90000.,metrics=dict(rows=100000)))
    result=estimate(checks,CONFIG,dict(sites=list('ABCDEFGHIJKL'),counts={'one_2017':8000000}))
    assert not result['passed']
    assert result['estimated_upper_hours']>24
    assert result['search_fits']==2592 and result['final_fits']==108
