"""Pure scheduling regression tests: no fit, data preparation, or subprocess launch."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_lamb_transfer as runner


def design():
    cases=[]
    for i in range(6):
        cases.append(dict(key=f'h{i}',stage='historical',condition='north_america'))
    for pair in range(3):
        for condition in ['north_america','other_europe','lamb_known']:
            cases.append(dict(key=f'p{pair}_{condition}',stage='paired',condition=condition))
    return dict(cases=cases,cv_rows={f'{c["key"]}:{fold}':100 for c in cases for fold in range(2)},
                historical_final_rows=200,paired_final_rows=200)


def test_counts_actual_scheduled_work_and_separates_reserve():
    # Per variant: 180 CV fits at 1s and 42 final fits at 2s = 264s.
    measurement=dict(seconds=1.,rounds=1000,training_rows=100)
    result=runner.runtime_estimate({'base':measurement,'profile':measurement},design())
    assert result['planned_fits']==444
    assert result['maximum_rounds_scenario_hours']==pytest.approx(528/3600)
    assert result['planning_reserve_hours']==pytest.approx(1056/3600)
    assert not result['provisional'] and not result['limit_enforced']


def test_uses_each_variant_measurement_and_flags_missing_measurement():
    a=dict(seconds=1.,rounds=1000,training_rows=100)
    b=dict(seconds=3.,rounds=1000,training_rows=100)
    before=runner.runtime_estimate({'base':a},design())
    assert before['provisional'] and before['measurement_used']['profile']=='base'
    after=runner.runtime_estimate({'base':a,'profile':b},design())
    assert not after['provisional']
    assert after['maximum_rounds_scenario_hours']==pytest.approx(1056/3600)


def test_long_duration_is_reported_without_runtime_rejection():
    result=runner.runtime_estimate({'base':dict(seconds=100000.,rounds=172,training_rows=100)},design())
    assert result['maximum_rounds_scenario_hours']>24
    assert result['limit_enforced'] is False


def test_different_fold_sizes_are_summed_instead_of_all_using_maximum():
    manifest=design()
    manifest['cv_rows']['h0:0']=200
    measurement=dict(seconds=1.,rounds=1000,training_rows=100)
    result=runner.runtime_estimate({'base':measurement,'profile':measurement},manifest)
    # Only six candidate fits per variant gain one second each.
    assert result['maximum_rounds_scenario_hours']==pytest.approx((528+12)/3600)


@pytest.mark.parametrize('field,value',[('rounds',0),('training_rows',0),('seconds',-1),('seconds',float('nan'))])
def test_rejects_invalid_timing_measurement(field,value):
    receipt=dict(seconds=1.,rounds=1000,training_rows=100)
    receipt[field]=value
    with pytest.raises(ValueError,match='timing'):
        runner.runtime_estimate({'base':receipt},design())
