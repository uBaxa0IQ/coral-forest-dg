import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_short_history import validate_day_budget


def test_preflight_rejects_the_observed_three_instead_of_sixteen_days_failure():
    frame=pd.DataFrame(dict(home=['a']*3,issue=pd.date_range('2013-01-01',periods=3)))
    with pytest.raises(ValueError,match="need 16 days.*'a': 3"):
        validate_day_budget(frame,['a'],16,'cv')


def test_preflight_checks_missing_homes_and_counts_unique_days():
    frame=pd.DataFrame(dict(home=['a']*16,issue=[pd.Timestamp('2013-01-01')]*16))
    with pytest.raises(ValueError,match="'b': 0"):
        validate_day_budget(frame,['a','b'],16,'cv')


def test_preflight_accepts_exact_budget():
    frame=pd.DataFrame(dict(home=['a']*16,issue=pd.date_range('2013-01-01',periods=16)))
    validate_day_budget(frame,['a'],16,'cv')
