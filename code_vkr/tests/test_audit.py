import numpy as np
from vkr_energy.audit import longest_run


def test_missing_gap_edges_and_all_missing():
    assert longest_run([]) == 0
    assert longest_run([False, False]) == 0
    assert longest_run([True, True]) == 2
    assert longest_run([True, False, True, True, True, False, True]) == 3
    assert longest_run(np.isnan([np.nan, 1., np.nan, np.nan])) == 2
