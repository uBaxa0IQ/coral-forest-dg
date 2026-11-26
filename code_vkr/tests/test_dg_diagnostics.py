import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("dg_diagnostics", Path(__file__).parents[1] / "tools/run_dg_diagnostics.py")
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


def test_paired_comparison_averages_errors_and_preserves_denominators():
    # Two known models miss in opposite directions; ensembling would hide error.
    raw = pd.DataFrame(dict(building_id=["a"] * 3,
                            scope=["seen_paired", "seen_paired", "unseen_paired"],
                            n=[2, 2, 2], sum_y=[20., 20., 20.], sum_abs=[20., 20., 30.]))
    pairs = diagnostics.derive_gap(diagnostics.paired_errors(raw, ["building_id"]))
    assert pairs.wape_seen.iloc[0] == 100
    assert pairs.wape_unseen.iloc[0] == 150
    assert pairs.gap_pp.iloc[0] == 50
    assert pairs.n_seen.iloc[0] == 2
    changed = raw.copy()
    changed.loc[2, "sum_y"] = 21
    with pytest.raises(AssertionError):
        diagnostics.paired_errors(changed, ["building_id"])
    with pytest.raises(ValueError, match="Incomplete"):
        diagnostics.paired_errors(raw.iloc[:2], ["building_id"])


def test_pooled_wape_does_not_average_building_percentages():
    pairs = pd.DataFrame(dict(method=["m", "m"], n_seen=[10., 10.], n_unseen=[10., 10.],
                              sum_y_seen=[10., 1000.], sum_y_unseen=[10., 1000.],
                              sum_abs_seen=[1., 10.], sum_abs_unseen=[2., 10.]))
    pooled = diagnostics.reduce_pairs(pairs, ["method"]).iloc[0]
    assert pooled.wape_seen == pytest.approx(100 * 11 / 1010)
    assert pooled.gap_pp == pytest.approx(100 / 1010)


def test_support_excludes_held_out_site():
    pools = dict(a=pd.DataFrame(dict(scale=[1., 2., 3.], usage=["office"] * 3)),
                 b=pd.DataFrame(dict(scale=[1e9], usage=["secret"])))
    support = diagnostics.source_support(pools, "b")
    assert support["scale_high"] < 3
    assert support["usages"] == ["office"]
    pools["b"].scale = 1e12
    assert diagnostics.source_support(pools, "b") == support


def test_causal_slices_do_not_use_target_and_partition_errors():
    frame = pd.DataFrame(dict(building_id=["a", "a", "b"], y=[10., 20., 30.],
                              last1=[10., 10., 30.], scale=[10., 10., 30.], usage=["office"] * 3,
                              scaled_load_diff_1=[.01, .1, .3], scaled_load_std_24=[.01, .2, .4],
                              airTemperature_origin=[-5., 10., np.nan],
                              timestamp=pd.to_datetime(["2017-01-01", "2017-04-01", "2017-10-01"])))
    support = dict(scale_low=5, scale_high=20, usages=["office"])
    original = diagnostics.regime_labels(frame, support)
    changed = frame.copy()
    changed.y = 1e9
    after = diagnostics.regime_labels(changed, support)
    for family in original:
        if family != "target_jump_retrospective":
            np.testing.assert_array_equal(original[family], after[family])
    prediction = np.array([9., 18., 34.])
    stats = diagnostics.regime_stats(frame, prediction, support)
    totals = stats.groupby("family")[diagnostics.SUMS].sum()
    for row in totals.itertuples():
        assert row.n == 3
        assert row.sum_y == 60
        assert row.sum_abs == 7
