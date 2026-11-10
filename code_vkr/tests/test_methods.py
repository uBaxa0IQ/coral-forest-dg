"""Behavioral checks against direct author calls and explicit controls."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from erasplit.ensemble import EraHistGradientBoostingRegressor
from anchorboosting import AnchorBooster
from vkr_energy.methods import make_method


@pytest.fixture
def data():
    rng = np.random.default_rng(292)
    X = rng.normal(size=(480, 5))
    env = np.repeat(["one", "two", "three", "four"], 120)
    y = 7 + 3 * X[:, 0] + rng.normal(size=480)
    return X, y, env


@pytest.mark.parametrize("name", ["era", "directional_era", "era_control", "anchor", "anchor_control"])
def test_adapter_matches_direct_author_call(data, name):
    X, y, env = data
    _, e = np.unique(env, return_inverse=True)
    z = (y - y.mean()) / y.std()
    p = dict(max_iter=5, max_leaf_nodes=7, max_bins=32, min_samples_leaf=12, learning_rate=.1)
    with threadpool_limits(limits=1):
        if name.startswith("anchor"):
            p = dict(num_boost_round=5, gamma=1. if name == "anchor_control" else 4.,
                     num_leaves=7, min_data_in_leaf=12, learning_rate=.1)
            direct = AnchorBooster(**p, objective="regression", alpha_cvar=1., min_gain_to_split=1e-8,
                                   verbosity=-1, num_threads=1, seed=11, deterministic=True,
                                   force_col_wise=True).fit(X, z, Z=np.eye(4)[e])
        else:
            p["strength"] = 0. if name == "era_control" else 1.
            direct = EraHistGradientBoostingRegressor(
                **{k: v for k, v in p.items() if k != "strength"},
                gamma=1. if name == "era" else 0., blama=1. if name == "directional_era" else 0.,
                vanna=1. if name == "era_control" else 0., early_stopping=False,
                n_jobs=1, random_state=11).fit(X, z, e.astype(np.int32))
        adapter = make_method(name, 11, p).fit(X, y, env)
        np.testing.assert_allclose(adapter.predict(X), direct.predict(X) * y.std() + y.mean(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(adapter.predict(X[:3]), adapter.predict(X)[:3], rtol=0, atol=1e-12)


def test_source_scaling_and_domain_relabeling(data):
    X, y, env = data
    p = dict(max_iter=5, max_leaf_nodes=7, max_bins=32, min_samples_leaf=12, strength=1.)
    with threadpool_limits(limits=1):
        a = make_method("era", 11, p).fit(X, y, env)
        b = make_method("era", 11, p).fit(X, y, np.array(["renamed_" + v for v in env]))
    assert a.mean_ == y.mean()
    assert a.scale_ == y.std()
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=0, atol=1e-12)


def test_rejects_invalid_training_inputs(data):
    X, y, env = data
    with pytest.raises(ValueError):
        make_method("hist_gbdt", 11, {}).fit(X, y[:-1], env)
    with pytest.raises(ValueError):
        make_method("hist_gbdt", 11, {}).fit(X, np.full_like(y, np.nan), env)
