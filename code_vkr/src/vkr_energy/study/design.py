import numpy as np
from .common import digest


def candidates(method, count, seed, space=None):
    rng = np.random.default_rng(int(digest([seed, method])[:12], 16))
    result = []
    while len(result) < count:
        p = dict(rounds=int(rng.choice([200, 400, 700, 1000])), learning_rate=float(rng.choice([.02, .04, .07, .1, .15])))
        if method == "catboost":
            p.update(depth=int(rng.choice([4, 6, 8])), l2_leaf_reg=float(rng.choice([1., 3., 10., 30.])),
                     random_strength=float(rng.choice([0., .5, 1., 2.])), border_count=int(rng.choice([64, 128])))
        else:
            p.update(leaves=int(rng.choice([7, 15, 31, 63])), min_leaf=int(rng.choice([24, 64, 128, 256])),
                     bins=int(rng.choice([32, 64, 128])), l2=float(rng.choice([0., .1, 1., 10.])))
            if method in {"era", "directional_era"}:
                p["strength"] = float(rng.choice([0., .1, .3, .6, 1.]))
            if method == "anchor":
                # The author's leaf reoptimization does not implement an L2 leaf penalty.
                p.pop("l2")
                p["gamma"] = float(rng.choice([1., 2., 4., 8., 16., 32.]))
        if not result:
            p.update(rounds=400, learning_rate=.07)
            if method == "catboost":
                p.update(depth=6, l2_leaf_reg=3., random_strength=1., border_count=128)
            else:
                p.update(leaves=31, min_leaf=64, bins=64)
                if "l2" in p: p["l2"] = 1.
                if "strength" in p: p["strength"] = .3
                if "gamma" in p: p["gamma"] = 4.
        if space is not None:
            if not result:
                p.update(rounds=max(space['rounds']), learning_rate=.07)
                if method == 'catboost': p.update(depth=max(space['depth']), border_count=64)
                else: p.update(leaves=max(space['leaves']), min_leaf=24, bins=64)
            else:
                p['rounds'] = int(rng.choice(space['rounds']))
                if method == 'catboost':
                    p['depth'] = int(rng.choice(space['depth']))
                else: p['leaves'] = int(rng.choice(space['leaves']))
        if p not in result:
            result.append(p)
    return result


def backend_parameters(method, parameters, cap=None):
    p = dict(parameters)
    rounds = p.pop("rounds")
    if cap is not None: rounds = min(rounds, cap)
    if method == "catboost":
        return dict(iterations=rounds, **p)
    leaves, minimum, bins = p.pop("leaves"), p.pop("min_leaf"), p.pop("bins")
    l2 = p.pop("l2", 0.)
    if method in {"hist_gbdt", "era", "directional_era"}:
        return dict(max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=minimum,
                    max_bins=bins, l2_regularization=l2, **p)
    if method == "lightgbm":
        return dict(n_estimators=rounds, num_leaves=leaves, min_child_samples=minimum,
                    max_bin=bins, reg_lambda=l2, min_split_gain=1e-8, **p)
    if method == "anchor":
        return dict(num_boost_round=rounds, num_leaves=leaves, min_data_in_leaf=minimum, max_bin=bins, **p)
    raise ValueError(method)


def folds(sites, outer, stage, windows):
    remaining = [s for s in sites if s != outer]
    if stage["inner_site_count"] != "all":
        positions = np.linspace(0, len(remaining) - 1, stage["inner_site_count"]).round().astype(int)
        remaining = [remaining[i] for i in positions]
    if stage["all_windows"]:
        return [(s, w) for s in remaining for w in range(len(windows))]
    return [(s, i % len(windows)) for i, s in enumerate(remaining)]


def paired_parameters(method, parameters):
    p = dict(parameters)
    if method in {"era", "directional_era"}: p["strength"] = 0.
    elif method == "anchor": p["gamma"] = 1.
    else: raise ValueError(method)
    return p
