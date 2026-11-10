"""Registry: each algorithm has its own module and receives the same inputs."""
from .hist_gbdt import HistGBDT
from .lightgbm import LightGBM
from .era import Era
from .directional_era import DirectionalEra
from .anchor import Anchor

METHODS = {"hist_gbdt": HistGBDT, "lightgbm": LightGBM, "era": Era,
           "directional_era": DirectionalEra, "era_control": Era,
           "anchor": Anchor, "anchor_control": Anchor}


def make_method(name, seed, parameters):
    return METHODS[name](seed=seed, **parameters)
