"""Run with the archived NIR interpreter to compare actual NIR v4 adapters.

This is an implementation migration check, not independent paper replication.
The VKR runtime never imports the NIR package; only this verification does.
"""
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
NIR = ROOT.parent / "code_nir"
sys.path[:0] = [str(ROOT / "src"), str(NIR), str(NIR / "src")]
from research_versions.tuned_v4.models import TunedModel
from vkr_energy.methods import make_method

rng = np.random.default_rng(192)
X, V = rng.normal(size=(480, 6)), rng.normal(size=(61, 6))
env = np.repeat(np.arange(4), 120)
y = 4 + X[:, 0] + .4 * rng.normal(size=len(X))
config = json.loads((ROOT / "configs/development_pilot.json").read_text(encoding="utf-8"))
checks = []
with threadpool_limits(limits=1):
    for method, original in config["methods"].items():
        if method == "lightgbm":
            continue  # new ordinary baseline, not a NIR adapter
        p = dict(original)
        for key in ["max_iter", "num_boost_round"]:
            if key in p:
                p[key] = 5
        old_name = {"era_control": "era", "anchor_control": "anchor"}.get(method, method)
        old = TunedModel(old_name, "regression", 11, p).fit(X, y, env)
        new = make_method(method, 11, p).fit(X, y, env)
        difference = float(np.max(np.abs(old.predict(V) - new.predict(V))))
        assert difference <= 1e-12, (method, difference)
        checks.append(dict(method=method, max_prediction_difference=difference))
result = dict(verified=True, reference="code_nir/research_versions/tuned_v4/models.py",
              reference_sha256=sha256((NIR / "research_versions/tuned_v4/models.py").read_bytes()).hexdigest(),
              checks=checks, packages={p: importlib.metadata.version(p) for p in ["numpy", "scikit-learn", "erasplit", "anchorboosting", "lightgbm"]},
              claim="Adapter equivalence on a deterministic regression fixture; no claim of reproducing article tables")
output = ROOT.parent / "vkr/results/method_verification"
output.mkdir(parents=True, exist_ok=True)
(output / "nir_adapter_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
