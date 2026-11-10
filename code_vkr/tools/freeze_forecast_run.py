"""Create a self-contained immutable source snapshot before a long experiment."""
import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import digest_file, write, now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="forecast_1h_budget_v2")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/forecast_1h_budget.json")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum(): raise ValueError("Invalid run ID")
    run = ROOT / "runs" / args.run_id
    if run.exists(): raise RuntimeError("Run already exists; resume it or choose a new run ID")
    runtime = run / "runtime"
    files = list((ROOT / "src").rglob("*.py")) + [ROOT / "tools/run_forecast_study.py", ROOT / "pyproject.toml", ROOT / "uv.lock"]
    hashes = {}
    for source in files:
        relative = source.relative_to(ROOT)
        destination = runtime / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        hashes[relative.as_posix()] = digest_file(destination)
    shutil.copyfile(args.config, run / "config.json")
    packages = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "catboost", "erasplit", "anchorboosting", "pyarrow", "threadpoolctl"]}
    manifest = dict(run_id=args.run_id, workspace=str(ROOT), created_at_utc=now(), runtime_hashes=hashes,
                    config_sha256=digest_file(run / "config.json"), packages=packages)
    write(run / "snapshot_manifest.json", manifest)
    report = ROOT.parent / "vkr/results" / args.run_id
    write(report / "snapshot_manifest.json", manifest)
    print(json.dumps(dict(run_id=args.run_id, runtime=str(runtime), report=str(report)), indent=2))


if __name__ == "__main__": main()
