"""Freeze and run the source-tuned baseline study in separate resumable phases."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import read, write, digest_file, now


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="baseline_source_v1")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_study.json")
    parser.add_argument("--phase", choices=["prepare", "calibrate", "search", "fit", "evaluate", "report", "all"], default="all")
    parser.add_argument("--frozen", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    workspace = args.workspace.resolve()
    run = workspace / "runs" / args.run_id
    report = workspace.parent / "vkr/results" / args.run_id
    run.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    if not args.frozen:
        if not (run / "config.json").exists():
            shutil.copyfile(args.config, run / "config.json")
        if not (run / "snapshot_manifest.json").exists():
            if read(args.config) != read(run / "config.json"):
                raise ValueError("Existing prepared run has another config; choose a new run ID")
            runtime = run / "runtime"
            sources = [*ROOT.glob("src/**/*.py"), ROOT / "tools/run_baseline_study.py",
                       ROOT / "tools/run_history_recipes.py", ROOT / "pyproject.toml", ROOT / "uv.lock"]
            hashes = {}
            for source in sources:
                relative = source.relative_to(ROOT)
                path = runtime / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, path)
                hashes[relative.as_posix()] = digest_file(path)
            packages = {name: importlib.metadata.version(name) for name in
                        ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "catboost", "joblib", "pyarrow"]}
            write(run / "snapshot_manifest.json", dict(runtime_hashes=hashes, config_sha256=digest_file(run / "config.json"),
                                                       packages=packages, created_at_utc=now()))
        return subprocess.call([sys.executable, "-u", str(run / "runtime/tools/run_baseline_study.py"),
                                "--frozen", "--workspace", str(workspace), "--run-id", args.run_id, "--phase", args.phase])
    if ROOT.resolve() != (run / "runtime").resolve():
        raise ValueError("Frozen runtime expected")
    snapshot = read(run / "snapshot_manifest.json")
    for name, expected in snapshot["runtime_hashes"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    if digest_file(run / "config.json") != snapshot["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    for name, expected in snapshot["packages"].items():
        if importlib.metadata.version(name) != expected:
            raise ValueError("Dependency changed: " + name)
    from vkr_energy.baselines.data import prepare, log, prepared_dir
    from vkr_energy.baselines.engine import calibrate, search, batch, evaluate
    from vkr_energy.baselines.report import summarize
    # Reuse the tested OS lock; it releases on interruption without a stale PID.
    sys.path.insert(0, str(ROOT / "tools"))
    from run_history_recipes import run_lock
    config = read(run / "config.json")
    phases = ["prepare", "calibrate", "search", "fit", "evaluate", "report"] if args.phase == "all" else [args.phase]
    with run_lock(run / "coordinator.lock"):
        write(report / "protocol.json", dict(config=config, snapshot=snapshot, run_id=args.run_id))
        try:
            manifest = prepare(workspace, run, report, config)
            for item in manifest["files"]:
                if digest_file(prepared_dir(run).parent / item["path"]) != item["sha256"]:
                    raise ValueError("Prepared data changed")
            if "calibrate" in phases:
                estimate = calibrate(run, report, config, manifest)
                log(f"Maximum-round time estimate {estimate['estimated_hours']:.2f}h; reserve {estimate['upper_reserve_hours']:.2f}h")
            gate = None
            if "search" in phases:
                gate = search(run, report, config, manifest)
            if any(phase in phases for phase in ["fit", "evaluate", "report"]):
                gate = gate or read(run / "final_protocol.json")
            if "fit" in phases:
                batch(gate["jobs"], run, report, config["workers"], "fit")
            if "evaluate" in phases:
                for task in gate["jobs"]:
                    if not (run / "jobs" / (task["key"] + ".json")).exists():
                        raise ValueError("All registered models must be fitted before outer evaluation")
                evaluate(run, report, config, gate)
            if "report" in phases:
                summarize(run, report, config, manifest, gate)
                write(report / "status.json", dict(state="complete", phase="complete", updated_at_utc=now()))
                log("COMPLETE: " + str(report / "results_brief.md"))
            else:
                write(report / "status.json", dict(state="phase_complete", phase=args.phase, updated_at_utc=now()))
            return 0
        except BaseException:
            write(report / "status.json", dict(state="failed", phase=args.phase, updated_at_utc=now(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
