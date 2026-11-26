"""Freeze and execute the exploratory benchmark survey; never invent a DG method."""
import argparse
import importlib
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
    parser.add_argument("--study", choices=["scenarios", "diversity", "frontier"], default="scenarios")
    parser.add_argument("--run-id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--phase", choices=["prepare", "calibrate", "search", "fit", "evaluate", "report", "all"], default="all")
    parser.add_argument("--frozen", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    defaults = {"scenarios": ("scenario_survey_v1", "scenario_survey.json"),
                "diversity": ("source_diversity_v1", "source_diversity.json"),
                "frontier": ("rescast_climate_v2", "rescast_climate.json")}
    args.run_id = args.run_id or defaults[args.study][0]
    args.config = args.config or ROOT / "configs" / defaults[args.study][1]
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    workspace = args.workspace.resolve()
    run = workspace / "runs" / args.run_id
    report = workspace.parent / "vkr/results" / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    if not args.frozen:
        if not (run / "config.json").exists():
            shutil.copyfile(args.config, run / "config.json")
        if not (run / "snapshot_manifest.json").exists():
            if read(args.config) != read(run / "config.json"):
                raise ValueError("Existing config differs")
            sources = [*ROOT.glob("src/**/*.py"), ROOT / "tools/run_scenario_study.py", ROOT / "tools/run_history_recipes.py",
                       ROOT / "pyproject.toml", ROOT / "uv.lock"]
            hashes = {}
            for source in sources:
                relative = source.relative_to(ROOT)
                path = run / "runtime" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, path)
                hashes[relative.as_posix()] = digest_file(path)
            packages = {name: importlib.metadata.version(name) for name in
                        ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "catboost", "joblib", "pyarrow"]}
            write(run / "snapshot_manifest.json", dict(runtime_hashes=hashes, config_sha256=digest_file(run / "config.json"),
                                                       packages=packages, created_at_utc=now()))
        command = [sys.executable, "-u", str(run / "runtime/tools/run_scenario_study.py"),
                   "--frozen", "--workspace", str(workspace), "--run-id", args.run_id, "--phase", args.phase]
        # Existing scenario snapshots predate --study and retain their old CLI.
        if args.study != "scenarios":
            command.extend(["--study", args.study])
        return subprocess.call(command)
    if ROOT != run / "runtime":
        raise ValueError("Expected immutable runtime")
    snapshot = read(run / "snapshot_manifest.json")
    for name, expected in snapshot["runtime_hashes"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    if digest_file(run / "config.json") != snapshot["config_sha256"]:
        raise ValueError("Frozen config changed")
    for name, version in snapshot["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Dependency changed: " + name)
    sys.path.insert(0, str(ROOT / "tools"))
    from run_history_recipes import run_lock
    data_module = importlib.import_module(f"vkr_energy.{args.study}.data")
    engine_module = importlib.import_module(f"vkr_energy.{args.study}.engine")
    report_module = importlib.import_module(f"vkr_energy.{args.study}.report")
    prepare, log = data_module.prepare, data_module.log
    calibrate, search, batch, evaluate = engine_module.calibrate, engine_module.search, engine_module.batch, engine_module.evaluate
    summarize = report_module.summarize
    config = read(run / "config.json")
    phases = ["prepare", "calibrate", "search", "fit", "evaluate", "report"] if args.phase == "all" else [args.phase]
    with run_lock(run / "coordinator.lock"):
        try:
            if (report / "status.json").exists() and read(report / "status.json")["state"] == "complete" and args.phase == "all":
                log("Already complete; existing reports preserved.")
                return 0
            write(report / "protocol.json", dict(run_id=args.run_id, config=config, snapshot=snapshot))
            write(report / "status.json", dict(state="running", phase="preparation", updated_at_utc=now()))
            manifest = prepare(workspace, run, report, config)
            for item in manifest["original_files"]:
                if digest_file(item["path"]) != item["sha256"]:
                    raise ValueError("Referenced source cache changed")
            if "calibrate" in phases:
                write(report / "status.json", dict(state="running", phase="calibration", updated_at_utc=now()))
                estimate = calibrate(run, report, config, manifest)
                log(f"Estimated maximum-round wall time: {estimate['estimated_hours']:.2f}h; reserve {estimate['reserve_hours']:.2f}h.")
            if "search" in phases:
                search(run, report, config, manifest)
            if "fit" in phases:
                batch(read(run / "final_protocol.json")["jobs"], run, report, config, "fit")
            if "evaluate" in phases:
                evaluate(run, report, config, read(run / "final_protocol.json"))
            if "report" in phases:
                summarize(run, report, manifest, read(run / "final_protocol.json"))
                write(report / "status.json", dict(state="complete", phase="report", updated_at_utc=now()))
                log(f"COMPLETE: {report / 'results_brief.md'}")
            elif args.phase != "all":
                write(report / "status.json", dict(state="phase_complete", phase=args.phase, updated_at_utc=now()))
        except BaseException:
            write(report / "status.json", dict(state="failed_or_interrupted", phase=args.phase, error=traceback.format_exc(), updated_at_utc=now()))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
