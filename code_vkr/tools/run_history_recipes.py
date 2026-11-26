"""Freeze, prepare and run two bounded BDG2 history adaptations."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import digest_file, read, write, now


@contextmanager
def run_lock(path):
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0"); stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="history_recipes_v1")
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/history_recipes.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--only-site")
    parser.add_argument("--frozen", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    workspace = args.workspace.resolve()
    run = workspace / "runs" / args.run_id
    report = workspace.parent / "vkr/results" / args.run_id
    if not args.frozen:
        if not run.exists():
            run.mkdir(parents=True)
            runtime = run / "runtime"
            sources = [*ROOT.glob("src/**/*.py"), ROOT / "tools/run_history_recipes.py", ROOT / "pyproject.toml", ROOT / "uv.lock"]
            hashes = {}
            for source in sources:
                relative = source.relative_to(ROOT)
                destination = runtime / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                hashes[relative.as_posix()] = digest_file(destination)
            shutil.copyfile(args.config, run / "config.json")
            packages = {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "lightgbm", "scikit-learn", "pyarrow", "joblib"]}
            write(run / "snapshot_manifest.json", dict(created_at_utc=now(), runtime_hashes=hashes,
                                                       config_sha256=digest_file(run / "config.json"), packages=packages))
        command = [sys.executable, "-u", str(run / "runtime/tools/run_history_recipes.py"), "--frozen",
                   "--workspace", str(workspace), "--run-id", args.run_id]
        if args.prepare_only:
            command.append("--prepare-only")
        if args.only_site:
            command += ["--only-site", args.only_site]
        return subprocess.call(command)
    if ROOT.resolve() != (run / "runtime").resolve():
        raise ValueError("Expected frozen runtime")
    snapshot = read(run / "snapshot_manifest.json")
    for name, expected in snapshot["runtime_hashes"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    if digest_file(run / "config.json") != snapshot["config_sha256"]:
        raise ValueError("Frozen config changed")
    for name, version in snapshot["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Dependency changed: " + name)
    config = read(run / "config.json")
    with run_lock(run / "coordinator.lock"):
        write(report / "protocol.json", dict(config=config, snapshot=snapshot, run_id=args.run_id,
                                             test_protocol="All 12 leave-site-out folds, sampled 2017 hours, no target-site fitting"))
        try:
            from vkr_energy.history.experiment import prepare, run_comparison
            write(report / "status.json", dict(state="preparing", started_at_utc=now(), pid=os.getpid()))
            manifest = prepare(workspace, run, report, config)
            if args.prepare_only:
                write(report / "status.json", dict(state="prepared", updated_at_utc=now()))
                return 0
            run_comparison(workspace, run, report, config, manifest, args.only_site)
            return 0
        except BaseException:
            write(report / "status.json", dict(state="failed", updated_at_utc=now(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
