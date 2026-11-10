"""Run or resume the frozen one-hour-ahead nested site/time comparison."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import read, write, digest_file, digest, now
from vkr_energy.study.data import prepare
from vkr_energy.study.engine import Coordinator, execute_job
from vkr_energy.study.design import folds, candidates
from vkr_energy.study.calibration import calibrate


@contextmanager
def exclusive_run_lock(path):
    # The OS releases this lock on crashes; no stale PID deletion is needed.
    with path.open("a+b") as f:
        if f.tell() == 0: f.write(b"0"); f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("This run already has an active coordinator") from error
        try: yield
        finally:
            f.seek(0)
            if os.name == "nt": msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Check six tiny source-only fits in spawned workers; no 2017 scores")
    parser.add_argument('--calibrate-only', action='store_true')
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    run = workspace / "runs" / args.run_id
    report = workspace.parent / "vkr/results" / args.run_id
    snapshot = read(run / "snapshot_manifest.json")
    if ROOT.resolve() != (run / "runtime").resolve(): raise RuntimeError("Launch the frozen runtime, not the editable source")
    for name, expected in snapshot["runtime_hashes"].items():
        if digest_file(ROOT / name) != expected: raise ValueError(f"Snapshot changed: {name}")
    for package, version in snapshot["packages"].items():
        if importlib.metadata.version(package) != version: raise ValueError(f"Package changed: {package}")
    if digest_file(run / "config.json") != snapshot["config_sha256"]: raise ValueError("Config changed")
    config = read(run / "config.json")
    with exclusive_run_lock(run / "coordinator.lock"):
        write(report / "status.json", dict(state="preparing", updated_at_utc=now(), pid=os.getpid()))
        try:
            info = prepare(workspace, run, report, config)
            protocol = dict(config=config, snapshot=snapshot, prepared_manifest_sha256=digest_file(run / "prepared/manifest.json"),
                            target="Electricity kWh at timestamp t, forecast issued at t-1 hour; no consumption history features",
                            note="Complete 2017 scores open only after all source selections; retrospective quality-screened cohort")
            if (run / "protocol.json").exists():
                if read(run / "protocol.json") != protocol: raise ValueError("Frozen protocol differs")
            else:
                write(run / "protocol.json", protocol); write(report / "protocol.json", protocol)
            planned = 0
            for outer in info["sites"]:
                count = config["search"]["candidates_per_method"]
                for stage in config["search"]["stages"]:
                    planned += count * len(folds(info["sites"], outer, stage, config["inner_windows"])) * len(config["methods"])
                    count = stage["retain"]
            final_fits = len(info["sites"]) * len(config["final_seeds"]) * (len(config["methods"]) + len(config["paired_controls"]))
            plan = dict(source_cv_fits_maximum=planned, final_fits=final_fits, sites=info["sites"], buildings=info["buildings"],
                        stages=config["search"]["stages"], preparation_completed_at_utc=now())
            write(report / "execution_plan.json", plan)
            print(f"READY: {info['buildings']} buildings / {len(info['sites'])} sites. "
                  f"Up to {planned:,} source CV fits + {final_fits} full-data final fits.", flush=True)
            if args.smoke_only:
                outer = info["sites"][0]
                inner, window = folds(info["sites"], outer, config["search"]["stages"][0], config["inner_windows"])[0]
                tasks = []
                for method in config["methods"]:
                    p = candidates(method, 1, config["search"]["seed"], config['search'].get('space'))[0]
                    p["rounds"] = 3
                    tasks.append(dict(key="preflight__" + method, phase="search", run=str(run), outer=outer,
                                      inner=inner, window=window, stage=0, method=method, parameters=p, seed=11))
                with ProcessPoolExecutor(max_workers=config["execution"]["search_workers"]) as pool:
                    checks = list(pool.map(execute_job, tasks))
                write(report / "source_preflight.json", checks)
                for check in checks:
                    print("PREFLIGHT", check["task"]["method"], check["status"], round(check["seconds"], 2), flush=True)
                    if check["status"] != "ok": raise RuntimeError(check["traceback"])
                write(report / "status.json", dict(state="preflight_passed", updated_at_utc=now(), **plan))
                return
            if args.prepare_only:
                write(report / "status.json", dict(state="prepared", updated_at_utc=now(), **plan))
                return
            if config.get('calibration'):
                budget_estimate = calibrate(run, report, config, info)
                if args.calibrate_only:
                    write(report/'status.json',dict(state='calibrated',updated_at_utc=now(),estimate=budget_estimate,**plan))
                    return
            coordinator = Coordinator(workspace, run, report, config, info)
            coordinator.status("running", phase="source_search", pid=os.getpid(), **plan)
            selection = coordinator.search()
            coordinator.final(selection)
        except KeyboardInterrupt:
            write(report / "status.json", dict(state="interrupted", updated_at_utc=now(), resume_supported=True))
            print("INTERRUPTED. Finished jobs are saved; relaunch the same console script to resume.", flush=True)
            raise
        except Exception:
            write(report / "status.json", dict(state="failed", updated_at_utc=now(), traceback=traceback.format_exc(), resume_supported=True))
            raise


if __name__ == "__main__": main()
