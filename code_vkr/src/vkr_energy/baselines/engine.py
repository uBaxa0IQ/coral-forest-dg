"""Resumable source-only search; final fitting and evaluation require a gate."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import traceback
import joblib
import numpy as np
import pandas as pd
from ..study.common import read, write, digest, digest_file, now
from ..study.data import balanced_sample
from .data import split, inner_folds, log, prepared_dir
from .models import Bundle, candidates
from .metrics import score, statistics


def job_path(run, task):
    return Path(run) / "jobs" / (task["key"] + ".json")


def execute(task):
    started = time.perf_counter()
    run = Path(task["run"])
    config = read(run / "config.json")
    manifest = read(prepared_dir(run) / "manifest.json")
    try:
        profile = task["specification"]["profile"]
        columns = manifest["feature_sets"][profile]
        if task["phase"] == "search":
            local = dict(config, tuning_rows=task.get("training_cap", config["tuning_rows"]))
            train, validation = split(run, profile, task["outer"], local, task["inner"], task["window"])
            specification = dict(task["specification"])
            specification["rounds"] = min(specification["rounds"], task.get("round_cap", specification["rounds"]))
            model = Bundle(task["method"], specification, columns, config["seed"], config["threads_per_worker"],
                           config.get("normalize_inputs", True), config.get("normalize_target", True))
            model.fit(train, validation)
            metrics = score(validation, model.predict(validation))
            reference = score(validation, validation.last1.to_numpy())
            result = dict(status="ok", task=task, rounds=model.rounds_, metrics=metrics, persistence=reference,
                          training_rows=len(train), validation_rows=len(validation), seconds=time.perf_counter() - started)
        elif task["phase"] == "fit":
            gate = read(run / "final_protocol.json")
            if task not in gate["jobs"] or digest(gate["selections"]) != gate["selection_sha256"]:
                raise ValueError("Final fit not registered")
            train, _ = split(run, profile, task["outer"], config, final=True)
            if task["outer"] in set(train.site_id):
                raise ValueError("Held-out domain reached final training")
            model = Bundle(task["method"], task["specification"], columns, task["seed"], config["threads_per_worker"],
                           config.get("normalize_inputs", True), config.get("normalize_target", True))
            model.fit(train, fixed_rounds=task["rounds"])
            path = run / "models" / (task["key"] + ".joblib")
            path.parent.mkdir(exist_ok=True)
            joblib.dump(model, path)
            replay = joblib.load(path)
            np.testing.assert_allclose(model.predict(train.iloc[:32]), replay.predict(train.iloc[:32]), atol=1e-10, rtol=0)
            result = dict(status="ok", task=task, training_rows=len(train), rounds=model.rounds_,
                          model_sha256=digest_file(path), seconds=time.perf_counter() - started)
        else:
            raise ValueError(task["phase"])
        write(job_path(run, task), result)
        return result
    except Exception:
        result = dict(status="failed", task=task, seconds=time.perf_counter() - started, error=traceback.format_exc())
        write(run / "failures" / (task["key"] + ".json"), result)
        return result


def batch(tasks, run, report, workers, phase):
    pending = []
    for task in tasks:
        path = job_path(run, task)
        if path.exists():
            saved = read(path)
            if saved["task"] != task or saved["status"] != "ok":
                raise ValueError("Job receipt changed")
        else:
            pending.append(task)
    complete = len(tasks) - len(pending)
    log(f"{phase}: {complete} saved, {len(pending)} remaining, {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, task): task for task in pending}
        for future in as_completed(futures):
            result = future.result()
            if result["status"] != "ok":
                for other in futures:
                    other.cancel()
                raise RuntimeError(result["error"])
            complete += 1
            log(f"{phase} {complete}/{len(tasks)} {result['task']['key']}: {result['seconds']:.1f}s")
            write(report / "status.json", dict(state="running", phase=phase, complete=complete, total=len(tasks),
                                               last_job=result["task"]["key"], updated_at_utc=now()))


def search(run, report, config, manifest):
    tasks = []
    for outer in manifest["sites"]:
        for method in config["methods"]:
            for spec in candidates(method)[:config["candidate_count"]]:
                for fold, (inner, window) in enumerate(inner_folds(manifest["sites"], outer, config["inner_windows"])):
                    tasks.append(dict(key=f"screen__{outer}__{method}__c{spec['candidate']:02d}__f{fold}",
                                      phase="search", run=str(run), outer=outer, method=method,
                                      specification=spec, inner=inner, window=window,
                                      training_cap=config["screen_rows"], round_cap=config["screen_rounds"]))
    write(report / "screen_plan.json", dict(tasks=tasks, total_fits=len(tasks)))
    batch(tasks, run, report, config["workers"], "screen")
    screening, refinement = [], []
    for outer in manifest["sites"]:
        for method in config["methods"]:
            choices = []
            for spec in candidates(method)[:config["candidate_count"]]:
                subset = [task for task in tasks if task["outer"] == outer and task["method"] == method
                          and task["specification"]["candidate"] == spec["candidate"]]
                value = float(np.mean([read(job_path(run, task))["metrics"]["nmae_pct"] for task in subset]))
                choices.append((value, spec["candidate"], subset))
                screening.append(dict(outer=outer, method=method, candidate=spec["candidate"], screen_nmae_pct=value))
            for _, _, subset in sorted(choices, key=lambda item: item[:2])[:config["retain_candidates"]]:
                for task in subset:
                    refined = dict(task, key=task["key"].replace("screen__", "refine__", 1), training_cap=config["tuning_rows"])
                    refined.pop("round_cap")
                    refinement.append(refined)
    pd.DataFrame(screening).to_csv(report / "screen_scores.csv", index=False)
    write(report / "search_plan.json", dict(tasks=refinement, screen_fits=len(tasks), refinement_fits=len(refinement)))
    batch(refinement, run, report, config["workers"], "refine")
    tasks = refinement
    selections, rows = {}, []
    for outer in manifest["sites"]:
        for method in config["methods"]:
            choices = []
            retained = {task["specification"]["candidate"] for task in tasks if task["outer"] == outer and task["method"] == method}
            for spec in candidates(method)[:config["candidate_count"]]:
                if spec["candidate"] not in retained:
                    continue
                selected = [task for task in tasks if task["outer"] == outer and task["method"] == method
                            and task["specification"]["candidate"] == spec["candidate"]]
                results = [read(job_path(run, task)) for task in selected]
                value = float(np.mean([item["metrics"]["nmae_pct"] for item in results]))
                choices.append((value, spec["candidate"], spec, results))
                rows.append(dict(outer=outer, method=method, candidate=spec["candidate"], score_nmae_pct=value,
                                 profile=spec["profile"], target=spec["target"], loss=spec["loss"]))
            value, _, spec, results = min(choices, key=lambda item: item[:2])
            selections[outer + "__" + method] = dict(specification=spec, cv_nmae_pct=value,
                                                     rounds=max(1, int(np.median([item["rounds"] for item in results]))))
    pd.DataFrame(rows).to_csv(report / "search_scores.csv", index=False)
    jobs = []
    for outer in manifest["sites"]:
        for method in config["methods"]:
            selected = selections[outer + "__" + method]
            for seed in config["final_seeds"]:
                jobs.append(dict(key=f"fit__{outer}__{method}__s{seed}", phase="fit", run=str(run), outer=outer,
                                 method=method, seed=seed, specification=selected["specification"], rounds=selected["rounds"]))
    gate = dict(selections=selections, selection_sha256=digest(selections), jobs=jobs, frozen_at_utc=now())
    if (run / "final_protocol.json").exists():
        previous = read(run / "final_protocol.json")
        if previous["selections"] != selections or previous["jobs"] != jobs:
            raise ValueError("Registered final selection differs")
        gate = previous
    write(run / "final_protocol.json", gate)
    write(report / "final_protocol.json", gate)
    return gate


def calibrate(run, report, config, manifest):
    path = report / "runtime_estimate.json"
    if path.exists() and read(path).get("config_sha256") == digest(config):
        return read(path)
    outer = manifest["sites"][0]
    inner, window = inner_folds(manifest["sites"], outer, config["inner_windows"])[1]
    observations = pd.read_csv(report / "calibration.csv").to_dict("records") if (report / "calibration.csv").exists() else []
    for method in config["methods"]:
        if len([row for row in observations if row["method"] == method]) == len(config["calibration_training_sizes"]):
            continue
        specification = dict(candidates(method)[6])  # residual / absolute / compact
        specification["rounds"] = 100
        for size in config["calibration_training_sizes"]:
            local = dict(config, tuning_rows=size)
            train, valid = split(run, "compact", outer, local, inner, window)
            model = Bundle(method, specification, manifest["feature_sets"]["compact"], config["seed"], config["threads_per_worker"],
                           config.get("normalize_inputs", True), config.get("normalize_target", True))
            started = time.perf_counter(); model.fit(train)  # fixed round count for timing comparison
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter(); prediction = model.predict(valid)
            inference_seconds = time.perf_counter() - started
            row = dict(method=method, rows=len(train), validation_rows=len(valid), rounds=100,
                       fit_seconds=fit_seconds, inference_seconds=inference_seconds, **score(valid, prediction))
            observations.append(row)
            log(f"calibration {method} {len(train):,} rows: {fit_seconds:.1f}s, source NMAE {row['nmae_pct']:.2f}%")
    pd.DataFrame(observations).to_csv(report / "calibration.csv", index=False)
    totals = []
    for method in config["methods"]:
        subset = [item for item in observations if item["method"] == method]
        small, large = subset[0], subset[-1]
        round_cap = max(item["rounds"] for item in candidates(method))
        # Full candidate budget, no assumed early-stop speedup; windows may be wider.
        screen_seconds = small["fit_seconds"] * max(.5, config["screen_rows"] / small["rows"]) * (config["screen_rounds"] / 100) * config["candidate_count"] * 2 * len(manifest["sites"])
        tuning_seconds = small["fit_seconds"] * (round_cap / 100) * config["retain_candidates"] * 2 * len(manifest["sites"]) + screen_seconds
        final_seconds = large["fit_seconds"] * (config["final_rows"] / large["rows"]) * (round_cap / 100) * len(manifest["sites"]) * len(config["final_seeds"])
        eval_rows = manifest["full_test_rows"] * len(config["final_seeds"]) + manifest["paired_rows"] * 11 * len(config["final_seeds"])
        inference_seconds = large["inference_seconds"] * (round_cap / 100) * eval_rows / large["validation_rows"]
        totals.append(dict(method=method, tuning_seconds=tuning_seconds, final_seconds=final_seconds, inference_seconds=inference_seconds))
    fit_wall = sum(item["tuning_seconds"] + item["final_seconds"] for item in totals) / config["workers"]
    inference_wall = sum(item["inference_seconds"] for item in totals)
    estimate = dict(created_at_utc=now(), config_sha256=digest(config), estimated_hours=(fit_wall + inference_wall) / 3600,
                    upper_reserve_hours=2 * (fit_wall + inference_wall) / 3600,
                    components=totals, caveat="Conservative maximum-round extrapolation; early stopping reduces work. Other workloads and memory/IO change timing.")
    write(path, estimate)
    return estimate


def evaluate_job(task):
    """All feature construction is finished; only inference and aggregation here."""
    run = Path(task["run"])
    config = read(run / "config.json")
    cache = prepared_dir(run)
    manifest = read(cache / "manifest.json")
    receipt = run / "evaluations" / (task["key"] + ".json")
    if receipt.exists():
        result = read(receipt)
        stats_path = receipt.with_suffix(".csv")
        if digest_file(stats_path) != result["stats_sha256"] or digest_file(run / "models" / (task["key"] + ".joblib")) != result["model_sha256"]:
            raise ValueError("Completed evaluation changed")
        return result
    model_path = run / "models" / (task["key"] + ".joblib")
    fitted = read(job_path(run, task))
    if fitted["model_sha256"] != digest_file(model_path):
        raise ValueError("Saved model changed")
    model = joblib.load(model_path)
    required = list(dict.fromkeys(model.features + ["y", "scale", "last1", "last24", "last168", "building_id", "site_id", "timestamp", "paired"]))
    rows, reference_rows = [], []
    output_folder = run / "predictions" / task["key"]
    output_folder.mkdir(parents=True, exist_ok=True)
    for path in sorted((cache / "test" / task["outer"]).glob("*.parquet")):
        frame = pd.read_parquet(path, columns=required)
        if frame.empty:
            continue
        prediction = model.predict(frame)
        saved = frame[["building_id", "timestamp", "y", "paired"]].copy(); saved["prediction"] = prediction
        saved.to_parquet(output_folder / path.name, index=False)
        for scope, mask in (("unseen_full", np.ones(len(frame), dtype=bool)), ("unseen_paired", frame.paired.to_numpy())):
            stat = statistics(frame.loc[mask], prediction[mask]); stat["scope"] = scope
            stat["site_id"] = task["outer"]; rows.append(stat)
            if task["seed"] == config["final_seeds"][0] and task["method"] == config["methods"][0]:
                for lag in (1, 24, 168):
                    baseline = statistics(frame.loc[mask], frame.loc[mask, f"last{lag}"].to_numpy())
                    baseline["scope"], baseline["site_id"], baseline["method"] = scope, task["outer"], f"persistence_{lag}"
                    reference_rows.append(baseline)
    # Same target hours for seen/unseen. The model sees its own 11 training sites.
    for site in manifest["sites"]:
        if site == task["outer"]:
            continue
        frame = pd.read_parquet(cache / f"paired_{site}.parquet", columns=required)
        prediction = model.predict(frame)
        stat = statistics(frame, prediction); stat["scope"], stat["site_id"] = "seen_paired", site
        rows.append(stat)
    stats = pd.concat(rows, ignore_index=True)
    stats["method"], stats["seed"], stats["outer"] = task["method"], task["seed"], task["outer"]
    destination = run / "evaluations" / (task["key"] + ".csv")
    destination.parent.mkdir(exist_ok=True)
    stats.to_csv(destination, index=False)
    if reference_rows:
        pd.concat(reference_rows, ignore_index=True).to_csv(run / "evaluations" / (task["outer"] + "__references.csv"), index=False)
    result = dict(status="ok", key=task["key"], model_sha256=fitted["model_sha256"], stats_sha256=digest_file(destination))
    write(receipt, result)
    return result


def evaluate(run, report, config, gate):
    # Each worker uses <=4 CPU threads. Evaluation is parallel by saved model.
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(evaluate_job, task): task for task in gate["jobs"]}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            log(f"evaluate {i}/{len(futures)} {result['key']}")
            write(report / "status.json", dict(state="running", phase="evaluation", complete=i, total=len(futures), updated_at_utc=now()))
