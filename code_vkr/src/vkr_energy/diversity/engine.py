from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import traceback
import joblib
import numpy as np
import pandas as pd
from ..data import seed_for
from ..study.common import read, write, digest, digest_file, now
from ..scenarios.models import ScenarioModel, candidates
from ..scenarios.data import balanced_exact, log
from ..baselines.metrics import score, statistics
from .data import load_pool, load_test, split


def execute(task):
    run = Path(task["run"])
    path = run / "jobs" / (task["key"] + ".json")
    if path.exists():
        saved = read(path)
        if saved["task"] != task or saved["status"] != "ok":
            raise ValueError("Job checkpoint changed")
        if task["phase"] == "fit" and digest_file(run / "models" / (task["key"] + ".joblib")) != saved["model_sha256"]:
            raise ValueError("Model checkpoint changed")
        return saved
    started = time.perf_counter()
    try:
        config = read(run / "config.json")
        manifest = read(run / "prepared/manifest.json")
        case = next(c for c in manifest["cases"] if c["key"] == task["case"])
        pool = load_pool(str(run), task["case"])
        if task["phase"] != "fit":
            train, valid = split(pool, task["inner"], task["window"])
            train = balanced_exact(train, task["cap"], seed_for(config["seed"], task["case"], task["inner"], "cv"))
            model = ScenarioModel(task["specification"], manifest["features"], config["seed"], config["threads"])
            model.fit(train, valid, rounds=task["round_cap"], stopping=config["early_stopping"])
            result = dict(metrics=score(valid, model.predict(valid)), rounds=model.rounds_, validation_rows=len(valid),
                          earliest_validation_issue=str(valid.issue_time.min()))
        else:
            gate = read(run / "final_protocol.json")
            if task not in gate["jobs"] or digest(gate["selections"]) != gate["selection_sha256"]:
                raise ValueError("Unregistered final fit")
            train = balanced_exact(pool[pool.timestamp < config["train_end"]], manifest["final_rows"], seed_for(task["seed"], task["case"], "final"))
            if len(train) != manifest["final_rows"] or train.building_id.nunique() != manifest["final_buildings"]:
                raise ValueError("Final training budget differs")
            if set(train.site_id) != set(case["sources"]) or set(train.building_id) != set(case["buildings"]):
                raise ValueError("Final training source coverage differs")
            model = ScenarioModel(task["specification"], manifest["features"], task["seed"], config["threads"])
            model.fit(train, rounds=task["rounds"])
            model_path = run / "models" / (task["key"] + ".joblib")
            model_path.parent.mkdir(exist_ok=True)
            joblib.dump(model, model_path)
            np.testing.assert_allclose(model.predict(train.iloc[:32]), joblib.load(model_path).predict(train.iloc[:32]), rtol=0, atol=1e-10)
            result = dict(rounds=model.rounds_, model_sha256=digest_file(model_path))
        result.update(status="ok", task=task, training_rows=len(train), training_buildings=int(train.building_id.nunique()),
                      training_buildings_sha256=digest(sorted(train.building_id.astype(str).unique())),
                      training_sites=sorted(train.site_id.astype(str).unique()), latest_training_target=str(train.timestamp.max()),
                      seconds=time.perf_counter() - started)
        write(path, result)
        return result
    except Exception:
        write(run / "failures" / (task["key"] + ".json"), dict(task=task, error=traceback.format_exc(), updated_at_utc=now()))
        raise


def batch(tasks, run, report, config, phase):
    pending = []
    for task in tasks:
        path = run / "jobs" / (task["key"] + ".json")
        if path.exists():
            execute(task)  # Validates receipt and, for final fits, saved model hash.
        else:
            pending.append(task)
    done = len(tasks) - len(pending)
    log(f"{phase}: {done} saved, {len(pending)} remaining")
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(execute, task) for task in pending]
        for future in as_completed(futures):
            result = future.result()
            done += 1
            log(f"{phase} {done}/{len(tasks)} {result['task']['key']}: {result['seconds']:.1f}s")
            write(report / "status.json", dict(state="running", phase=phase, complete=done, total=len(tasks), updated_at_utc=now()))


def search(run, report, config, manifest):
    screen = []
    for case in manifest["cases"]:
        for spec in candidates():
            for fi, (inner, window) in enumerate(zip(case["inner_sites"], config["inner_windows"])):
                screen.append(dict(key=f"screen__{case['key']}__c{spec['candidate']}__i{fi}", run=str(run), phase="screen",
                                   case=case["key"], specification=spec, inner=inner, window=window,
                                   cap=config["screen_rows"], round_cap=config["screen_rounds"]))
    batch(screen, run, report, config, "screen")
    refine = []
    for case in manifest["cases"]:
        ranking = []
        for spec in candidates():
            scores = [read(run / "jobs" / f"screen__{case['key']}__c{spec['candidate']}__i{i}.json")["metrics"]["nmae_pct"] for i in range(2)]
            ranking.append((float(np.mean(scores)), spec["candidate"], spec))
        for _, _, spec in sorted(ranking, key=lambda row: row[:2])[:config["retain_candidates"]]:
            for fi, (inner, window) in enumerate(zip(case["inner_sites"], config["inner_windows"])):
                refine.append(dict(key=f"refine__{case['key']}__c{spec['candidate']}__i{fi}", run=str(run), phase="refine",
                                   case=case["key"], specification=spec, inner=inner, window=window,
                                   cap=config["refine_rows"], round_cap=config["maximum_rounds"]))
    batch(refine, run, report, config, "refine")
    selections, jobs = {}, []
    for case in manifest["cases"]:
        local = [t for t in refine if t["case"] == case["key"]]
        ranking = []
        for ci in sorted({t["specification"]["candidate"] for t in local}):
            selected = [t for t in local if t["specification"]["candidate"] == ci]
            receipts = [read(run / "jobs" / (t["key"] + ".json")) for t in selected]
            ranking.append((float(np.mean([r["metrics"]["nmae_pct"] for r in receipts])), ci, selected[0]["specification"],
                            max(1, int(np.median([r["rounds"] for r in receipts])))))
        metric, _, spec, rounds = sorted(ranking, key=lambda row: row[:2])[0]
        selections[case["key"]] = dict(specification=spec, rounds=rounds, source_cv_nmae_pct=metric)
        for seed in config["final_seeds"]:
            jobs.append(dict(key=f"fit__{case['key']}__s{seed}", run=str(run), phase="fit", case=case["key"],
                             seed=seed, specification=spec, rounds=rounds))
    gate = dict(selections=selections, selection_sha256=digest(selections), jobs=jobs,
                screen_fits=len(screen), refine_fits=len(refine), final_fits=len(jobs))
    if (run / "final_protocol.json").exists() and read(run / "final_protocol.json") != gate:
        raise ValueError("Final gate changed")
    write(run / "final_protocol.json", gate)
    write(report / "final_protocol.json", gate)
    return gate


def calibrate(run, report, config, manifest):
    path = report / "runtime_estimate.json"
    if path.exists():
        return read(path)
    timings = []
    for count in (3, 11):
        case = next(c for c in manifest["cases"] if c["source_count"] == count)
        pool = load_pool(str(run), case["key"])
        pool = pool[pool.timestamp < config["train_end"]]
        for cap in (config["screen_rows"], manifest["final_rows"]):
            sample = balanced_exact(pool, cap, config["seed"])
            model = ScenarioModel(candidates()[0], manifest["features"], config["seed"], config["threads"])
            started = time.perf_counter()
            model.fit(sample, rounds=config["calibration_rounds"])
            seconds = time.perf_counter() - started
            timings.append(dict(source_count=count, rows=len(sample), cap=cap, rounds=config["calibration_rounds"], seconds=seconds))
            log(f"Calibration {count} sites, {len(sample)} rows: {seconds:.1f}s/{config['calibration_rounds']} trees")
    total = 0.
    for count in (3, 11):
        n_cases = sum(c["source_count"] == count for c in manifest["cases"])
        small = next(t for t in timings if t["source_count"] == count and t["cap"] == config["screen_rows"])
        large = next(t for t in timings if t["source_count"] == count and t["cap"] == manifest["final_rows"])
        total += n_cases * (len(candidates()) * 2 * small["seconds"] * config["screen_rounds"] / small["rounds"]
                            + (config["retain_candidates"] * 2 + len(config["final_seeds"])) * large["seconds"] * config["maximum_rounds"] / large["rounds"]) / config["workers"]
    result = dict(timings=timings, estimated_hours=1.25 * total / 3600, reserve_hours=2.5 * total / 3600,
                  caveat="Maximum-round source-only extrapolation with 25% overhead; refinement uses full-fit timing conservatively. Early stopping can shorten the run.", created_at_utc=now())
    write(path, result)
    pd.DataFrame(timings).to_csv(report / "calibration_timings.csv", index=False)
    return result


def evaluate_job(task):
    run = Path(task["run"])
    manifest = read(run / "prepared/manifest.json")
    gate = read(run / "final_protocol.json")
    if task not in gate["jobs"]:
        raise ValueError("Unregistered evaluation")
    case = next(c for c in manifest["cases"] if c["key"] == task["case"])
    path = run / "evaluations" / (task["key"] + ".csv")
    model_path = run / "models" / (task["key"] + ".joblib")
    model_hash = read(run / "jobs" / (task["key"] + ".json"))["model_sha256"]
    if digest_file(model_path) != model_hash:
        raise ValueError("Saved model changed")
    if path.with_suffix(".json").exists():
        saved = read(path.with_suffix(".json"))
        if digest_file(path) != saved["stats_sha256"] or saved["model_sha256"] != model_hash:
            raise ValueError("Evaluation checkpoint changed")
        return task["key"]
    test = load_test(str(run))
    test = test[test.site_id.isin(case["test_sites"])].reset_index(drop=True)
    model = joblib.load(model_path)
    predictions = dict(lightgbm=model.predict(test), persistence_1=test.last1.to_numpy(),
                       persistence_day=test.day_anchor.to_numpy(), persistence_week=test.week_anchor.to_numpy(),
                       persistence_day_week=(test.day_anchor.to_numpy() + test.week_anchor.to_numpy()) / 2)
    rows, target_keys = [], {}
    for site, frame in test.groupby("site_id", observed=True):
        scope = "eleven_unseen" if case["source_count"] == 11 else ("three_known" if site in case["sources"] else "three_unseen")
        target_keys[site] = digest(frame[["building_id", "timestamp", "y"]].astype(str).values.tolist())
        if target_keys[site] != manifest["target_hashes"][site]:
            raise ValueError("Evaluation target hours changed")
        for method, prediction in predictions.items():
            for lead in ([0] + list(range(1, 25)) if method == "lightgbm" else [0]):
                current = frame if lead == 0 else frame[frame.lead_hour == lead]
                stats = statistics(current, prediction[current.index.to_numpy()])
                stats["site_id"], stats["method"], stats["lead_hour"], stats["scope"] = site, method, lead, scope
                rows.append(stats)
    stats = pd.concat(rows, ignore_index=True)
    stats["case"], stats["partition"], stats["seed"] = case["key"], case["partition"], task["seed"]
    path.parent.mkdir(exist_ok=True)
    stats.to_csv(path, index=False)
    output = run / "predictions" / (task["key"] + ".parquet")
    output.parent.mkdir(exist_ok=True)
    saved = test[["building_id", "site_id", "timestamp", "issue_time", "lead_hour", "y"]].copy()
    for method, prediction in predictions.items():
        saved[method] = prediction
    saved.to_parquet(output, index=False)
    write(path.with_suffix(".json"), dict(stats_sha256=digest_file(path), model_sha256=model_hash,
                                        predictions_sha256=digest_file(output), target_keys=target_keys, rows=len(test)))
    return task["key"]


def evaluate(run, report, config, gate):
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(evaluate_job, task) for task in gate["jobs"]]
        for i, future in enumerate(as_completed(futures), 1):
            log(f"evaluate {i}/{len(futures)} {future.result()}")
            write(report / "status.json", dict(state="running", phase="evaluation", complete=i, total=len(futures), updated_at_utc=now()))
