"""Source-only two-stage selection; paired controls share parameters and budget."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import traceback
import joblib
import numpy as np
import pandas as pd
from ..data import seed_for
from ..study.common import read, write, digest, digest_file, now
from ..baselines.metrics import score, statistics
from .data import load_pool, load_test, source_split, inner_folds, final_pair, balanced_exact, log
from .models import candidates, ScenarioModel


def make_model(specification, manifest, seed, threads):
    if manifest.get("categorical_features"):
        from ..frontier.models import RichTemporalModel
        return RichTemporalModel(specification, manifest["feature_columns"], seed, threads, manifest["categorical_features"])
    return ScenarioModel(specification, manifest["feature_columns"], seed, threads)


def execute(task):
    started = time.perf_counter()
    run = Path(task["run"])
    config, manifest = read(run / "config.json"), read(run / "prepared/manifest.json")
    destination = run / "jobs" / (task["key"] + ".json")
    if destination.exists():
        receipt = read(destination)
        if receipt["task"] != task or receipt["status"] != "ok":
            raise ValueError("Saved job changed")
        if task["phase"] == "fit" and digest_file(run / "models" / (task["key"] + ".joblib")) != receipt["model_sha256"]:
            raise ValueError("Saved model changed")
        return receipt
    try:
        pool = load_pool(str(run), task["horizon"])
        plan = manifest["plan"][task["axis"]]
        if task["phase"] in ("screen", "refine"):
            train, valid = source_split(pool, task["axis"], plan, task["outer"], config, task["inner"], task["window"])
            train = balanced_exact(train, task["training_cap"], seed_for(config["seed"], task["axis"], task["outer"], task["inner"], "cv"))
            model = make_model(task["specification"], manifest, config["seed"], config["threads"])
            model.fit(train, valid, rounds=task["round_cap"], stopping=config["early_stopping"])
            result = dict(status="ok", task=task, training_rows=len(train), validation_rows=len(valid),
                          rounds=model.rounds_, metrics=score(valid, model.predict(valid)))
        else:
            gate = read(run / "final_protocol.json")
            if task not in gate["jobs"] or digest(gate["selections"]) != gate["selection_sha256"]:
                raise ValueError("Unregistered final fit")
            known, unseen = final_pair(pool, task["axis"], plan, task["outer"], config, task["seed"])
            train = known if task["condition"] == "known" else unseen
            del known, unseen
            model = make_model(task["specification"], manifest, task["seed"], config["threads"])
            model.fit(train, rounds=task["rounds"])
            path = run / "models" / (task["key"] + ".joblib")
            path.parent.mkdir(exist_ok=True)
            joblib.dump(model, path)
            np.testing.assert_allclose(model.predict(train.iloc[:32]), joblib.load(path).predict(train.iloc[:32]), rtol=0, atol=1e-10)
            result = dict(status="ok", task=task, training_rows=len(train), rounds=model.rounds_, model_sha256=digest_file(path))
        result["seconds"] = time.perf_counter() - started
        result["training_buildings_sha256"] = digest(sorted(train.building_id.astype(str).unique()))
        result["training_sites"] = sorted(train.site_id.astype(str).unique())
        result["training_usages"] = sorted(train.usage.astype(str).unique())
        result["latest_training_target"] = str(train.timestamp.max())
        if task["phase"] in ("screen", "refine"):
            result["earliest_validation_issue"] = str(valid.issue_time.min())
        write(destination, result)
        return result
    except Exception:
        write(run / "failures" / (task["key"] + ".json"), dict(task=task, error=traceback.format_exc(), updated_at_utc=now()))
        raise


def batch(tasks, run, report, config, phase):
    pending = []
    for task in tasks:
        path = run / "jobs" / (task["key"] + ".json")
        if path.exists():
            receipt = read(path)
            if receipt["task"] != task or receipt["status"] != "ok":
                raise ValueError("Job checkpoint differs")
            if phase == "fit" and digest_file(run / "models" / (task["key"] + ".joblib")) != receipt["model_sha256"]:
                raise ValueError("Final model checkpoint differs")
        else:
            pending.append(task)
    done = len(tasks) - len(pending)
    log(f"{phase}: {done} saved, {len(pending)} remaining")
    with ProcessPoolExecutor(max_workers=config["workers"]) as executor:
        futures = {executor.submit(execute, task): task for task in pending}
        for future in as_completed(futures):
            result = future.result()
            done += 1
            log(f"{phase} {done}/{len(tasks)} {result['task']['key']}: {result['seconds']:.1f}s")
            write(report / "status.json", dict(state="running", phase=phase, complete=done, total=len(tasks), updated_at_utc=now()))


def selection_key(horizon, axis, domain_index):
    return f"h{horizon}__{axis}__d{domain_index:02d}"


def search(run, report, config, manifest):
    groups, screen_tasks = [], []
    for horizon in config["horizons"]:
        for axis, plan in manifest["plan"].items():
            for di, outer in enumerate(plan["domains"]):
                key = selection_key(horizon, axis, di)
                folds = inner_folds(plan, outer, config)
                group = dict(key=key, horizon=horizon, axis=axis, outer=outer, folds=folds)
                groups.append(group)
                for spec in candidates():
                    for fi, (inner, window) in enumerate(folds):
                        screen_tasks.append(dict(key=f"screen__{key}__c{spec['candidate']}__i{fi}", run=str(run), phase="screen",
                                                 horizon=horizon, axis=axis, outer=outer, inner=inner, window=window,
                                                 specification=spec, training_cap=config["screen_rows"], round_cap=config["screen_rounds"]))
    batch(screen_tasks, run, report, config, "screen")
    refine_tasks = []
    for group in groups:
        ranked = []
        for spec in candidates():
            scores = [read(run / "jobs" / f"screen__{group['key']}__c{spec['candidate']}__i{i}.json")["metrics"]["nmae_pct"] for i in range(2)]
            ranked.append((float(np.mean(scores)), spec["candidate"], spec))
        for _, _, spec in sorted(ranked, key=lambda item: item[:2])[:config["retain_candidates"]]:
            for fi, (inner, window) in enumerate(group["folds"]):
                refine_tasks.append(dict(key=f"refine__{group['key']}__c{spec['candidate']}__i{fi}", run=str(run), phase="refine",
                                         horizon=group["horizon"], axis=group["axis"], outer=group["outer"], inner=inner, window=window,
                                         specification=spec, training_cap=config["refine_rows"], round_cap=config["maximum_rounds"]))
    batch(refine_tasks, run, report, config, "refine")
    selections, jobs = {}, []
    for group in groups:
        local = [task for task in refine_tasks if task["horizon"] == group["horizon"] and task["axis"] == group["axis"] and task["outer"] == group["outer"]]
        ranked = []
        for ci in sorted({task["specification"]["candidate"] for task in local}):
            tasks = [t for t in local if t["specification"]["candidate"] == ci]
            receipts = [read(run / "jobs" / (task["key"] + ".json")) for task in tasks]
            ranked.append((float(np.mean([r["metrics"]["nmae_pct"] for r in receipts])), ci,
                           tasks[0]["specification"], max(1, int(np.median([r["rounds"] for r in receipts])))))
        metric, _, spec, rounds = sorted(ranked, key=lambda item: item[:2])[0]
        selections[group["key"]] = dict(horizon=group["horizon"], axis=group["axis"], outer=group["outer"], specification=spec, rounds=rounds, source_cv_nmae_pct=metric)
        for seed in config["final_seeds"]:
            for condition in ("known", "unseen"):
                jobs.append(dict(key=f"fit__{group['key']}__s{seed}__{condition}", run=str(run), phase="fit",
                                 horizon=group["horizon"], axis=group["axis"], outer=group["outer"], condition=condition,
                                 seed=seed, specification=spec, rounds=rounds))
    gate = dict(selections=selections, selection_sha256=digest(selections), jobs=jobs,
                screen_fits=len(screen_tasks), refine_fits=len(refine_tasks), final_fits=len(jobs))
    if (run / "final_protocol.json").exists() and read(run / "final_protocol.json") != gate:
        raise ValueError("Final selections changed")
    write(run / "final_protocol.json", gate)
    write(report / "final_protocol.json", gate)
    return gate


def calibrate(run, report, config, manifest):
    path = report / "runtime_estimate.json"
    if path.exists():
        return read(path)
    timings = []
    for horizon in config["horizons"]:
        pool = load_pool(str(run), horizon)
        plan = manifest["plan"]["site"]
        outer = plan["domains"][0]
        inner, window = inner_folds(plan, outer, config)[0]
        train, valid = source_split(pool, "site", plan, outer, config, inner, window)
        for cap in (config["screen_rows"], config["refine_rows"], config["final_rows"]):
            source = source_split(pool, "site", plan, outer, config) if cap == config["final_rows"] else train
            sample = balanced_exact(source, cap, config["seed"])
            started = time.perf_counter()
            model = make_model(candidates()[0], manifest, config["seed"], config["threads"])
            model.fit(sample, rounds=config["calibration_rounds"])
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            model.predict(valid.iloc[:5000])
            timings.append(dict(horizon=horizon, cap=cap, rows=len(sample), rounds=config["calibration_rounds"],
                                fit_seconds=fit_seconds, inference_seconds=time.perf_counter() - started))
            log(f"Calibration h{horizon}, {len(sample)} rows: {fit_seconds:.1f}s/{config['calibration_rounds']} trees")
    total = 0.
    domain_count = sum(len(plan["domains"]) for plan in manifest["plan"].values())
    for row in timings:
        if row["cap"] == config["screen_rows"]:
            count, rounds = domain_count * len(candidates()) * 2, config["screen_rounds"]
        elif row["cap"] == config["refine_rows"]:
            count, rounds = domain_count * config["retain_candidates"] * 2, config["maximum_rounds"]
        else:
            count, rounds = domain_count * len(config["final_seeds"]) * 2, config["maximum_rounds"]
        total += row["fit_seconds"] * rounds / row["rounds"] * count / config["workers"]
    estimate = dict(timings=timings, estimated_hours=1.25 * total / 3600, reserve_hours=2.5 * total / 3600,
                    caveat="Maximum-round extrapolation from source-only timing; includes 25% overhead. Early stopping can reduce work; CPU, IO and memory pressure can increase it.", created_at_utc=now())
    write(path, estimate)
    pd.DataFrame(timings).to_csv(report / "calibration_timings.csv", index=False)
    return estimate


def evaluate_job(task):
    run = Path(task["run"])
    destination = run / "evaluations" / (task["key"] + ".csv")
    model_path = run / "models" / (task["key"] + ".joblib")
    fitted = read(run / "jobs" / (task["key"] + ".json"))
    if digest_file(model_path) != fitted["model_sha256"]:
        raise ValueError("Final model changed before evaluation")
    if destination.with_suffix(".json").exists():
        receipt = read(destination.with_suffix(".json"))
        if digest_file(destination) != receipt["stats_sha256"] or receipt["model_sha256"] != fitted["model_sha256"]:
            raise ValueError("Evaluation checkpoint changed")
        return task["key"]
    manifest = read(run / "prepared/manifest.json")
    gate = read(run / "final_protocol.json")
    if task not in gate["jobs"]:
        raise ValueError("Unregistered external evaluation")
    test = load_test(str(run), task["horizon"])
    buildings = manifest["plan"][task["axis"]]["targets"][task["outer"]]
    test = test[test.building_id.isin(buildings)].reset_index(drop=True)
    if set(test.building_id) != set(buildings):
        raise ValueError("Incomplete target-building evaluation")
    model = joblib.load(model_path)
    predictions = dict(lightgbm=model.predict(test), persistence_1=test.last1.to_numpy(),
                       persistence_day=test.day_anchor.to_numpy(), persistence_week=test.week_anchor.to_numpy(),
                       persistence_day_week=(test.day_anchor.to_numpy() + test.week_anchor.to_numpy()) / 2)
    stats = []
    for method, prediction in predictions.items():
        frame = statistics(test, prediction)
        frame["method"], frame["lead_hour"] = method, 0
        stats.append(frame)
        if task["horizon"] == 24 and method == "lightgbm":
            for lead, group in test.groupby("lead_hour", observed=True):
                frame = statistics(group, prediction[group.index.to_numpy()])
                frame["method"], frame["lead_hour"] = method, int(lead)
                stats.append(frame)
    stats = pd.concat(stats, ignore_index=True)
    stats["axis"], stats["domain"], stats["horizon"], stats["seed"], stats["condition"] = task["axis"], task["outer"], task["horizon"], task["seed"], task["condition"]
    saved = test[["building_id", "site_id", "timestamp", "issue_time", "lead_hour", "y"]].copy()
    for method, prediction in predictions.items():
        saved[method] = prediction
    prediction_path = run / "predictions" / (task["key"] + ".parquet")
    prediction_path.parent.mkdir(exist_ok=True)
    saved.to_parquet(prediction_path, index=False)
    destination.parent.mkdir(exist_ok=True)
    stats.to_csv(destination, index=False)
    write(destination.with_suffix(".json"), dict(stats_sha256=digest_file(destination), prediction_sha256=digest_file(prediction_path),
                                                model_sha256=fitted["model_sha256"], rows=len(test), buildings=len(buildings)))
    return task["key"]


def evaluate(run, report, config, gate):
    with ProcessPoolExecutor(max_workers=config["workers"]) as executor:
        futures = [executor.submit(evaluate_job, task) for task in gate["jobs"]]
        for i, future in enumerate(as_completed(futures), 1):
            key = future.result()
            log(f"evaluate {i}/{len(futures)} {key}")
            write(report / "status.json", dict(state="running", phase="evaluation", complete=i, total=len(futures), updated_at_utc=now()))
