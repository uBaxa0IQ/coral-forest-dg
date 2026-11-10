"""Resumable source-only search followed by a separately frozen outer phase."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import lru_cache
import gc
import io
import json
import os
from pathlib import Path
import sqlite3
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .common import read, write, digest, digest_file, now
from .design import candidates, backend_parameters, folds, paired_parameters
from .models import ForecastModel
from .data import sample_sites, balanced_sample


def score(frame, prediction):
    y = frame.y.to_numpy(dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(y) != len(prediction) or not len(y) or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("Invalid predictions")
    values = pd.DataFrame(dict(building_id=frame.building_id.to_numpy(), squared=(prediction-y)**2,
                               absolute=np.abs(prediction-y), log_squared=(np.log1p(prediction)-np.log1p(y))**2, y=y))
    grouped = values.groupby("building_id", observed=True, sort=True).mean(numeric_only=True)
    buildings = pd.DataFrame(dict(building_id=grouped.index.astype(str), rmse_kwh=np.sqrt(grouped.squared.to_numpy()),
                                  mae_kwh=grouped.absolute.to_numpy(), rmsle=np.sqrt(grouped.log_squared.to_numpy()),
                                  nrmse=np.sqrt(grouped.squared.to_numpy()) / np.maximum(grouped.y.to_numpy(), 1e-12)))
    return dict(macro_building_rmsle=float(buildings.rmsle.mean()), pooled_rmsle=float(np.sqrt(values.log_squared.mean())),
                pooled_rmse_kwh=float(np.sqrt(values.squared.mean())), pooled_mae_kwh=float(values.absolute.mean()),
                macro_building_nrmse=float(buildings.nrmse.mean()), rows=len(y), buildings=len(buildings)), buildings


@lru_cache(maxsize=40)
def search_part(path):
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def full_training(run_path, outer, start, end, total_cap=None, sample_seed=11):
    run = Path(run_path)
    info = read(run / "prepared/manifest.json")
    parts = []
    for site in info["sites"]:
        if site == outer: continue
        pool = run / f'prepared/final_pool/{site}.parquet'
        f = pd.read_parquet(pool if total_cap is not None and pool.exists() else run / f"prepared/full/{site}_2016.parquet")
        parts.append(f[(f.timestamp >= start) & (f.timestamp < end)])
    return sample_sites(parts, total_cap, sample_seed)


def check_split(train, validation):
    if set(train.site_id) & set(validation.site_id): raise ValueError("Site overlap")
    if set(train.building_id.astype(str)) & set(validation.building_id.astype(str)): raise ValueError("Building overlap")
    if train.timestamp.max() >= validation.issue_time.min(): raise ValueError("Training labels reach validation issue time")
    if validation.site_id.nunique() != 1 or train.site_id.nunique() < 2: raise ValueError("Invalid domain split")


def execute_job(task):
    started = time.perf_counter()
    run = Path(task["run"])
    protocol = read(run / "protocol.json")
    config, info = protocol["config"], read(run / "prepared/manifest.json")
    try:
        if task["phase"] in {'search', 'calibration'}:
            stage = config["search"]["stages"][task["stage"]]
            if task['phase'] == 'calibration':
                parts = [search_part(str(run / f"prepared/calibration/w{task['window']}_train_{site}.parquet"))
                         for site in info['sites'] if site not in {task['outer'], task['inner']}]
                train = sample_sites(parts, task['training_cap'], config['search']['seed'])
                validation = search_part(str(run / f"prepared/calibration/w{task['window']}_validation_{task['inner']}.parquet"))
                validation = balanced_sample(validation, task['validation_cap'], config['search']['seed'])
            else:
                parts = [search_part(str(run / f"prepared/search/s{task['stage']}_w{task['window']}_train_{site}.parquet"))
                         for site in info["sites"] if site not in {task["outer"], task["inner"]}]
                train = pd.concat(parts, ignore_index=True)
                validation = search_part(str(run / f"prepared/search/s{task['stage']}_w{task['window']}_validation_{task['inner']}.parquet"))
                limit = config.get('budget', {}).get('max_search_training_rows')
                if limit is not None and len(train) > limit: raise ValueError('Search training budget exceeded')
            cap = stage["round_cap"]
        else:
            gate = read(run / "final_protocol.json")
            if digest(gate["selections"]) != gate["selection_sha256"] or task not in gate["jobs"]:
                raise ValueError("Outer evaluation requires registered job and frozen selections")
            interval = config["outer_train"]
            limit = config.get('budget', {}).get('max_final_training_rows')
            train = full_training(str(run), task["outer"], interval["start"], interval["end_exclusive"], limit, config['search']['seed'])
            if limit is not None and len(train) > limit: raise ValueError('Final training budget exceeded')
            validation = pd.read_parquet(run / f"prepared/full/{task['outer']}_2017.parquet")
            interval = config["outer_test"]
            validation = validation[(validation.timestamp >= interval["start"]) & (validation.timestamp < interval["end_exclusive"])]
            cap = None
        if task["outer"] in set(train.site_id): raise ValueError("Outer site reached training")
        check_split(train, validation)
        parameters = backend_parameters(task["method"], task["parameters"], cap)
        model = ForecastModel(task["method"], parameters, task["seed"], info["numeric_features"],
                              info["categorical_features"], config["execution"]["threads_per_worker"])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=config["execution"]["threads_per_worker"]), redirect_stdout(io.StringIO()):
            warnings.simplefilter("once")
            model.fit(train)
            fit_seconds = time.perf_counter() - started
            pieces, clipped = [], 0
            chunk = config["execution"]["prediction_chunk_rows"]
            for i in range(0, len(validation), chunk):
                prediction, nclip = model.predict(validation.iloc[i:i+chunk])
                pieces.append(prediction); clipped += nclip
            prediction = np.concatenate(pieces)
        metrics, by_building = score(validation, prediction)
        result = dict(status="ok", task=task, parameters=parameters, metrics=metrics, fit_seconds=fit_seconds,
                      seconds=time.perf_counter()-started, training_rows=len(train), clipped_predictions=clipped,
                      max_train_timestamp=str(train.timestamp.max()), min_validation_issue_time=str(validation.issue_time.min()),
                      prediction_vector_sha256=digest(prediction.tolist()) if len(prediction) < 100000 else __import__('hashlib').sha256(prediction.tobytes()).hexdigest(),
                      warnings=sorted({w.category.__name__ + ": " + str(w.message) for w in caught}))
        if task["phase"] == "final":
            key = task["key"]
            destination = run / "models" / f"{key}.joblib"
            destination.parent.mkdir(exist_ok=True)
            joblib.dump(model, destination)
            saved = validation[["building_id", "timestamp", "y"]].copy()
            saved["prediction"] = prediction
            path = run / "predictions" / f"{key}.parquet"
            path.parent.mkdir(exist_ok=True)
            saved.to_parquet(path, index=False)
            building_path = run / "building_metrics" / f"{key}.csv"
            building_path.parent.mkdir(exist_ok=True)
            by_building.to_csv(building_path, index=False)
            loaded = joblib.load(destination)
            with threadpool_limits(limits=config["execution"]["threads_per_worker"]):
                replay, _ = loaded.predict(validation.iloc[:1024])
            difference = float(np.max(np.abs(replay - prediction[:1024])))
            if difference > 1e-10: raise ValueError("Saved model replay mismatch")
            # Separate direct equations on the saved file, with no use of score().
            check = pd.read_parquet(path)
            log_errors = np.log1p(check.y.to_numpy())-np.log1p(check.prediction.to_numpy())
            residuals = check.y.to_numpy()-check.prediction.to_numpy()
            independent_rmsle = float(np.linalg.norm(log_errors)/np.sqrt(len(check)))
            independent_rmse = float(np.linalg.norm(residuals)/np.sqrt(len(check)))
            codes, names = pd.factorize(check.building_id, sort=True)
            per_building_sums = np.bincount(codes, weights=log_errors**2, minlength=len(names))
            per_building_counts = np.bincount(codes, minlength=len(names))
            independent_macro = float(np.mean(np.sqrt(per_building_sums/per_building_counts)))
            np.testing.assert_allclose(independent_rmsle, metrics["pooled_rmsle"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(independent_rmse, metrics["pooled_rmse_kwh"], rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(independent_macro, metrics["macro_building_rmsle"], rtol=1e-12, atol=1e-12)
            result.update(model_sha256=digest_file(destination), predictions_sha256=digest_file(path),
                          saved_model_probe_rows=min(1024, len(validation)), replay_max_difference=difference,
                          independent_saved_metric_check=True)
        write(run / "job_results" / (task["key"] + ".json"), result)
        return result
    except Exception:
        result = dict(status="failed", task=task, seconds=time.perf_counter()-started, traceback=traceback.format_exc())
        write(run / "job_results" / (task["key"] + ".json"), result)
        return result
    finally:
        gc.collect()


class Coordinator:
    def __init__(self, workspace, run, report, config, info):
        self.workspace, self.run, self.report = Path(workspace), Path(run), Path(report)
        self.config, self.info = config, info
        self.db = sqlite3.connect(self.run / "jobs.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()
        self.started = time.perf_counter()
        self.completed = self.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        self.failed = self.db.execute("SELECT COUNT(*) FROM jobs WHERE json_extract(result,'$.status')='failed'").fetchone()[0]
        self.new_completed = 0

    def status(self, state, **extra):
        body = read(self.report / "execution_plan.json")
        body.update(state=state, updated_at_utc=now(), finished_jobs=self.completed,
                    failed_jobs=self.failed, coordinator_pid=os.getpid())
        body.update(extra)
        write(self.report / "status.json", body)

    def cached(self, key):
        found = self.db.execute("SELECT result FROM jobs WHERE key=?", (key,)).fetchone()
        return json.loads(found[0]) if found else None

    def batch(self, tasks, pool):
        results, futures = {}, {}
        for task in tasks:
            saved = self.cached(task["key"])
            if saved is not None: results[task["key"]] = saved
            else: futures[pool.submit(execute_job, task)] = task
        for future in as_completed(futures):
            task = futures[future]
            result = future.result()
            self.db.execute("INSERT INTO jobs VALUES (?,?)", (task["key"], json.dumps(result)))
            self.db.commit()
            results[task["key"]] = result
            self.completed += 1; self.new_completed += 1
            if result["status"] != "ok": self.failed += 1
            mean = (time.perf_counter()-self.started)/max(self.new_completed, 1)
            self.status("running", phase=task["phase"], current_job=task["key"], approximate_seconds_per_finished_job=mean)
            metric = result.get("metrics", {}).get("macro_building_rmsle")
            print(f"[{now()}] {self.completed:,} finished | {task['key']} | {result['status']} | "
                  f"{result['seconds']:.1f}s | macro RMSLE={metric}", flush=True)
            if result["status"] != "ok": print(result["traceback"], flush=True)
        return results

    def search(self):
        config, sites = self.config, self.info["sites"]
        selections = {}
        with ProcessPoolExecutor(max_workers=config["execution"]["search_workers"]) as pool:
            for outer in sites:
                for method in config["methods"]:
                    choices = candidates(method, config['search']['candidates_per_method'], config['search']['seed'], config['search'].get('space'))
                    active = list(range(len(choices)))
                    context = outer + "__" + method
                    for si, stage in enumerate(config["search"]["stages"]):
                        inner = folds(sites, outer, stage, config["inner_windows"])
                        print(f"SEARCH {context} / {stage['name']}: {len(active)} candidates x {len(inner)} folds", flush=True)
                        tasks = []
                        for candidate in active:
                            for site, window in inner:
                                key = f"search__{context}__s{si}__c{candidate:02d}__{site}__w{window}"
                                tasks.append(dict(key=key, phase="search", run=str(self.run), outer=outer, method=method,
                                                  parameters=choices[candidate], candidate=candidate, stage=si,
                                                  inner=site, window=window, seed=config["search"]["model_seed"]))
                        results = self.batch(tasks, pool)
                        ranking = []
                        for candidate in active:
                            values = [results[t["key"]] for t in tasks if t["candidate"] == candidate]
                            if all(v["status"] == "ok" for v in values):
                                ranking.append((float(np.mean([v["metrics"]["macro_building_rmsle"] for v in values])), candidate))
                        ranking.sort()
                        if not ranking: raise RuntimeError(f"No valid configurations: {context}/{stage['name']}")
                        active = [index for _, index in ranking[:stage["retain"]]]
                        write(self.report / "source_selection" / (context + f"__s{si}.json"),
                              dict(outer=outer, method=method, stage=stage, rankings=ranking, retained=active))
                    best = active[0]
                    selections[context] = dict(outer=outer, method=method, candidate=best, parameters=choices[best],
                                                inner_score=ranking[0][0], inner_folds=len(inner))
        write(self.report / "selection.json", selections)
        return selections

    def final(self, selections):
        jobs = []
        for outer in self.info["sites"]:
            for method in self.config["methods"]:
                parameters = selections[outer + "__" + method]["parameters"]
                variants = [(method, parameters)]
                if method in self.config["paired_controls"]:
                    variants.append((self.config["paired_controls"][method], paired_parameters(method, parameters)))
                for label, p in variants:
                    for seed in self.config["final_seeds"]:
                        key = f"final__{outer}__{label}__{seed}"
                        jobs.append(dict(key=key, phase="final", run=str(self.run), outer=outer,
                                         method=method, label=label, parameters=p, seed=seed))
        gate = dict(selections=selections, selection_sha256=digest(selections), jobs=jobs,
                    explanation="All 72 source selections completed before any 2017 outer score", timestamp_utc=now())
        gate_path = self.run / "final_protocol.json"
        if gate_path.exists():
            previous = read(gate_path)
            if previous["selection_sha256"] != gate["selection_sha256"] or previous["jobs"] != jobs:
                raise RuntimeError("Cannot change an already-opened final protocol")
        else:
            write(gate_path, gate); write(self.report / "final_protocol.json", gate)
        print(f"FINAL: {len(jobs)} fits; training cap={self.config.get('budget', {}).get('max_final_training_rows', 'all')}; 2017 evaluation authorized.", flush=True)
        with ProcessPoolExecutor(max_workers=self.config["execution"]["final_workers"]) as pool:
            results = self.batch(jobs, pool)
        failures = [r for r in results.values() if r["status"] != "ok"]
        if failures: raise RuntimeError(f"{len(failures)} final jobs failed; evidence retained, no baseline replacement")
        self.summarize(list(results.values()))

    def summarize(self, results):
        rows, buildings = [], []
        for result in results:
            t = result["task"]
            rows.append(dict(site_id=t["outer"], method=t["label"], seed=t["seed"], **result["metrics"],
                             fit_seconds=result["fit_seconds"], total_seconds=result["seconds"]))
            frame = pd.read_csv(self.run / "building_metrics" / (t["key"] + ".csv"))
            frame["site_id"], frame["method"], frame["seed"] = t["outer"], t["label"], t["seed"]
            buildings.append(frame)
        rows, buildings = pd.DataFrame(rows), pd.concat(buildings, ignore_index=True)
        rows.to_csv(self.report / "by_site_seed.csv", index=False)
        buildings.to_csv(self.report / "by_building.csv", index=False)
        summaries = []
        for method, g in rows.groupby("method"):
            per_site = g.groupby("site_id").macro_building_rmsle.mean()
            summaries.append(dict(method=method, sites=g.site_id.nunique(), seeds=g.seed.nunique(),
                                  macro_site_building_rmsle=float(per_site.mean()), worst_site_building_rmsle=float(per_site.max()),
                                  macro_building_nrmse=float(g.macro_building_nrmse.mean()), mean_site_rmse_kwh=float(g.pooled_rmse_kwh.mean()),
                                  total_fit_seconds=float(g.fit_seconds.sum())))
        pd.DataFrame(summaries).sort_values("macro_site_building_rmsle").to_csv(self.report / "summary.csv", index=False)
        contrasts = []
        indexed = rows.set_index(["site_id", "method", "seed"])
        for method, control in self.config["paired_controls"].items():
            for site in self.info["sites"]:
                for seed in self.config["final_seeds"]:
                    gain = indexed.loc[(site, control, seed), "macro_building_rmsle"] - indexed.loc[(site, method, seed), "macro_building_rmsle"]
                    contrasts.append(dict(site_id=site, seed=seed, method=method, control=control, rmsle_reduction=float(gain)))
        pd.DataFrame(contrasts).to_csv(self.report / "paired_contrasts.csv", index=False)
        write(self.report / "integrity.json", dict(completed=True, final_jobs=len(results),
                                                   all_saved_prediction_metrics_checked=True, model_probe_replays=len(results),
                                                   selected_contexts=len(self.config["methods"])*len(self.info["sites"]),
                                                   source_trial_failures=self.failed, warning="Seeds and overlapping source folds are not independent sites"))
        self.status("complete", phase="finished", summary_file=str(self.report / "summary.csv"))
        print("COMPLETE. Results:", self.report / "summary.csv", flush=True)
