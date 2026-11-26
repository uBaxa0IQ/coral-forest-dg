"""Bounded leave-site-out comparison; all evaluation rows are paired.

No test outcomes enter fit/early stopping. Observed history of an unseen site
is used at prediction time, as in rolling one-hour deployment.
"""
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from threadpoolctl import threadpool_limits

from ..audit import read_meter
from ..data import seed_for
from ..study.common import digest_file, digest, now, read, write
from ..study.data import balanced_sample
from .features import build_features, transform_target, inverse_target, calendar_features, weather_features


def log(message):
    print(f"[{now()}] {message}", flush=True)


def prepare(workspace, run, report, config):
    manifest_path = run / "prepared/manifest.json"
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest["config_sha256"] != digest(config):
            raise ValueError("Prepared data/config mismatch")
        for item in manifest["files"]:
            if digest_file(run / item["path"]) != item["sha256"]:
                raise ValueError("Prepared sample changed")
        return manifest
    root = workspace / "data/bdg2"
    cohort_path = workspace.parent / "vkr/results/forecast_1h_budget_v2/cohort.csv"
    cohort = pd.read_csv(cohort_path)
    if len(cohort) != 983 or cohort.building_id.nunique() != 983 or cohort.site_id.nunique() != 12:
        raise ValueError("Agreed cohort changed")
    download = read(root / "manifest.json")
    inputs = []
    for item in download["files"]:
        if item["path"] in {"metadata/metadata.csv", "weather/weather.csv", "meters/cleaned/electricity_cleaned.csv"}:
            path = root / item["path"]
            if digest_file(path) != item["sha256"]:
                raise ValueError(f"BDG2 input changed: {path}")
            inputs.append(dict(path=item["path"], sha256=item["sha256"]))
    metadata = pd.read_csv(root / "metadata/metadata.csv").set_index("building_id")
    weather = pd.read_csv(root / "weather/weather.csv", parse_dates=["timestamp"])
    by_site = {site: group.set_index("timestamp").drop(columns="site_id")
               for site, group in weather.groupby("site_id")}
    readings = read_meter(root, "electricity", True)
    calendar = calendar_features(readings.index)
    weather_contexts = {site: (calendar, *weather_features(values, readings.index, calendar))
                        for site, values in by_site.items()}
    report.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(report / "cohort.csv", index=False)
    files, coverage = [], []
    catalog = None
    for site, buildings in cohort.groupby("site_id", sort=True):
        pools = {"train": [], "validation": [], "test": []}
        for building in sorted(buildings.building_id):
            frame, catalog = build_features(readings[building], by_site[site], metadata.loc[building],
                                            config["minimum_history_observations_of_168"], weather_contexts[site])
            frame = frame.loc[frame.eligible].drop(columns="eligible")
            frame["building_id"], frame["site_id"] = building, site
            frame["timestamp"] = frame.index
            frame["issue_time"] = frame.index - pd.Timedelta(hours=1)
            row = dict(building_id=building, site_id=site)
            for role, cap in (("train", config["training_pool_per_building"]),
                              ("validation", config["validation_pool_per_building"]),
                              ("test", config["test_hours_per_building"])):
                subset = frame[(frame.timestamp >= config[role + "_start"]) &
                               (frame.timestamp < config[role + "_end_exclusive"])]
                row[role + "_eligible"] = len(subset)
                rng = np.random.default_rng(seed_for(config["seed"], building, role))
                positions = np.sort(rng.choice(len(subset), min(cap, len(subset)), replace=False))
                sample = subset.iloc[positions].reset_index(drop=True)
                row[role + "_sampled"] = len(sample)
                pools[role].append(sample)
            coverage.append(row)
        for role, pieces in pools.items():
            frame = pd.concat(pieces, ignore_index=True)
            if frame.empty:
                raise ValueError(f"No eligible rows for {site} {role}")
            path = run / f"prepared/{role}_{site}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            files.append(dict(path=path.relative_to(run).as_posix(), rows=len(frame), sha256=digest_file(path)))
        log(f"prepared {site}: {len(buildings)} buildings; paired test sample {len(pools['test'])} building groups")
        write(report / "status.json", dict(state="preparing", current_site=site, updated_at_utc=now()))
    pd.DataFrame(coverage).to_csv(report / "eligibility_by_building.csv", index=False)
    pd.DataFrame([dict(recipe=recipe, position=i, feature=name)
                  for recipe, names in catalog.items() for i, name in enumerate(names)]).to_csv(report / "features.csv", index=False)
    manifest = dict(config_sha256=digest(config), sites=sorted(cohort.site_id.unique()), buildings=len(cohort),
                    cohort_sha256=digest_file(cohort_path), inputs=inputs, feature_sets=catalog, files=files,
                    limitations=config["interpretation"])
    write(manifest_path, manifest)
    write(report / "data_manifest.json", manifest)
    return manifest


def metric_row(frame, prediction):
    y, prediction = frame.y.to_numpy(dtype=float), np.asarray(prediction, dtype=float)
    if len(y) == 0 or y.shape != prediction.shape or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("Invalid predictions")
    error = prediction - y
    mean = float(y.mean())
    mae = float(np.abs(error).mean())
    mse = float(np.mean(error ** 2))
    denom = np.abs(y) + np.abs(prediction)
    smape = np.divide(2 * np.abs(error), denom, out=np.zeros_like(error), where=denom > 0)
    variance = float(np.sum((y - mean) ** 2))
    return dict(rows=len(y), mean_kwh=mean, mae_kwh=mae, rmse_kwh=np.sqrt(mse),
                wape_pct=100 * mae / mean if mean > 0 else None,
                nrmse_pct=100 * np.sqrt(mse) / mean if mean > 0 else None,
                smape_pct=float(100 * smape.mean()),
                rmsle=float(np.sqrt(np.mean((np.log1p(prediction) - np.log1p(y)) ** 2))),
                r2=1 - float(np.sum(error ** 2)) / variance if variance > 0 else None)


def train_model(train, validation, features, recipe, config):
    if set(train.site_id) & set(validation.attrs.get("held_out_sites", [])):
        raise ValueError("Held-out site reached training")
    if train.timestamp.max() >= validation.issue_time.min():
        raise ValueError("Training labels reach validation issue time")
    parameters = config["recipes"][recipe]
    model = LGBMRegressor(objective="regression", random_state=config["seed"], n_jobs=config["threads"],
                          deterministic=True, force_col_wise=True, verbosity=-1, **parameters)
    with threadpool_limits(limits=config["threads"]):
        # The stopping criterion is the recipe's own TRAINING target scale.
        model.fit(train[features], transform_target(train, recipe),
                  eval_set=[(validation[features], transform_target(validation, recipe))],
                  eval_metric="l2", callbacks=[early_stopping(config["early_stopping_rounds"], verbose=False), log_evaluation(0)])
    return model


def run_comparison(workspace, run, report, config, manifest, only_site=None):
    by_building, jobs = [], []
    sites = manifest["sites"]
    selected_sites = [only_site] if only_site is not None else sites
    if any(site not in sites for site in selected_sites):
        raise ValueError("Unknown held-out site")
    for outer in selected_sites:
        sources = [site for site in sites if site != outer]
        train = pd.concat([pd.read_parquet(run / f"prepared/train_{s}.parquet") for s in sources], ignore_index=True)
        validation = pd.concat([pd.read_parquet(run / f"prepared/validation_{s}.parquet") for s in sources], ignore_index=True)
        train = balanced_sample(train, config["max_training_rows"], config["seed"])
        validation = balanced_sample(validation, config["max_validation_rows"], config["seed"])
        test = pd.read_parquet(run / f"prepared/test_{outer}.parquet")
        if outer in set(train.site_id) | set(validation.site_id) or set(train.building_id) & set(test.building_id):
            raise ValueError("Outer site/building reached development data")
        if train.timestamp.max() >= test.issue_time.min() or validation.timestamp.max() >= test.issue_time.min():
            raise ValueError("Development reaches outer forecast issue time")
        for recipe, features in manifest["feature_sets"].items():
            receipt = run / f"jobs/{outer}__{recipe}.json"
            output = run / f"predictions/{outer}__{recipe}.parquet"
            model_path = run / f"models/{outer}__{recipe}.joblib"
            if receipt.exists():
                job = read(receipt)
                if digest_file(model_path) != job["model_sha256"] or digest_file(output) != job["prediction_sha256"]:
                    raise ValueError("Completed model/predictions changed")
                log(f"reuse {outer} {recipe}")
                jobs.append(job)
                continue
            log(f"fit {outer} {recipe}: {len(train):,} train, {len(validation):,} validation, {len(test):,} test rows")
            started = time.perf_counter()
            model = train_model(train, validation, features, recipe, config)
            fit_seconds = time.perf_counter() - started
            with threadpool_limits(limits=config["threads"]):
                prediction = inverse_target(model.predict(test[features]), test, recipe)
            saved = test[["building_id", "site_id", "timestamp", "y", "load_lag_1", "load_lag_24", "load_lag_168"]].copy()
            saved["prediction"] = prediction
            output.parent.mkdir(parents=True, exist_ok=True)
            saved.to_parquet(output, index=False)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
            replay = joblib.load(model_path)
            with threadpool_limits(limits=config["threads"]):
                replay_values = inverse_target(replay.predict(test[features].iloc[:64]), test.iloc[:64], recipe)
            np.testing.assert_allclose(replay_values, prediction[:64], rtol=0, atol=1e-10)
            metrics = metric_row(test, prediction)
            job = dict(recipe=recipe, site_id=outer, train_rows=len(train), validation_rows=len(validation),
                       test_rows=len(test), features=len(features), best_iteration=model.best_iteration_,
                       fit_seconds=fit_seconds, seconds=time.perf_counter() - started, metrics=metrics,
                       training_sites=sources, config_sha256=digest(config),
                       model_sha256=digest_file(model_path), prediction_sha256=digest_file(output))
            write(receipt, job)
            jobs.append(job)
            log(f"done {outer} {recipe}: MAE={metrics['mae_kwh']:.2f} kWh, WAPE={metrics['wape_pct']:.2f}%, {job['seconds']:.1f}s")
            write(report / "status.json", dict(state="running", last_site=outer, last_recipe=recipe,
                                               completed_models=len(jobs), planned_models=2 * len(selected_sites), updated_at_utc=now()))
        # Evaluate the original saved model on EXACTLY the same hours, not its old aggregate.
        legacy_path = workspace / f"runs/forecast_1h_budget_v2/models/final__{outer}__lightgbm__seed11.joblib"
        if not legacy_path.exists():
            matches = list((workspace / "runs/forecast_1h_budget_v2/models").glob(f"*{outer}*lightgbm*"))
            if len(matches) != 1:
                raise ValueError(f"Cannot identify historical LightGBM for {outer}")
            legacy_path = matches[0]
        legacy_output = run / f"predictions/{outer}__historical_no_history.parquet"
        if not legacy_output.exists():
            old_model = joblib.load(legacy_path)
            with threadpool_limits(limits=config["threads"]):
                prediction, _ = old_model.predict(test)
            saved = test[["building_id", "site_id", "timestamp", "y"]].copy()
            saved["prediction"] = prediction
            saved.to_parquet(legacy_output, index=False)
        log(f"paired historical reference ready: {outer}")
    # Rebuild compact reports from immutable prediction files; resume never duplicates rows.
    site_rows = []
    for outer in selected_sites:
        first = None
        for recipe in [*manifest["feature_sets"], "historical_no_history"]:
            saved = pd.read_parquet(run / f"predictions/{outer}__{recipe}.parquet")
            keys = saved[["building_id", "timestamp", "y"]]
            if first is None:
                first = keys
            elif not first.equals(keys):
                raise ValueError("Evaluation hours/targets differ between recipes")
            references = {recipe: saved.prediction.to_numpy()}
            if recipe == "heew76_residual":
                references.update({f"persistence_{lag}": saved[f"load_lag_{lag}"].to_numpy() for lag in (1, 24, 168)})
            for label, values in references.items():
                site_rows.append(dict(recipe=label, site_id=outer, **metric_row(saved, values)))
                saved["_evaluation_prediction"] = values
                for building, subset in saved.groupby("building_id", sort=True, observed=True):
                    by_building.append(dict(recipe=label, site_id=outer, building_id=building,
                                            **metric_row(subset, subset._evaluation_prediction)))
    sites_frame = pd.DataFrame(site_rows)
    buildings_frame = pd.DataFrame(by_building)
    summaries = []
    for recipe, group in sites_frame.groupby("recipe", sort=True):
        buildings = buildings_frame[buildings_frame.recipe == recipe]
        total = int(group.rows.sum())
        mean_y = float(np.average(group.mean_kwh, weights=group.rows))
        mae = float(np.average(group.mae_kwh, weights=group.rows))
        rmse = float(np.sqrt(np.average(group.rmse_kwh ** 2, weights=group.rows)))
        per_site_macro = buildings.groupby("site_id").agg(rmsle=("rmsle", "mean"), nmae=("wape_pct", "mean"))
        summaries.append(dict(recipe=recipe, sites=len(group), buildings=len(buildings), rows=total,
                              mean_kwh=mean_y, mae_kwh=mae, rmse_kwh=rmse, wape_pct=100 * mae / mean_y,
                              smape_pct=float(np.average(group.smape_pct, weights=group.rows)),
                              macro_site_building_rmsle=float(per_site_macro.rmsle.mean()),
                              macro_site_building_nmae_pct=float(per_site_macro.nmae.mean())))
    sites_frame.to_csv(report / "by_site.csv", index=False)
    buildings_frame.to_csv(report / "by_building.csv", index=False)
    pd.DataFrame(summaries).to_csv(report / "summary.csv", index=False)
    pd.DataFrame([{k: v for k, v in job.items() if k not in {"metrics", "training_sites"}} for job in jobs]).to_csv(report / "fits.csv", index=False)
    write(report / "status.json", dict(state="complete", completed_models=len(jobs), sites=len(selected_sites),
                                       evaluation="sampled paired hours, one-step rolling forecast", updated_at_utc=now()))
    log("COMPLETE. Results: " + str(report / "summary.csv"))
    for row in summaries:
        log(f"{row['recipe']}: MAE={row['mae_kwh']:.2f} kWh, WAPE={row['wape_pct']:.2f}%, sMAPE={row['smape_pct']:.2f}%")
    return summaries
