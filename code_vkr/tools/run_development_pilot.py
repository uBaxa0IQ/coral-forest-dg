"""Small fixed-config leave-site-out comparison, NOT a final forecasting study."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from vkr_energy.data import prepare_panel, preprocessing, validate_site_split
from vkr_energy.methods import make_method
from vkr_energy.metrics import regression_metrics


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/development_pilot.json")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "vkr/results/bdg2_pilot")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = args.output
    run = ROOT / "runs" / report.name
    if (report / "development_protocol.json").exists():
        raise RuntimeError("Existing pilot output: choose another --output rather than silently overwriting evidence")
    frame, sites, buildings = prepare_panel(ROOT / "data/bdg2", ROOT.parent / "vkr/results/bdg2_survey/building_quality.csv", config)
    run.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(run / "panel.parquet", index=False)
    runtime = {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p)
               for p in sorted((ROOT / "src/vkr_energy").rglob("*.py"))}
    runtime["tools/run_development_pilot.py"] = digest(Path(__file__))
    protocol = dict(config=config, config_sha256=digest(args.config), sites=sites, buildings=buildings,
                    rows=len(frame), panel_sha256=digest(run / "panel.parquet"), runtime_sha256=runtime,
                    packages={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "erasplit", "anchorboosting", "pyarrow"]},
                    python=platform.python_version(), timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    bdg2_commit=json.loads((ROOT / "data/bdg2/manifest.json").read_text())["commit"],
                    interpretation="Engineering development comparison with observed same-hour weather; no hyperparameter search, no future horizon, no blind confirmatory target.")
    write(report / "development_protocol.json", protocol)  # before any model fit
    site_results, building_results, checks, warning_log = [], [], [], []
    features = config["numeric_features"] + config["categorical_features"]
    for site in sites:
        train, validation = frame[frame.site_id != site], frame[frame.site_id == site]
        validate_site_split(train, validation)
        processor = preprocessing(config)
        X = processor.fit_transform(train[features])
        V = processor.transform(validation[features])
        if not np.isfinite(X).all() or not np.isfinite(V).all():
            raise ValueError("Preprocessor returned nonfinite features")
        for seed in config["model_seeds"]:
            for name, parameters in config["methods"].items():
                key = f"{site}__{name}__{seed}"
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                    warnings.simplefilter("once")
                    model = make_method(name, seed, parameters).fit(X, np.log1p(train.y.to_numpy()), train.site_id.to_numpy())
                    log_prediction = model.predict(V)
                prediction = np.expm1(np.maximum(log_prediction, 0.))
                elapsed = time.perf_counter() - started
                if not np.isfinite(prediction).all():
                    raise FloatingPointError(key)
                print(key, "rmsle", regression_metrics(validation.y, prediction)["rmsle"], "seconds", round(elapsed, 2), flush=True)
                saved = validation[["row_id", "building_id", "site_id", "y"]].copy()
                saved["prediction"] = prediction
                path = run / "predictions" / (key + ".parquet")
                path.parent.mkdir(exist_ok=True)
                saved.to_parquet(path, index=False)
                model_path = run / "models" / (key + ".joblib")
                model_path.parent.mkdir(exist_ok=True)
                joblib.dump((processor, model), model_path)
                # Independent saved-model loading and complete validation replay.
                replay_processor, replay_model = joblib.load(model_path)
                with threadpool_limits(limits=1):
                    replay = np.expm1(np.maximum(replay_model.predict(replay_processor.transform(validation[features])), 0.))
                difference = float(np.max(np.abs(replay - prediction)))
                if difference > 1e-10:
                    raise AssertionError((key, difference))
                metric = regression_metrics(saved.y.to_numpy(), saved.prediction.to_numpy())
                row = dict(site_id=site, method=name, seed=seed, training_rows=len(train), validation_rows=len(validation),
                           fit_predict_seconds=elapsed, clipped_predictions=int(np.sum(log_prediction < 0)), **metric)
                site_results.append(row)
                for building, group in saved.groupby("building_id"):
                    building_results.append(dict(site_id=site, building_id=building, method=name, seed=seed,
                                                 **regression_metrics(group.y.to_numpy(), group.prediction.to_numpy())))
                checks.append(dict(job=key, max_prediction_replay_difference=difference,
                                   prediction_sha256=digest(path), model_sha256=digest(model_path)))
                warning_log.extend(dict(job=key, category=w.category.__name__, message=str(w.message)) for w in caught)
                pd.DataFrame(site_results).to_csv(report / "by_site.csv", index=False)
    pd.DataFrame(building_results).to_csv(report / "by_building.csv", index=False)
    result = pd.DataFrame(site_results)
    summaries = []
    for method, group in result.groupby("method"):
        building = pd.DataFrame(building_results).query("method == @method")
        summaries.append(dict(method=method, sites=group.site_id.nunique(), fits=len(group),
                              macro_site_rmsle=float(group.rmsle.mean()), worst_site_rmsle=float(group.rmsle.max()),
                              macro_building_nrmse=float(building.nrmse_by_observed_mean.mean()),
                              mean_site_rmse_kwh=float(group.rmse_kwh.mean()), total_fit_predict_seconds=float(group.fit_predict_seconds.sum())))
    pd.DataFrame(summaries).sort_values("macro_site_rmsle").to_csv(report / "summary.csv", index=False)
    write(report / "integrity.json", dict(jobs=len(checks), expected_jobs=len(sites) * len(config["model_seeds"]) * len(config["methods"]),
                                          completed=True, saved_model_replays=checks, warnings=warning_log,
                                          protocol_sha256=digest(report / "development_protocol.json")))
    print("Completed", len(checks), "jobs", flush=True)


if __name__ == "__main__":
    main()
