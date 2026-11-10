"""Repeat real-regression evaluation with corrected, source-tuned pipelines.

Historical targets are explicitly reused. No claim of a new blind holdout is made.
All source fits are completed and frozen before target evaluation in this run.
"""
import os
for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import importlib.metadata
import json
import shutil
import sys
import time
import traceback
import warnings

WORKSPACE = Path(__file__).resolve().parents[2]
CODE = WORKSPACE / "code"
sys.path[:0] = [str(CODE), str(CODE / "src")]
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from nir_dg.series_v2.data import source_real, features, frame_hash
from research_versions.robustness_v3.preprocessing import canonical_frame, make_preprocessor
from research_versions.tuned_v4.data import pack
from research_versions.tuned_v4.models import TunedModel, control_parameters

RUN = CODE / "runs/real_regression_v5"
STORE = CODE / "data/real_regression_v5"
RESULTS = WORKSPACE / "nir/results/real_regression_v5"
METHODS = ["rf", "hist_gbdt", "irf", "maxrm", "era", "directional_era", "anchor"]
DATASETS = {"beijing_pm25": dict(k=6, n=19200), "appliances": dict(k=8, n=8000)}
SEEDS = [11, 47]
REPLICAS = [5000, 5001, 5002]


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def matrix_hash(X):
    X = np.ascontiguousarray(X, dtype=np.float64)
    return sha256(str(X.shape).encode() + X.tobytes()).hexdigest()


def runtime_hashes():
    paths = [Path(__file__), *sorted((CODE / "research_versions").rglob("*.py")), *sorted((CODE / "src/nir_dg").rglob("*.py"))]
    return {p.relative_to(WORKSPACE).as_posix(): file_hash(p) for p in paths}


def selection(dataset, method):
    return json.loads((RUN / "selection" / f"{dataset}__{method}.json").read_text(encoding="utf-8"))


def tasks():
    return [(ds, replica, seed, method) for ds in DATASETS for replica in REPLICAS for seed in SEEDS for method in METHODS]


def key(item):
    ds, replica, seed, method = item
    return f"{ds}__r{replica}__s{seed}__{method}"


def batch(function, items, stage, workers):
    started = time.monotonic()
    completed, failures = 0, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, item): item for item in items}
        for future in as_completed(futures):
            item = futures[future]
            try:
                future.result()
                completed += 1
            except Exception:
                failures.append(dict(item=item, error=traceback.format_exc()))
                write(RUN / f"{stage}_failures.json", failures)
            status = dict(stage=stage, completed=completed, failed=len(failures), planned=len(items), elapsed_seconds=round(time.monotonic()-started, 1), updated_at=now())
            write(RUN / "progress.json", status)
            print(json.dumps(status), flush=True)
    if failures:
        raise RuntimeError(f"{stage}: {len(failures)} failures; further stages are blocked")


def prepare():
    for path in [RUN, STORE, RESULTS]:
        path.mkdir(parents=True, exist_ok=True)
    existing = RUN / "source_protocol.json"
    if existing.exists():
        frozen = json.loads(existing.read_text(encoding="utf-8"))
        assert digest(frozen["protocol"]) == frozen["sha256"]
        assert frozen["protocol"]["runtime_hashes"] == runtime_hashes(), "Runtime changed after source freeze"
        return frozen

    backup = RUN / "report_before"
    backup.mkdir(exist_ok=True)
    for name in ["manuscript/experiment.tex", "manuscript/abstract.tex", "manuscript/conclusion.tex", "manuscript/references.tex", "README.md", "report.pdf"]:
        path = WORKSPACE / "nir/report" / name
        dest = backup / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)

    historical = json.loads((CODE / "runs/tuned_v4/source_protocol.json").read_text(encoding="utf-8"))
    metadata = {}
    for ds in DATASETS:
        for method in METHODS:
            src = CODE / "runs/tuned_v4/selection" / f"{ds}__{method}.json"
            dest = RUN / "selection" / src.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(src, dest)
        selected = selection(ds, "rf")
        context = selected["context"]
        frame = source_real(context)
        original = next(c for c in historical["protocol"]["contexts"] if c["context"]["id"] == ds)
        assert frame_hash(frame) == original["frame_hash"], "Development source changed"
        folds = pack(frame, context)
        for fold, expected in zip(folds, original["folds"]):
            assert fold["transformed_train_sha256"] == expected["transformed_train_sha256"]
            assert fold["transformed_validation_sha256"] == expected["transformed_validation_sha256"]
        joblib.dump(folds[0], STORE / f"development_{ds}.joblib", compress=0)
        metadata[ds] = dict(development_context=context, development_matrix_hashes_match_v4=True, final_sources=[])

        for replica in REPLICAS:
            spec = dict(dataset=ds, task="regression", kind="real", imbalance=1., replica=replica, **DATASETS[ds])
            raw = source_real(spec)
            frame = canonical_frame(raw)
            names = features(frame)
            processor = make_preprocessor(frame[names])
            X = processor.fit_transform(frame[names])
            path = STORE / f"source_{ds}_{replica}.parquet"
            frame.to_parquet(path, index=False)
            reread = pd.read_parquet(path)
            assert np.array_equal(X, processor.transform(reread[names])), "Source cache roundtrip mismatch"
            assert np.isfinite(X).all()
            packed = dict(frame=frame, processor=processor, X=X, y=frame["__y"].to_numpy(), env=frame["__env"].to_numpy(), names=names)
            joblib.dump(packed, STORE / f"source_{ds}_{replica}.joblib", compress=0)
            metadata[ds]["final_sources"].append(dict(spec=spec, frame_hash=frame_hash(frame), matrix_hash=matrix_hash(X), rows=len(frame), domains=frame.groupby("__env").size().to_dict(), cache_roundtrip_exact=True))

    body = dict(series="real_regression_v5", created_at=now(), scope="Repeated comparison on previously evaluated Beijing and Appliances targets; not a fresh blind holdout", methods=METHODS, data=metadata, seeds=SEEDS, replicas=REPLICAS, source_parameters="Reuse source-only v4 selection: 24 candidates, screening then four source validation folds and two seeds. Replay all fourteen selected first-fold fits before target evaluation.", final_sizes=DATASETS, controls="Same selected structural parameters, data and seed; mechanism set to zero, or identical object when already disabled. Stored as secondary evidence; no new mechanism significance test.", target_policy="Fixed historical station/month domains. No target-based parameter selection, model substitution or quality-driven retries.", aggregation="Equal mean RMSE over target domains, then model seeds and source resamples. Descriptive comparisons; overlapping real source resamples are not independent datasets.", runtime_hashes=runtime_hashes(), selections={p.name:file_hash(p) for p in sorted((RUN/"selection").glob("*.json"))}, packages={name:importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "cvxpy", "clarabel", "erasplit", "anchorboosting"]}, target_evaluation_started=False)
    result = dict(protocol=body, sha256=digest(body))
    write(existing, result)
    print(json.dumps(dict(stage="prepared", source_protocol_sha256=result["sha256"], method_fits=len(tasks()), source_families=14)), flush=True)
    return result


def replay(item):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ds, method = item
    dest = RUN / "source_replays" / f"{ds}__{method}.json"
    if dest.exists():
        return
    s = selection(ds, method)
    fold = joblib.load(STORE / f"development_{ds}.joblib")
    model = TunedModel(method, "regression", 11, s["parameters"]).fit(fold["X"], fold["y"], fold["env"])
    pred = model.predict(fold["V"])
    original = json.loads((CODE / "runs/tuned_v4/search" / ds / method / f"full_{s['selected']:02d}.json").read_text())
    assert sha256(pred.tobytes()).hexdigest() == original["folds"][0]["prediction_sha256"], "Selected source fit did not reproduce"
    write(dest, dict(dataset=ds, method=method, predictions_bytes_identical=True, at=now()))


def audit_irf(model, X, env):
    checked = dict(trees=0, nodes=0, leaves=0, minimum_leaf_rows=len(X))
    def visit(node, rows, depth):
        if not len(rows) or not np.isfinite(node.value):
            raise RuntimeError("Empty/nonfinite IRF node")
        checked["nodes"] += 1
        assert depth <= model.max_depth
        if node.feature < 0:
            checked["leaves"] += 1
            checked["minimum_leaf_rows"] = min(checked["minimum_leaf_rows"], len(rows))
            assert len(rows) >= model.min_samples_leaf
            return
        assert np.isfinite(node.threshold)
        left = X[rows, node.feature] <= node.threshold
        assert left.sum() >= model.min_samples_leaf and (~left).sum() >= model.min_samples_leaf
        assert set(env[rows[left]]) == set(env[rows]) == set(env[rows[~left]])
        visit(node.left, rows[left], depth+1)
        visit(node.right, rows[~left], depth+1)
    for tree, rows in zip(model.trees_, model.bootstrap_indices_):
        checked["trees"] += 1
        visit(tree, rows, 0)
    return checked


def fit(item):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ds, replica, seed, method = item
    dest = RUN / "fits" / f"{key(item)}.json"
    if dest.exists():
        return
    source = joblib.load(STORE / f"source_{ds}_{replica}.joblib")
    X, y, env = source["X"], source["y"], source["env"]
    params = selection(ds, method)["parameters"]
    started = time.monotonic()
    tuned = TunedModel(method, "regression", seed, params).fit(X, y, env)
    controls = control_parameters(method, params)
    models = {"tuned": tuned}
    if controls is not None:
        models["control"] = tuned if controls == params else TunedModel(method, "regression", seed, controls).fit(X, y, env)
    checks, probes = {}, {}
    for variant, model in models.items():
        probe = model.predict(X[:64])
        assert np.isfinite(probe).all()
        probes[variant] = probe.tolist()
        if method == "irf":
            checks[variant] = audit_irf(model.model_, X, env)
        elif method == "maxrm":
            checks[variant] = dict(certified_trees=len(model.model_.certificates_), certificates=model.model_.certificates_)
    if method in {"irf", "maxrm"}:
        for a, b in zip(models["tuned"].model_.bootstrap_indices_, models["control"].model_.bootstrap_indices_):
            assert np.array_equal(a, b)
    path = RUN / "models" / f"{key(item)}.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump(models, path, compress=3)
    write(dest, dict(item=item, parameters=params, source_variance=float(np.var(y)), source_probe_predictions=probes, model_sha256=file_hash(path), checks=checks, seconds=time.monotonic()-started, completed_at=now(), target_evaluated=False))


def freeze():
    source = json.loads((RUN / "source_protocol.json").read_text())
    assert source["protocol"]["runtime_hashes"] == runtime_hashes()
    fits = {key(item): file_hash(RUN/"fits"/f"{key(item)}.json") for item in tasks()}
    replays = {f"{ds}__{m}":file_hash(RUN/"source_replays"/f"{ds}__{m}.json") for ds in DATASETS for m in METHODS}
    body = dict(source_protocol_sha256=source["sha256"], runtime_hashes=runtime_hashes(), fits=fits, source_replays=replays, tasks=tasks(), frozen_at=now(), known_targets_reused=True)
    path = RUN / "final_protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        assert existing["protocol"]["fits"] == fits and existing["protocol"]["runtime_hashes"] == body["runtime_hashes"]
        return existing
    result = dict(protocol=body, sha256=digest(body))
    write(path, result)
    return result


def targets():
    frozen = json.loads((RUN/"final_protocol.json").read_text())
    assert frozen["protocol"]["runtime_hashes"] == runtime_hashes()
    manifest = {}
    for ds in DATASETS:
        target = canonical_frame(pd.read_parquet(CODE/f"data/series_v2/target_{ds}.parquet"))
        assert target["__row_id"].is_unique and np.isfinite(target["__y"]).all()
        path = STORE / f"target_{ds}.parquet"
        target.to_parquet(path, index=False)
        reread = canonical_frame(pd.read_parquet(path))
        domains = sorted(target["__env"].unique())
        assert len(domains) == (4 if ds == "beijing_pm25" else 2)
        for replica in REPLICAS:
            source = joblib.load(STORE/f"source_{ds}_{replica}.joblib")
            frame, processor, names = source["frame"], source["processor"], source["names"]
            assert set(names) == set(features(target))
            assert not set(frame["__row_id"]) & set(target["__row_id"])
            if ds == "beijing_pm25":
                assert not set(frame["__env"]) & set(target["__env"])
            else:
                assert frame["__time"].max() < target["__time"].min()
            X = processor.transform(target[names])
            assert np.isfinite(X).all() and np.array_equal(X, processor.transform(reread[names]))
            joblib.dump(X, STORE/f"target_matrix_{ds}_{replica}.joblib", compress=0)
            manifest[f"{ds}_{replica}"] = dict(rows=len(target), domains=target.groupby("__env").size().to_dict(), matrix_sha256=matrix_hash(X), target_frame_hash=frame_hash(target), source_target_disjoint=True, cache_roundtrip_exact=True)
    write(RUN/"target_inputs.json", manifest)


def evaluate(item):
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ds, replica, seed, method = item
    dest = RUN / "evaluations" / f"{key(item)}.json"
    if dest.exists():
        return
    frozen = json.loads((RUN/"final_protocol.json").read_text())
    assert frozen["protocol"]["runtime_hashes"] == runtime_hashes()
    receipt_path = RUN/"fits"/f"{key(item)}.json"
    assert file_hash(receipt_path) == frozen["protocol"]["fits"][key(item)]
    receipt = json.loads(receipt_path.read_text())
    model_path = RUN/"models"/f"{key(item)}.joblib"
    assert file_hash(model_path) == receipt["model_sha256"]
    models = joblib.load(model_path)
    X = joblib.load(STORE/f"target_matrix_{ds}_{replica}.joblib")
    target = pd.read_parquet(STORE/f"target_{ds}.parquet")
    source = joblib.load(STORE/f"source_{ds}_{replica}.joblib")
    values = target[["__row_id", "__env", "__y"]].copy()
    metrics, replay_max = [], 0.
    for variant, model in models.items():
        assert np.array_equal(model.predict(source["X"][:64]), receipt["source_probe_predictions"][variant])
        pred = model.predict(X)
        assert np.isfinite(pred).all()
        values[variant] = pred
        for domain in sorted(target["__env"].unique()):
            mask = (target["__env"] == domain).to_numpy()
            y, p = target["__y"].to_numpy()[mask], pred[mask]
            residual = y-p
            mse = float(residual@residual/len(y))
            independent = float(mean_squared_error(y, p))
            assert abs(mse-independent) <= 1e-10*max(1., mse)
            metrics.append(dict(dataset=ds, replica=replica, model_seed=seed, method=method, variant=variant, domain=domain, rows=len(y), mse=mse, rmse=float(np.sqrt(mse)), mae=float(np.abs(residual).mean()), source_variance=receipt["source_variance"], independent_mse_difference=abs(mse-independent)))
        probe = model.predict(X[:256])
        replay_max = max(replay_max, float(np.max(np.abs(probe-pred[:256]))))
    assert replay_max <= 1e-12
    path = RUN/"predictions"/f"{key(item)}.parquet"
    path.parent.mkdir(exist_ok=True)
    values.to_parquet(path, index=False)
    saved = pd.read_parquet(path)
    for variant in models:
        assert np.array_equal(saved[variant].to_numpy(), values[variant].to_numpy())
    write(dest, dict(item=item, status="complete", metrics=metrics, prediction_sha256=file_hash(path), model_reload_probe_max_difference=replay_max, known_target_repeat=True, completed_at=now()))


def summarize():
    rows = []
    for item in tasks():
        rows.extend(json.loads((RUN/"evaluations"/f"{key(item)}.json").read_text())["metrics"])
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS/"target_metrics.csv", index=False)
    per_seed = frame.groupby(["dataset", "method", "variant", "replica", "model_seed"])[["rmse", "mse", "mae"]].mean().reset_index()
    per_seed.to_csv(RESULTS/"per_seed.csv", index=False)
    per_replica = per_seed.groupby(["dataset", "method", "variant", "replica"])[["rmse", "mse", "mae"]].mean().reset_index()
    per_replica.to_csv(RESULTS/"per_source_resample.csv", index=False)
    summary = per_replica.groupby(["dataset", "method", "variant"])[["rmse", "mse", "mae"]].mean().reset_index()
    summary.to_csv(RESULTS/"summary.csv", index=False)
    audit = dict(completed_at=now(), complete_method_jobs=len(tasks()), source_selection_replays=14, target_metric_rows=len(frame), new_blind_holdout=False, corrected_irf_node_audit_passed=True, source_target_disjoint=True, canonical_null_cache_roundtrip_exact=True, all_source_fits_frozen_before_evaluation=True, independent_metric_max_difference=float(frame.independent_mse_difference.max()), interpretation="Known-benchmark repeated real-regression comparison with source-only v4 tuning; no population significance claims", summary_sha256=file_hash(RESULTS/"summary.csv"))
    write(RESULTS/"integrity.json", audit)
    text = ["# Повторное исследование реальной регрессии", "", "Исправленные реализации, подбор параметров только по исходным доменам. Итоговая оценка повторяется на ранее использованных целевых станциях и периодах; новой независимой проверкой не объявляется.", "", "Средний RMSE по целевым доменам, состояниям генератора и исходным подвыборкам:", ""]
    for ds in DATASETS:
        text.append(ds)
        for _, row in summary[(summary.dataset==ds)&(summary.variant=="tuned")].sort_values("rmse").iterrows():
            text.append(f"- {row.method}: {row.rmse:.6f}")
        text.append("")
    (RESULTS/"results_brief.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    write(RUN/"progress.json", dict(stage="complete", completed=len(tasks()), planned=len(tasks()), failed=0, updated_at=now()))
    print(json.dumps(audit), flush=True)


def main():
    workers = int(sys.argv[1]) if len(sys.argv)>1 else 4
    try:
        prepare()
        batch(replay, [(ds,m) for ds in DATASETS for m in METHODS], "source_replay", workers)
        batch(fit, tasks(), "source_fit", workers)
        frozen = freeze()
        print(json.dumps(dict(stage="frozen", sha256=frozen["sha256"])), flush=True)
        targets()
        batch(evaluate, tasks(), "evaluate", workers)
        summarize()
    except Exception:
        write(RUN/"failed.json", dict(at=now(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
