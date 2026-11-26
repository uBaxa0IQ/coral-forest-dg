"""Diagnose transfer failures using completed fits; never train or select models."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
# Use the immutable, backwards-compatible predictor implementation of the raw run.
RUNTIME = ROOT / "runs/baseline_no_scaling_v1/runtime"
sys.path.insert(0, str(RUNTIME / "src"))
import joblib
import numpy as np
import pandas as pd
from vkr_energy.study.common import read, write, digest_file, digest, now

RUNS = ("baseline_source_v1", "baseline_no_scaling_v1")
KEYS = ["run_id", "method", "site_id", "building_id", "seed"]
SUMS = ["n", "sum_y", "sum_abs"]


def emit(message):
    print(f"[{now()}] {message}", flush=True)


def checked_stats(run, task):
    path = run / "evaluations" / (task["key"] + ".csv")
    receipt = read(path.with_suffix(".json"))
    if digest_file(path) != receipt["stats_sha256"]:
        raise ValueError("Evaluation statistics changed: " + str(path))
    return pd.read_csv(path)


def paired_errors(raw, keys):
    """Average absolute errors, not forecasts; preserve paired denominators."""
    grouped = raw.groupby(keys + ["scope"], observed=True)[SUMS].mean().reset_index()
    seen = grouped[grouped.scope == "seen_paired"].drop(columns="scope")
    unseen = grouped[grouped.scope == "unseen_paired"].drop(columns="scope")
    merged = seen.merge(unseen, on=keys, suffixes=("_seen", "_unseen"), validate="one_to_one")
    if len(merged) != len(seen) or len(merged) != len(unseen):
        raise ValueError("Incomplete paired groups")
    for name in ("n", "sum_y"):
        np.testing.assert_allclose(merged[name + "_seen"], merged[name + "_unseen"], rtol=1e-11, atol=1e-7)
    return merged


def derive_gap(frame):
    result = frame.copy()
    for scope in ("seen", "unseen"):
        result["wape_" + scope] = 100 * result["sum_abs_" + scope] / result["sum_y_" + scope].where(result["sum_y_" + scope] > 1e-6)
        result["mae_" + scope] = result["sum_abs_" + scope] / result["n_" + scope]
    result["gap_pp"] = result.wape_unseen - result.wape_seen
    result["mae_gap_kwh"] = result.mae_unseen - result.mae_seen
    result["relative_error_increase_pct"] = 100 * (result.sum_abs_unseen / result.sum_abs_seen.where(result.sum_abs_seen > 1e-12) - 1)
    # Exploratory effect-size flag, deliberately not a significance test.
    result["large_gap"] = (result.gap_pp >= 1) & (result.relative_error_increase_pct >= 25)
    return result


def reduce_pairs(pairs, keys):
    columns = [s + "_" + scope for scope in ("seen", "unseen") for s in SUMS]
    return derive_gap(pairs.groupby(keys, observed=True)[columns].sum().reset_index())


def source_support(pools, outer):
    source = pd.concat([frame for site, frame in pools.items() if site != outer], ignore_index=True)
    return dict(scale_low=float(source.scale.quantile(.01)), scale_high=float(source.scale.quantile(.99)),
                usages=sorted(source.usage.astype(str).unique()))


def regime_labels(frame, support):
    """All causal except target_jump, explicitly a retrospective outcome label."""
    ramp = frame.scaled_load_diff_1.abs()
    temp = frame.airTemperature_origin
    scale = np.where(frame.scale < support["scale_low"], "below_source_p01",
                     np.where(frame.scale > support["scale_high"], "above_source_p99", "source_p01_p99"))
    return {
        "all": np.repeat("all", len(frame)),
        "recent_ramp": np.where(ramp.isna(), "missing", np.where(ramp < .05, "lt_5pct", np.where(ramp < .2, "5_to_20pct", "ge_20pct"))),
        "volatility24": np.where(frame.scaled_load_std_24.isna(), "missing", np.where(frame.scaled_load_std_24 < .1, "lt_10pct", np.where(frame.scaled_load_std_24 < .3, "10_to_30pct", "ge_30pct"))),
        "temperature": np.where(temp.isna(), "missing", np.where(temp < 0, "below_0C", np.where(temp < 15, "0_to_15C", np.where(temp < 25, "15_to_25C", "ge_25C")))),
        "quarter": "Q" + frame.timestamp.dt.quarter.astype(str).to_numpy(),
        "day_type": np.where(frame.timestamp.dt.dayofweek >= 5, "weekend", "weekday"),
        "scale_support": scale,
        "usage_support": np.where(frame.usage.astype(str).isin(support["usages"]), "seen_usage", "unseen_usage"),
        "target_jump_retrospective": np.where((frame.y - frame.last1).abs() / frame.scale >= .2, "ge_20pct", "lt_20pct"),
    }


def regime_stats(frame, prediction, support):
    base = pd.DataFrame(dict(building_id=frame.building_id.astype(str).to_numpy(), n=1,
                             sum_y=frame.y.to_numpy(), sum_abs=np.abs(prediction - frame.y.to_numpy())))
    parts = []
    for family, labels in regime_labels(frame, support).items():
        current = base.copy()
        current["regime"] = labels
        current = current.groupby(["building_id", "regime"], observed=True)[SUMS].sum().reset_index()
        current["family"] = family
        parts.append(current)
    return pd.concat(parts, ignore_index=True)


def inference_job(item):
    task, run_id, sites, supports, cache_hashes, out_dir = item
    run = ROOT / "runs" / run_id
    path = Path(out_dir) / (run_id + "__" + task["key"] + ".csv")
    model_path = run / "models" / (task["key"] + ".joblib")
    expected = read(run / "jobs" / (task["key"] + ".json"))["model_sha256"]
    if digest_file(model_path) != expected:
        raise ValueError("Saved model changed")
    provenance = digest(dict(model=expected, task=task, sites=sites, supports=supports, cache_hashes=cache_hashes))
    if path.exists() and path.with_suffix(".json").exists():
        receipt = read(path.with_suffix(".json"))
        if receipt["provenance"] != provenance or receipt["stats_sha256"] != digest_file(path):
            raise ValueError("Diagnostic checkpoint changed")
        return str(path)
    started = time.perf_counter()
    model = joblib.load(model_path)
    model.threads = 4
    extra = ["building_id", "site_id", "timestamp", "y", "scale", "last1", "scaled_load_diff_1",
             "scaled_load_std_24", "airTemperature_origin", "usage"]
    expected_stats = checked_stats(run, task)
    rows = []
    for site in sites:
        cache = ROOT / "runs/baseline_source_v1/prepared" / f"paired_{site}.parquet"
        if digest_file(cache) != cache_hashes[site]:
            raise ValueError("Paired cache changed")
        frame = pd.read_parquet(cache, columns=list(dict.fromkeys(model.features + extra)))
        prediction = model.predict(frame)
        if len(frame) != len(prediction) or not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError("Invalid replayed forecasts")
        stats = regime_stats(frame, prediction, supports[site])
        scope = "unseen_paired" if site == task["outer"] else "seen_paired"
        reference = expected_stats[(expected_stats.site_id == site) & (expected_stats.scope == scope)].set_index("building_id").sort_index()
        replayed = stats[stats.family == "all"].set_index("building_id").sort_index()
        if not reference.index.equals(replayed.index):
            raise ValueError("Replay buildings differ")
        np.testing.assert_allclose(replayed[SUMS], reference[SUMS], rtol=1e-9, atol=1e-7)
        stats["scope"], stats["site_id"] = scope, site
        rows.append(stats)
    output = pd.concat(rows, ignore_index=True)
    output["run_id"], output["method"], output["seed"], output["outer"] = run_id, task["method"], task["seed"], task["outer"]
    output.to_csv(path, index=False)
    write(path.with_suffix(".json"), dict(provenance=provenance, stats_sha256=digest_file(path), seconds=time.perf_counter() - started))
    return str(path)


def initial_analysis(report):
    all_stats, fingerprint = [], {}
    for run_id in RUNS:
        run = ROOT / "runs" / run_id
        if read(ROOT.parent / "vkr/results" / run_id / "status.json")["state"] != "complete":
            raise ValueError("A completed study is required")
        gate = read(run / "final_protocol.json")
        fingerprint[run_id] = digest_file(run / "final_protocol.json")
        for task in gate["jobs"]:
            stats = checked_stats(run, task)
            fingerprint[run_id + "/" + task["key"]] = digest_file(run / "evaluations" / (task["key"] + ".csv"))
            stats = stats[stats.scope.isin(["seen_paired", "unseen_paired"])].copy()
            stats["run_id"] = run_id
            all_stats.append(stats)
    raw = pd.concat(all_stats, ignore_index=True)
    counts = raw.groupby(KEYS + ["scope"], observed=True).size()
    for scope, expected in (("seen_paired", 11), ("unseen_paired", 1)):
        if not (counts.xs(scope, level="scope") == expected).all():
            raise ValueError("Expected eleven known memberships and one unseen membership per seed")
    pairs = paired_errors(raw, KEYS)
    buildings = derive_gap(pairs.groupby(KEYS[:-1], observed=True).mean(numeric_only=True).reset_index())
    repeat = derive_gap(pairs).groupby(KEYS[:-1], observed=True).large_gap.sum().rename("seeds_with_large_gap")
    buildings = buildings.merge(repeat.reset_index(), on=KEYS[:-1], validate="one_to_one")
    buildings.to_csv(report / "building_transfer.csv", index=False)
    sites_seed = reduce_pairs(pairs, ["run_id", "method", "site_id", "seed"])
    sites_seed.to_csv(report / "sites_per_seed.csv", index=False)
    sites = derive_gap(sites_seed.groupby(["run_id", "method", "site_id"], observed=True).mean(numeric_only=True).reset_index())
    sites.to_csv(report / "site_transfer.csv", index=False)
    pooled = reduce_pairs(buildings, ["run_id", "method"])
    rows = []
    rng = np.random.default_rng(11)
    for (run_id, method), part in buildings.groupby(["run_id", "method"]):
        domain_gap = part.groupby("site_id", observed=True).gap_pp.mean().to_numpy()
        boot = rng.choice(domain_gap, size=(10000, len(domain_gap)), replace=True).mean(axis=1)
        row = pooled[(pooled.run_id == run_id) & (pooled.method == method)].iloc[0].to_dict()
        row.update(buildings=len(part), positive_gap_buildings=int((part.gap_pp > 0).sum()),
                   repeated_large_gap_buildings=int((part.seeds_with_large_gap == 2).sum()),
                   median_building_gap_pp=float(part.gap_pp.median()), p95_building_gap_pp=float(part.gap_pp.quantile(.95)),
                   p99_building_gap_pp=float(part.gap_pp.quantile(.99)),
                   macro_site_building_gap_pp=float(domain_gap.mean()),
                   descriptive_domain_bootstrap_low=float(np.quantile(boot, .025)),
                   descriptive_domain_bootstrap_high=float(np.quantile(boot, .975)))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(report / "transfer_summary.csv", index=False)
    buildings.sort_values("gap_pp", ascending=False).to_csv(report / "ranked_buildings.csv", index=False)
    write(report / "source_statistics_hashes.json", fingerprint)
    return summary


def summarize_regimes(paths, report):
    raw = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    keys = KEYS + ["family", "regime"]
    pairs = paired_errors(raw, keys)
    # Seed errors are averaged before pooling the unique target hours.
    averaged = pairs.groupby([k for k in keys if k != "seed"], observed=True).mean(numeric_only=True).reset_index()
    per_site = reduce_pairs(averaged, ["run_id", "method", "site_id", "family", "regime"])
    counts = averaged.groupby(["run_id", "method", "site_id", "family", "regime"], observed=True).size().rename("buildings")
    per_site = per_site.merge(counts.reset_index(), validate="one_to_one")
    per_site["adequate_slice"] = (per_site.n_seen >= 100) & (per_site.buildings >= 3)
    per_site.to_csv(report / "regimes_by_site.csv", index=False)
    pooled = reduce_pairs(averaged, ["run_id", "method", "family", "regime"])
    pooled.to_csv(report / "regimes_pooled.csv", index=False)
    reduce_pairs(pairs, ["run_id", "method", "site_id", "seed", "family", "regime"]).to_csv(report / "regimes_per_seed.csv", index=False)
    # Each family is a partition of the same hours; families must not be summed together.
    all_rows = pooled[pooled.family == "all"].set_index(["run_id", "method"])
    for (run_id, method, family), part in pooled.groupby(["run_id", "method", "family"]):
        for column in [s + "_" + scope for scope in ("seen", "unseen") for s in SUMS]:
            np.testing.assert_allclose(part[column].sum(), all_rows.loc[(run_id, method), column], rtol=1e-10, atol=1e-6)
    return per_site, pooled


def write_brief(report, summary, regimes, started):
    lines = ["# Диагностика междоменного переноса BDG2", "", "Статус: завершено. Новых обучений и подбора параметров не было.", "",
             "## Общий перенос на одинаковых часах", ""]
    for row in summary.itertuples():
        label = "с недельным масштабированием" if row.run_id == RUNS[0] else "без недельного масштабирования"
        lines.append(f"- {row.method}, {label}: WAPE {row.wape_seen:.3f}% → {row.wape_unseen:.3f}%; разрыв {row.gap_pp:+.3f} п.п.; зданий с повторяющимся крупным разрывом {row.repeated_large_gap_buildings}/{row.buildings}.")
    lines += ["", "Крупный разрыв для разведочного разбора заранее определён как ≥1 п.п. и ≥25% относительного роста ошибки; повторяемость означает выполнение обоих условий на seed 11 и 29. Это порог величины эффекта, не статистическая значимость.", "",
              "## Сильный нормированный LightGBM", ""]
    primary = regimes[(regimes.run_id == RUNS[0]) & (regimes.method == "lightgbm") & (regimes.family != "all") & regimes.adequate_slice]
    for row in primary.sort_values("gap_pp", ascending=False).head(8).itertuples():
        lines.append(f"- {row.site_id}, {row.family}/{row.regime}: {row.wape_seen:.2f}% → {row.wape_unseen:.2f}%; {int(row.n_seen)} часов, {row.buildings} зданий.")
    lines += ["", "## Gator: проверка CatBoost", ""]
    for row in regimes[(regimes.method == "catboost") & (regimes.family == "all")].itertuples():
        lines.append(f"- {row.run_id}: {row.wape_seen:.3f}% → {row.wape_unseen:.3f}%, разрыв {row.gap_pp:+.3f} п.п.")
    lines += ["", "## Интерпретация и ограничения", "",
              "Основной объект поиска проблемы — нормированный LightGBM. Сбой ослабленного варианта CatBoost сам по себе не обосновывает новый метод, если доступное нормирование его устраняет.",
              "Знакомый случай усредняет ошибки 11 моделей, содержащих площадку в обучении; неизвестный — ошибки модели, исключившей её. Обе оценки относятся к одним часам 2017 года. Меняются также состав исходных площадок и выбранные настройки, поэтому разрыв не изолирует единственную причину.",
              "Разбор разведочный: эти площадки уже изучались, режимов много, интервалы из 12 доменов описательные. Два seed проверяют повторяемость, но не дают независимых доменных репликаций. Максимальный найденный срез не является подтверждённым эффектом.",
              "Пороги поддержки рассчитаны только по исходным площадкам 2016 года: p01/p99 недельного масштаба и наличие категории назначения. Это проверка диапазонов, а не доказательство причинного механизма. target_jump_retrospective использует фактическую цель исключительно для описания ошибок и не может использоваться для выбора прогноза.",
              "Отношения нагрузки и log_scale168 сохранены в варианте без недельного масштабирования. Семейства режимов перекрываются; их ошибки нельзя складывать.", "",
              "[По зданиям](building_transfer.csv) · [По площадкам и seed](sites_per_seed.csv) · [Режимы](regimes_by_site.csv) · [Режимы по seed](regimes_per_seed.csv) · [Покрытие исходных диапазонов](support_coverage.csv)", "",
              f"Время расчёта: {(time.perf_counter() - started) / 60:.1f} мин. Завершено UTC: {now()}."]
    (report / "results_brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="dg_diagnostics_v1")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum() or args.workers not in (1, 2):
        raise ValueError("Invalid run ID / worker count")
    started = time.perf_counter()
    local = ROOT / "runs" / args.run_id
    report = ROOT.parent / "vkr/results" / args.run_id
    local.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RUNTIME / "tools"))
    from run_history_recipes import run_lock
    with run_lock(local / "coordinator.lock"):
        try:
            manifest = read(ROOT / "runs/baseline_source_v1/prepared/manifest.json")
            cache = ROOT / "runs/baseline_source_v1/prepared"
            source_snapshot = read(ROOT / "runs/baseline_no_scaling_v1/snapshot_manifest.json")
            for name, expected in source_snapshot["runtime_hashes"].items():
                if digest_file(RUNTIME / name) != expected:
                    raise ValueError("Frozen predictor source changed")
            for package, version in source_snapshot["packages"].items():
                if importlib.metadata.version(package) != version:
                    raise ValueError("Predictor dependency changed")
            protocol = dict(run_id=args.run_id, script_sha256=digest_file(__file__), predictor_snapshot=source_snapshot,
                            prepared_manifest_sha256=digest_file(cache / "manifest.json"),
                            source_runs=list(RUNS), model_fits=0, paired_hours=manifest["paired_rows"],
                            primary="normalized LightGBM, both seeds, all 12 sites", secondary="CatBoost Gator, both normalizations and seeds",
                            exploratory_large_gap=dict(absolute_pp=1, relative_pct=25, repeated_seeds=2),
                            source_support_quantiles=[.01, .99], minimum_slice_hours=100, minimum_slice_buildings=3,
                            interpretation="Exploratory diagnosis on previously inspected sites. No method selection or test-driven tuning.")
            if (report / "protocol.json").exists() and read(report / "protocol.json") != protocol:
                raise ValueError("Diagnostic protocol changed; use a new run ID")
            write(report / "protocol.json", protocol)
            shutil.copyfile(__file__, local / "diagnostic_snapshot.py")
            write(report / "status.json", dict(state="running", phase="saved_statistics", updated_at_utc=now()))
            emit("Reading saved paired statistics for all methods and both conditions; zero fits.")
            summary = initial_analysis(report)
            pools = {}
            hashes = {Path(f["path"]).stem.removeprefix("paired_"): f["sha256"] for f in manifest["files"] if "/paired_" in f["path"]}
            expected_files = {f["path"]: f["sha256"] for f in manifest["files"]}
            for site in manifest["sites"]:
                path = cache / f"pool_{site}.parquet"
                if digest_file(path) != expected_files[f"prepared/pool_{site}.parquet"]:
                    raise ValueError("Source pool changed")
                pools[site] = pd.read_parquet(path, columns=["scale", "usage"])
            supports = {site: source_support(pools, site) for site in manifest["sites"]}
            write(report / "source_support.json", supports)
            coverage = []
            for site in manifest["sites"]:
                path = cache / f"paired_{site}.parquet"
                if digest_file(path) != hashes[site]:
                    raise ValueError("Paired data changed")
                frame = pd.read_parquet(path, columns=["scale", "usage"])
                coverage.append(dict(site_id=site, rows=len(frame), below_source_scale_pct=100 * (frame.scale < supports[site]["scale_low"]).mean(),
                                     above_source_scale_pct=100 * (frame.scale > supports[site]["scale_high"]).mean(),
                                     unseen_usage_pct=100 * (~frame.usage.astype(str).isin(supports[site]["usages"])).mean()))
            pd.DataFrame(coverage).to_csv(report / "support_coverage.csv", index=False)
            jobs = []
            folder = local / "jobs"
            folder.mkdir(exist_ok=True)
            for run_id in RUNS:
                for task in read(ROOT / "runs" / run_id / "final_protocol.json")["jobs"]:
                    if task["method"] == "lightgbm" and run_id == RUNS[0]:
                        sites = manifest["sites"]
                    elif task["method"] == "catboost":
                        sites = ["Gator"]
                    else:
                        continue
                    jobs.append((task, run_id, sites, {s: supports[s] for s in sites}, {s: hashes[s] for s in sites}, str(folder)))
            emit(f"Replaying {len(jobs)} saved models for regime comparison; {args.workers} workers. No training.")
            paths = []
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = {pool.submit(inference_job, item): item for item in jobs}
                for i, future in enumerate(as_completed(pending), 1):
                    paths.append(future.result())
                    emit(f"Replay {i}/{len(jobs)}: {Path(paths[-1]).stem}")
                    write(report / "status.json", dict(state="running", phase="prediction_replay", complete=i, total=len(jobs), updated_at_utc=now()))
            regimes, pooled = summarize_regimes(paths, report)
            write_brief(report, summary, regimes, started)
            write(report / "integrity.json", dict(complete=True, model_fits=0, replay_jobs=len(paths),
                                                  all_replays_match_original_building_errors=True,
                                                  regime_partitions_match_total_errors=True, completed_at_utc=now()))
            write(report / "status.json", dict(state="complete", phase="report", replay_jobs=len(paths),
                                               elapsed_minutes=(time.perf_counter() - started) / 60, updated_at_utc=now()))
            emit(f"COMPLETE: {report / 'results_brief.md'}")
        except BaseException:
            write(report / "status.json", dict(state="failed_or_interrupted", error=traceback.format_exc(), updated_at_utc=now()))
            raise


if __name__ == "__main__":
    main()
