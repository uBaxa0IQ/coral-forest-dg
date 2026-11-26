"""Exploratory fixed-origin UNICON comparison, with resumable model jobs."""
import argparse
import importlib.metadata
import msvcrt
import os
from pathlib import Path
import sys
import traceback

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


METHODS = ("lightgbm", "catboost")
EVENT = pd.Timestamp("2020-03-31")
ANALOG = EVENT - pd.Timedelta(days=364)
EXCLUDED_DAYS = pd.to_datetime(["2019-04-07", "2020-04-05"])
SEED = 11
THREADS = 4
FOLDS = ("2018-07-01", "2018-11-01")
PHASES = {"pre": (-22, -15), "first_day": (0, 1), "first_week": (0, 7),
          "later": (14, 61)}


def features(panel, metadata):
    frames = []
    for meter, series in panel.items():
        values = series.to_numpy(dtype=float)
        valid = np.isfinite(values) & (values >= 0)
        windows = sliding_window_view(values, 192)
        valid_windows = sliding_window_view(valid, 192).all(axis=1)
        issues = panel.index[168:len(panel) - 23]
        keep = (issues.hour == 0) & valid_windows
        issues, windows = issues[keep], windows[keep]
        if not len(issues):
            continue
        history = windows[:, :168].reshape(-1, 7, 24)
        leads = np.arange(24)
        date = issues.repeat(24)
        lead = np.tile(leads, len(issues))
        aligned = history.transpose(0, 2, 1).reshape(-1, 7)
        row = pd.DataFrame({
            "meter": meter, "issue": date, "lead": lead,
            "y": windows[:, 168:].reshape(-1),
            "scale": np.repeat(history.mean(axis=(1, 2)), 24),
            "last1": aligned[:, -1], "last168": aligned[:, 0],
            "sunday": history[np.arange(len(issues)), 6 - issues.dayofweek].reshape(-1),
            "profile": np.median(aligned, axis=1),
            "profile_mean": aligned.mean(axis=1), "profile_std": aligned.std(axis=1),
            "prior24_mean": np.repeat(history[:, -1, :].mean(axis=1), 24),
            "prior24_std": np.repeat(history[:, -1, :].std(axis=1), 24),
            "week_std": np.repeat(history.reshape(-1, 168).std(axis=1), 24),
            "recent": np.repeat(history[:, -1, -1], 24),
            "usage": metadata.loc[meter, "category"], "campus": metadata.loc[meter, "campus_id"],
        })
        for day in range(7):
            row[f"aligned_{day + 1}"] = aligned[:, 6 - day]
        row["hour_sin"] = np.sin(2 * np.pi * lead / 24)
        row["hour_cos"] = np.cos(2 * np.pi * lead / 24)
        row["dow_sin"] = np.sin(2 * np.pi * date.dayofweek / 7)
        row["dow_cos"] = np.cos(2 * np.pi * date.dayofweek / 7)
        row["weekend"] = date.dayofweek >= 5
        row["year_sin"] = np.sin(2 * np.pi * date.dayofyear / 365.25)
        row["year_cos"] = np.cos(2 * np.pi * date.dayofyear / 365.25)
        frames.append(row)
    return pd.concat(frames, ignore_index=True)


LOAD_COLUMNS = ["last1", "last168", "profile", "profile_mean", "profile_std",
                "prior24_mean", "prior24_std", "week_std", "recent",
                *[f"aligned_{day}" for day in range(1, 8)]]
MODEL_COLUMNS = ["scaled_" + name for name in LOAD_COLUMNS] + [
    "log_scale", "lead", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "weekend", "year_sin", "year_cos", "usage"]


def normalize(frame, floor):
    out = frame.copy()
    out["scale"] = frame.scale.clip(lower=floor)
    out["log_scale"] = np.log1p(out.scale)
    for name in LOAD_COLUMNS:
        out["scaled_" + name] = (frame[name] / out.scale).astype(np.float32)
    return out


def take_window(frame, start, end):
    return frame[frame.issue.ge(start) & frame.issue.lt(end)]


def training_window(frame, origin):
    end = origin - pd.Timedelta(days=22)
    return take_window(frame, end - pd.Timedelta(days=364), end)


def balance(frame, n, salt, digest):
    days = frame[["meter", "issue"]].drop_duplicates().copy()
    days["rank"] = [digest([salt, m, t.isoformat()]) for m, t in days.itertuples(index=False)]
    selected = days.sort_values("rank").groupby("meter", sort=False).head(n)
    if not selected.groupby("meter").size().eq(n).all() or selected.meter.nunique() != frame.meter.nunique():
        raise ValueError("Incomplete training quota")
    return frame.merge(selected[["meter", "issue"]], on=["meter", "issue"], validate="many_to_one")


def design(workspace):
    data = workspace / "data/unicon_shift"
    panel = pd.read_parquet(data / "UNICON-1H.parquet").loc[:"2020-05-31 23:00:00"]
    expected = pd.date_range("2018-01-01", periods=len(panel), freq="h")
    if not panel.index.equals(expected) or panel.index[-1] != pd.Timestamp("2020-05-31 23:00"):
        raise ValueError("UNICON clock or coverage changed")
    metadata = pd.read_csv(data / "building_meta.csv", dtype={"id": str}).set_index("id")
    if not metadata.index.is_unique or set(panel.columns) != set(metadata.index):
        raise ValueError("UNICON series/metadata IDs differ")
    frame = features(panel, metadata)
    frame = frame[~frame.issue.isin(EXCLUDED_DAYS)]
    cohort = []
    for origin in (ANALOG, EVENT):
        training = training_window(frame, origin)
        counts = training.groupby("meter").issue.nunique()
        day = frame.loc[frame.issue.eq(origin), "meter"].unique()
        cohort.append(set(counts[counts >= 96].index).intersection(day))
    meters = cohort[0] & cohort[1]
    if len(meters) < 20:
        raise ValueError(f"Insufficient comparable meters: {len(meters)}")
    frame = frame[frame.meter.isin(meters)]

    source = {}
    for idx, date in enumerate(map(pd.Timestamp, FOLDS), 1):
        train = take_window(frame, pd.Timestamp("2018-01-01"), date - pd.Timedelta(days=7))
        valid = take_window(frame, date, date + pd.Timedelta(days=28))
        cv_meters = set(train.groupby("meter").issue.nunique().loc[lambda s: s >= 72].index)
        cv_meters &= set(valid.groupby("meter").issue.nunique().loc[lambda s: s >= 14].index)
        if len(cv_meters) < 15:
            raise ValueError(f"Insufficient meters in CV fold {idx}: {len(cv_meters)}")
        source[idx] = (train[train.meter.isin(cv_meters)], valid[valid.meter.isin(cv_meters)])

    left = take_window(frame, ANALOG - pd.Timedelta(days=22), ANALOG + pd.Timedelta(days=61)).copy()
    right = take_window(frame, EVENT - pd.Timedelta(days=22), EVENT + pd.Timedelta(days=61)).copy()
    for subset, origin in [(left, ANALOG), (right, EVENT)]:
        subset["day"] = (subset.issue - origin).dt.days
    common = left[["meter", "day", "lead"]].merge(right[["meter", "day", "lead"]],
                                                 validate="one_to_one")
    left = left.merge(common, validate="one_to_one")
    right = right.merge(common, validate="one_to_one")
    for phase, (start, end) in PHASES.items():
        if not left.day.between(start, end - 1).any():
            raise ValueError(f"No matched evaluation keys in {phase}")
    return source, training_window(frame, ANALOG), training_window(frame, EVENT), left, right, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run-id", default="unicon_shift_v1")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        parser.error("Invalid run ID")
    workspace = args.workspace.resolve()
    sys.path.insert(0, str(workspace / "src"))
    from vkr_energy.baselines.models import Bundle, candidates
    from vkr_energy.study.common import digest, digest_file, now, read, write

    data = workspace / "data/unicon_shift"
    paths = [Path(__file__), workspace / "uv.lock", workspace / "pyproject.toml",
             workspace.parent / "vkr/unicon_shift_protocol.md",
             workspace / "src/vkr_energy/baselines/models.py",
             workspace / "src/vkr_energy/baselines/features.py",
             workspace / "src/vkr_energy/history/features.py",
             workspace / "src/vkr_energy/study/common.py",
             data / "UNICON-1H.parquet", data / "building_meta.csv"]
    specs = {method: [dict(p, rounds=min(p["rounds"], 500)) for p in candidates(method)
                      if p["candidate"] in (0, 3, 4, 7, 8, 9)] for method in METHODS}
    fingerprints = {
        "hashes": {p.resolve().relative_to(workspace.parent).as_posix(): digest_file(p)
                   for p in paths}, "candidates": specs,
        "packages": {p: importlib.metadata.version(p) for p in
                     ["lightgbm", "catboost", "pandas", "numpy", "pyarrow", "scikit-learn"]},
        "phases": PHASES, "seed": SEED,
    }
    if fingerprints["hashes"]["code_vkr/data/unicon_shift/UNICON-1H.parquet"] != (
            "81d8c0286bbc9930d8f5e4f85035f1df1beae127705347cdcf70a450b834b3bb"):
        raise ValueError("Unexpected UNICON parquet version")
    # Canonicalize tuples before comparing persisted JSON on resume.
    fingerprints["phases"] = {k: list(v) for k, v in PHASES.items()}
    if args.preflight:
        folds, a, _, x, _, _ = design(workspace)
        print(f"Preflight passed: {a.meter.nunique()} meters, {x.campus.nunique()} campuses, "
              f"{len(x)} matched hours per year; CV meters "
              f"{[t.meter.nunique() for t, _ in folds.values()]}", flush=True)
        return

    run = workspace / "runs" / args.run_id
    report = workspace.parent / "vkr/results" / args.run_id
    for directory in (run / "jobs", run / "models", run / "predictions", report):
        directory.mkdir(parents=True, exist_ok=True)

    def status(state, **details):
        write(report / "status.json", dict(state=state, updated_at_utc=now(), pid=os.getpid(), **details))

    with (run / "coordinator.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            frozen = run / "frozen.json"
            if frozen.exists() and read(frozen) != fingerprints:
                raise ValueError("Frozen inputs, dependencies or code changed")
            write(frozen, fingerprints)
            write(report / "protocol_snapshot.json", fingerprints)
            status("running", phase="preflight", completed=0, total=30)
            print(f"{args.run_id}: checking joined inputs and matched dates", flush=True)
            folds, prior, current, analog, event, full = design(workspace)
            write(report / "preflight.json", dict(
                meters=sorted(prior.meter.unique()), campuses=sorted(event.campus.unique()),
                matched_hours=len(event), phases={k: int(event.day.between(a, b - 1).sum())
                                                  for k, (a, b) in PHASES.items()}))
            finished = 0

            def fit_job(name, method, specification, train, valid=None, rounds=None):
                nonlocal finished
                checkpoint, model_path = run / "jobs" / f"{name}.json", run / "models" / f"{name}.joblib"
                status("running", phase=name, completed=finished, total=30)
                if checkpoint.exists():
                    record = read(checkpoint)
                else:
                    model = Bundle(method, specification, MODEL_COLUMNS, SEED, THREADS)
                    model.fit(train, validation=valid, fixed_rounds=rounds)
                    record = {"rounds": model.rounds_}
                    if valid is None:
                        joblib.dump(model, model_path)
                        replay = joblib.load(model_path)
                        np.testing.assert_array_equal(model.predict(train.iloc[:32]), replay.predict(train.iloc[:32]))
                        record["model_sha256"] = digest_file(model_path)
                    else:
                        loss = np.abs(valid.y.to_numpy() - model.predict(valid))
                        record["score"] = float(pd.Series(loss / valid.scale.to_numpy()).groupby(
                            valid.meter.to_numpy()).mean().mean())
                    write(checkpoint, record)
                if valid is None and digest_file(model_path) != record["model_sha256"]:
                    raise ValueError(f"Model checkpoint changed: {name}")
                finished += 1
                print(f"{finished}/30 {name}", flush=True)
                return record if valid is not None else joblib.load(model_path)

            def scale_floor(train):
                scales = train.drop_duplicates(["meter", "issue"]).scale
                return max(1e-4, float(scales.quantile(.05)))

            results = {method: {p["candidate"]: [] for p in specs[method]} for method in METHODS}
            for idx, (train, valid) in folds.items():
                train = balance(train, 72, f"cv{idx}", digest)
                floor = scale_floor(train)
                train, valid = normalize(train, floor), normalize(valid, floor)
                for method in METHODS:
                    for p in specs[method]:
                        name = f"cv_{idx}_{method}_{p['candidate']}"
                        results[method][p["candidate"]].append(fit_job(name, method, p, train, valid))

            selections = {}
            for method in METHODS:
                scores = results[method]
                best = min(scores, key=lambda k: (np.mean([r["score"] for r in scores[k]]), k))
                p = next(p for p in specs[method] if p["candidate"] == best)
                selections[method] = dict(spec=p, rounds=max(1, int(np.median([r["rounds"] for r in scores[best]]))),
                                          cv_mean=float(np.mean([r["score"] for r in scores[best]])))
            write(report / "source_selection.json", selections)

            train_a = balance(prior, 96, "final", digest)
            train_b = balance(current, 96, "final", digest)
            # Each observed closure day replaces one source day of the same meter.
            early = take_window(full, EVENT, EVENT + pd.Timedelta(days=13))
            early_counts = early.groupby("meter").issue.nunique()
            dated = train_b[["meter", "issue"]].drop_duplicates().sort_values(["meter", "issue"])
            drop = dated[dated.groupby("meter").cumcount().lt(dated.meter.map(early_counts).fillna(0))]
            warm_train = pd.concat([train_b.merge(drop.assign(drop_day=True), how="left")
                                    .loc[lambda p: p.drop_day.isna()].drop(columns="drop_day"), early])
            if not warm_train.groupby("meter").size().eq(96 * 24).all() or len(warm_train) != len(train_b):
                raise ValueError("Warm-control training budget differs")
            fixed_scale = train_a.groupby("meter").y.mean()
            metrics = []
            totals = []

            def evaluate(label, name, target, forecast):
                if len(forecast) != len(target) or not np.isfinite(forecast).all():
                    raise ValueError(f"Invalid forecast: {label}/{name}")
                saved = target[["meter", "campus", "issue", "day", "lead", "y"]].copy()
                saved["prediction"] = forecast
                saved["error"] = saved.prediction - saved.y
                saved.to_parquet(run / "predictions" / f"{label}_{name}.parquet", index=False)
                for phase, (start, end) in PHASES.items():
                    part = saved[saved.day.between(start, end - 1)]
                    if part.empty:
                        continue
                    grouped = part.assign(abs_error=part.error.abs()).groupby("meter").agg(
                        n=("y", "size"), y=("y", "sum"), ae=("abs_error", "sum"), bias=("error", "sum"))
                    grouped["fixed_scale_nmae"] = grouped.ae / grouped.n / fixed_scale.reindex(grouped.index).where(
                        fixed_scale.reindex(grouped.index) > 0)
                    totals.append(dict(period=label, method=name, phase=phase, rows=len(part),
                                       meters=len(grouped), mae=grouped.ae.sum()/len(part),
                                       bias=grouped.bias.sum()/len(part),
                                       wape=grouped.ae.sum()/grouped.y.sum() if grouped.y.sum() > 0 else np.nan,
                                       macro_fixed_scale_nmae=grouped.fixed_scale_nmae.mean()))
                    metrics.append(grouped.reset_index().assign(period=label, method=name, phase=phase))

            for label, target in [("analog_2019", analog), ("event_2020", event)]:
                for name in ("last1", "last168", "profile", "sunday"):
                    evaluate(label, name, target, target[name].to_numpy())
            for label, train, target in [("analog_2019", train_a, analog), ("event_2020", train_b, event),
                                         ("warm_2020", warm_train, event[event.day.ge(14)])]:
                floor = scale_floor(train)
                train, target = normalize(train, floor), normalize(target, floor)
                for method, choice in selections.items():
                    model = fit_job(f"final_{label}_{method}", method, choice["spec"], train, rounds=choice["rounds"])
                    evaluate(label, method, target, model.predict(target))
                    if label == "event_2020":
                        override = target[target.day.ge(0)].copy()
                        override = override.assign(dow_sin=np.sin(12 * np.pi / 7),
                                                   dow_cos=np.cos(12 * np.pi / 7), weekend=True)
                        evaluate(label, method + "_closure_as_sunday", override, model.predict(override))

            if finished != 30:
                raise ValueError("Unexpected count of model jobs")
            summary = pd.DataFrame(totals)
            summary.to_csv(report / "summary.csv", index=False)
            pd.concat(metrics, ignore_index=True).to_csv(report / "by_meter.csv", index=False)
            comparable = summary[summary.period.isin(["analog_2019", "event_2020"])]
            contrasts = comparable.pivot(index=["method", "phase"], columns="period", values=[
                "mae", "bias", "wape", "macro_fixed_scale_nmae"]).dropna().reset_index()
            contrasts.columns = ["_".join(filter(None, c)) for c in contrasts.columns]
            for metric in ["mae", "bias", "wape", "macro_fixed_scale_nmae"]:
                contrasts[metric + "_difference"] = contrasts[metric + "_event_2020"] - contrasts[metric + "_analog_2019"]
            contrasts.to_csv(report / "matched_comparison.csv", index=False)
            lines = ["# Разведочный пилот UNICON", "",
                     f"24 CV и 6 итоговых обучений. {len(event):,} парных часов на год.",
                     "MAE в единицах часового потребления. WAPE приведена в процентах.", ""]
            for row in contrasts[contrasts.method.isin(METHODS)].itertuples():
                lines.append(f"- {row.method}, {row.phase}: MAE {row.mae_analog_2019:.3f} → "
                             f"{row.mae_event_2020:.3f}, WAPE {100*row.wape_analog_2019:.2f}% → "
                             f"{100*row.wape_event_2020:.2f}%.")
            lines.extend(["", "Окна сопоставлены по счётчикам, дням недели и часам. "
                          "Различия погоды, каникул и эксплуатации между годами остаются. "
                          "Таблица summary.csv включает простые прогнозы, воскресный сценарий и поздний контроль."])
            (report / "results_brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            status("complete", completed=finished, total=30, matched_hours=len(event))
            print("COMPLETE", flush=True)
        except BaseException as exc:
            status("failed", error=str(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
