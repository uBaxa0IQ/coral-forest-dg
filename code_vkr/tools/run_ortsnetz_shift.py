"""Paired-household OrtsNetz forecast pilot with resumable jobs."""
import argparse
import importlib.metadata
import msvcrt
import os
from pathlib import Path
import sys
import traceback

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.baselines.models import Bundle, candidates
from vkr_energy.study.common import digest, digest_file, now, read, write

RUN = "ortsnetz_shift_v1"
ZONE = "Europe/Zurich"
SEED = 11
THREADS = 4
METHODS = ("lightgbm", "catboost")
PHASES = {
    "ripple": ("2023-08-01", "2023-09-15"),
    "uncontrolled": ("2023-12-20", "2024-01-17"),
    "pilot_week": ("2024-11-19", "2024-11-26"),
    "pilot_late": ("2024-12-01", "2024-12-20"),
}
BASE = 48_000
EXTRA = 12_000
CANDIDATES = (1, 5, 9)
LOAD = [f"lag{d}" for d in range(1, 8)] + [
    "profile", "profile_std", "recent", "mean24", "std24", "std168"]
FEATURES = [f"scaled_{column}" for column in LOAD] + [
    "log_scale", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "year_sin", "year_cos",
    "weekend", "temp_recent", "temp_mean24", "temp_mean168", "temp_yesterday_hour", "usage"]


def valid_issue_grid(panel, weather, metadata):
    index = pd.date_range(panel.timestamp_utc.min(), panel.timestamp_utc.max(), freq="h", tz="UTC")
    local = index.tz_convert(ZONE)
    possible = (local.hour == 0) & ((local + pd.Timedelta(hours=24)).hour == 0)
    issues = np.flatnonzero(possible & (np.arange(len(index)) >= 169) & (np.arange(len(index)) + 23 < len(index)))
    values = weather.set_index("timestamp_utc", verify_integrity=True).temperature_c.reindex(index).to_numpy()
    # Temperature is published with an interval-end stamp. Leave an extra hour of latency.
    wx = sliding_window_view(values, 168)[issues - 169]
    dates = local[issues].tz_localize(None)
    weather_ok = np.isfinite(wx).all(axis=1)
    availability = {}
    for meter, rows in panel[panel.meter.isin(metadata.meter)].groupby("meter", sort=True):
        trace = rows.set_index("timestamp_utc", verify_integrity=True).y.reindex(index).to_numpy()
        valid = np.isfinite(trace) & (trace >= 0)
        availability[meter] = sliding_window_view(valid, 192)[issues - 168].all(axis=1) & weather_ok
    return index, issues, wx, dates, availability


def match_homes(panel, metadata, dates, availability):
    clock = panel.timestamp_utc.dt.tz_convert(ZONE)
    source = panel.loc[clock.ge("2023-01-01") & clock.lt("2023-03-01")].copy()
    local_hour = source.timestamp_utc.dt.tz_convert(ZONE).dt.hour
    mean = source.groupby("meter").y.mean()
    daytime = source[local_hour.between(8, 19)].groupby("meter").y.mean()
    nighttime = source[local_hour.lt(5)].groupby("meter").y.mean()
    reference = pd.DataFrame({"meter": mean.index, "mean": mean.to_numpy(),
                              "ratio": ((daytime + .05) / (nighttime + .05)).reindex(mean.index).to_numpy()})
    homes = metadata.merge(reference, on="meter", validate="one_to_one").sort_values("meter")
    if not homes["mean"].gt(0).all() or homes.ratio.isna().any():
        raise ValueError("Missing scale in the baseline matching period")
    pairs = []
    required = [
        ((dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(stop)), n)
        for (start, stop), n in zip(PHASES.values(), [14, 14, 4, 14], strict=True)
    ]
    required.append(((dates >= pd.Timestamp("2024-11-19")) & (dates < pd.Timestamp("2024-11-30")), 7))
    for equipment, group in homes.groupby("equipment", sort=True):
        controlled = group[group.scheme.ne("ripple_reference")]
        controls = group[group.scheme.eq("ripple_reference")]
        if len(controlled) and len(controls):
            left = np.log(controlled[["mean", "ratio"]].to_numpy())
            right = np.log(controls[["mean", "ratio"]].to_numpy())
            distance = np.abs(left[:, None, :] - right).sum(axis=2)
            for a, pilot_id in enumerate(controlled.meter):
                for b, control_id in enumerate(controls.meter):
                    common = availability[pilot_id] & availability[control_id]
                    if any(np.count_nonzero(common & mask) < n for mask, n in required):
                        distance[a, b] = 1e6
            i, j = linear_sum_assignment(distance)
            for a, b in zip(i, j, strict=True):
                if distance[a, b] == 1e6:
                    continue
                pilot, reference = controlled.iloc[a], controls.iloc[b]
                pairs.append(dict(pair=int(pilot.meter), pilot=int(pilot.meter), control=int(reference.meter),
                                  scheme=pilot.scheme, equipment=equipment, distance=float(distance[a, b]),
                                  pilot_scale=float(pilot["mean"]), control_scale=float(reference["mean"])))
    pairs = pd.DataFrame(pairs)
    if len(pairs) < 20 or pairs.scheme.value_counts().min() < 3:
        raise ValueError("Insufficient matched homes across schemes")
    pairs["rank"] = pairs.pilot.map(lambda m: digest([RUN, int(m)]))
    pairs = pairs.sort_values(["scheme", "rank"]).reset_index(drop=True)
    pairs["fold"] = pairs.groupby("scheme").cumcount() % 3
    return pairs.drop(columns="rank")


def features(panel, grid, pairs):
    members = pd.concat([
        pairs.rename(columns={"pilot": "meter", "pilot_scale": "fixed"})[
            ["meter", "fixed", "pair", "fold", "scheme", "equipment"]].assign(arm="pilot"),
        pairs.rename(columns={"control": "meter", "control_scale": "fixed"})[
            ["meter", "fixed", "pair", "fold", "scheme", "equipment"]].assign(arm="control"),
    ]).set_index("meter", verify_integrity=True)
    index, issues, wx, issue_dates, availability = grid
    lags = np.arange(24)
    pieces = []
    for meter, rows in panel[panel.meter.isin(members.index)].groupby("meter", sort=True):
        trace = rows.set_index("timestamp_utc", verify_integrity=True).y.reindex(index).to_numpy()
        windows = sliding_window_view(trace, 192)[issues - 168]
        keep = availability[meter]
        consumed = windows[keep, :168].reshape(-1, 7, 24)
        profile = consumed.transpose(0, 2, 1).reshape(-1, 7)
        dates = issue_dates[keep].repeat(24)
        hours = np.tile(lags, keep.sum())
        meta = members.loc[meter]
        output = pd.DataFrame(dict(
            meter=meter, pair=meta.pair, fold=meta.fold, arm=meta.arm, scheme=meta.scheme,
            usage=meta.equipment, fixed=meta.fixed, day=dates, hour=hours, y=windows[keep, 168:].ravel(),
            scale=np.repeat(consumed.mean(axis=(1, 2)), 24), last1=profile[:, -1], last168=profile[:, 0],
            profile=np.median(profile, axis=1), profile_std=profile.std(axis=1),
            recent=np.repeat(consumed[:, -1, -1], 24),
            mean24=np.repeat(consumed[:, -1, :].mean(axis=1), 24),
            std24=np.repeat(consumed[:, -1, :].std(axis=1), 24),
            std168=np.repeat(consumed.reshape(-1, 168).std(axis=1), 24),
            temp_recent=np.repeat(wx[keep, -1], 24), temp_mean24=np.repeat(wx[keep, -24:].mean(axis=1), 24),
            temp_mean168=np.repeat(wx[keep].mean(axis=1), 24),
            temp_yesterday_hour=wx[keep, -24:].ravel(),
            hour_sin=np.sin(2 * np.pi * hours / 24), hour_cos=np.cos(2 * np.pi * hours / 24),
            dow_sin=np.sin(2 * np.pi * dates.dayofweek / 7), dow_cos=np.cos(2 * np.pi * dates.dayofweek / 7),
            year_sin=np.sin(2 * np.pi * dates.dayofyear / 365.25), year_cos=np.cos(2 * np.pi * dates.dayofyear / 365.25),
            weekend=dates.dayofweek >= 5))
        for d in range(1, 8):
            output[f"lag{d}"] = profile[:, -d]
        pieces.append(output)
    return pd.concat(pieces, ignore_index=True)


def window(frame, bounds):
    start, stop = bounds
    return frame[frame.day.ge(start) & frame.day.lt(stop)]


def paired(frame):
    keys = ["pair", "day", "hour"]
    left = frame[frame.arm.eq("pilot")].set_index(keys, verify_integrity=True)
    right = frame[frame.arm.eq("control")].set_index(keys, verify_integrity=True)
    common = left.index.intersection(right.index).sort_values()
    return left.loc[common].reset_index(), right.loc[common].reset_index()


def normalize(frame, floor):
    result = frame.copy()
    result["scale"] = result.scale.clip(lower=floor)
    result["log_scale"] = np.log1p(result.scale)
    scaled = {f"scaled_{column}": (result[column] / result.scale).astype("float32") for column in LOAD}
    return result.assign(**scaled)


def scale_floor(frame):
    return max(.05, float(frame.drop_duplicates(["meter", "day"]).scale.quantile(.05)))


def fit_inputs(frame, fold):
    source = frame[frame.fold.ne(fold)]
    historical = window(source, ("2023-01-09", "2023-07-15"))
    train, validate = window(historical, ("2023-01-09", "2023-05-15")), window(historical, ("2023-06-01", "2023-07-01"))
    if len(train) < BASE or len(validate) < 10_000 or len(historical) < BASE + EXTRA:
        raise ValueError(f"Too little historical data for fold {fold}")
    early_pilot, early_control = paired(window(source, ("2024-11-19", "2024-11-30")))
    if len(early_pilot) < 1_800 or early_pilot.pair.nunique() < 10:
        raise ValueError(f"Too few matched pre-test rows for fold {fold}")
    selected = np.random.default_rng(SEED + fold).choice(len(early_pilot), size=EXTRA, replace=True)
    historical = historical.sample(BASE + EXTRA, random_state=SEED + fold)
    base = historical.iloc[:BASE]
    versions = dict(legacy=historical, recent_reference=pd.concat([base, early_control.iloc[selected]]),
                    recent_pilot=pd.concat([base, early_pilot.iloc[selected]]))
    target = frame[frame.fold.eq(fold)]
    evaluation = {}
    for name, bounds in PHASES.items():
        pilot, control = paired(window(target, bounds))
        if pilot.pair.nunique() != target.pair.nunique() or pilot.empty:
            raise ValueError(f"Missing matched evaluation houses in {fold}/{name}")
        evaluation[name] = pd.concat([pilot, control], ignore_index=True)
    return train.sample(BASE, random_state=SEED + fold), validate, versions, evaluation


def summaries(predictions, report):
    frame = pd.concat(predictions, ignore_index=True)
    frame["bias"] = frame.prediction - frame.y
    frame["absolute"] = frame.bias.abs()
    frame["normalized"] = frame.absolute / frame.fixed
    group = ["method", "mode", "phase", "scheme", "arm"]
    entries = frame.groupby(group).agg(rows=("absolute", "size"), mae=("absolute", "mean"),
        nmae=("normalized", "mean"), bias=("bias", "mean"), y=("y", "mean")).reset_index()
    entries["wape"] = entries.mae / entries.y.where(entries.y.ne(0))
    entries.to_csv(report / "summary.csv", index=False)
    pairs = frame.groupby(group + ["pair", "day"]).agg(mae=("absolute", "mean"), nmae=("normalized", "mean"),
        bias=("bias", "mean"), y=("y", "mean")).reset_index()
    pairs.to_csv(report / "pair_days.csv", index=False)
    by_house = pairs.groupby(group + ["pair"])[["mae", "nmae", "bias", "y"]].mean().reset_index()
    averaged = by_house.groupby(group)[["mae", "nmae", "bias", "y"]].mean().reset_index()
    averaged.to_csv(report / "equal_house_metrics.csv", index=False)
    insight = []
    for method in METHODS:
        for scheme in sorted(frame.scheme.unique()):
            actual = averaged[(averaged.scheme == scheme) & (averaged.method == method)].set_index(["mode", "phase", "arm"])
            late = "pilot_late"
            ref = actual.loc[("recent_reference", late, "pilot"), "nmae"]
            adapt = actual.loc[("recent_pilot", late, "pilot"), "nmae"]
            gap = {p: float(actual.loc[("legacy", p, "pilot"), "nmae"] -
                           actual.loc[("legacy", p, "control"), "nmae"]) for p in PHASES}
            insight.append(dict(method=method, scheme=scheme, legacy_pilot_minus_control=gap,
                                early_gap_change_vs_ripple=gap["pilot_week"]-gap["ripple"],
                                late_gap_change_vs_ripple=gap["pilot_late"]-gap["ripple"],
                                late_gain_vs_fresh_reference_pct=float(100*(1-adapt/ref)) if ref > 0 else None))
    write(report / "comparisons.json", insight)
    days = "Окна совпадают по часам в каждой паре. Изменения ошибки выражены относительно исходного масштаба дома."
    notes = ["# Проверка OrtsNetz", "", "36 обучений. Все цифры относятся к разработочным домам.", "", days, ""]
    for row in insight:
        notes.append(f"- {row['scheme']}, {row['method']}. Изменение разрыва в первую неделю "
                     f"{100*row['early_gap_change_vs_ripple']:+.2f} п.п., в позднем окне "
                     f"{100*row['late_gap_change_vs_ripple']:+.2f} п.п. Выигрыш нового режима перед "
                     f"свежим контролем {row['late_gain_vs_fresh_reference_pct']:+.2f}%.")
    (report / "results_brief.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data/ortsnetz"
    audit = ROOT.parent / "vkr/results/ortsnetz_regime_audit_v1"
    intake = ROOT.parent / "vkr/results/ortsnetz_intake_v1/intake.json"
    run = ROOT / "runs" / RUN
    report = ROOT.parent / "vkr/results" / RUN
    hourly = data / "development_hourly.parquet"
    weather_file = data / "weather_klo_2023_2024.parquet"
    if digest_file(hourly) != read(audit / "summary.json")["development_panel_sha256"]:
        raise ValueError("Development panel changed")
    if digest_file(weather_file) != read(intake)["weather"]["parquet_sha256"]:
        raise ValueError("Weather archive changed")
    metadata = pd.read_csv(audit / "cohort.csv", dtype={"equipment": str})
    panel = pd.read_parquet(hourly)
    suitable = metadata[metadata.eligible_winter & ~metadata.reserved]
    if set(panel.meter) != set(suitable.meter):
        raise ValueError("Panel meter IDs disagree with the development cohort")
    grid = valid_issue_grid(panel, pd.read_parquet(weather_file), suitable)
    pairs = match_homes(panel, suitable, grid[3], grid[4])
    frame = features(panel, grid, pairs)
    folds = {fold: fit_inputs(frame, fold) for fold in range(3)}
    details = dict(pairs=len(pairs), schemes=pairs.scheme.value_counts().to_dict(),
                   fold_pairs=pairs.groupby("fold").size().to_dict(),
                   hours_by_fold={str(f): {p: len(t)//2 for p, t in outcome.items()}
                                  for f, (_, _, _, outcome) in folds.items()})
    print(f"Preflight passed: {details}", flush=True)
    if args.preflight:
        return
    for path in (run / "jobs", run / "models", run / "predictions", report):
        path.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / "uv.lock", audit / "cohort.csv", audit / "summary.json", intake,
             ROOT.parent / "vkr/ortsnetz_shift_protocol.md", ROOT / "src/vkr_energy/baselines/models.py",
             ROOT / "src/vkr_energy/baselines/features.py", ROOT / "src/vkr_energy/history/features.py",
             ROOT / "src/vkr_energy/study/common.py"]
    fingerprint = dict(hashes={p.relative_to(ROOT.parent).as_posix(): digest_file(p) for p in files},
                       packages={p: importlib.metadata.version(p) for p in
                                 ["lightgbm", "catboost", "pandas", "numpy", "pyarrow", "scipy"]})

    def status(state, **data):
        write(report / "status.json", dict(state=state, pid=os.getpid(), updated_at_utc=now(), **data))

    with (run / "coordinator.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            frozen = run / "frozen.json"
            if frozen.exists() and read(frozen) != fingerprint:
                raise ValueError("Frozen run inputs changed")
            write(frozen, fingerprint)
            write(report / "protocol_snapshot.json", fingerprint)
            write(report / "preflight.json", details)
            pairs.to_csv(report / "matched_pairs.csv", index=False)
            count = 0

            def fit(name, method, spec, train, validation=None, rounds=None):
                nonlocal count
                status("running", phase=name, completed=count, total=36)
                check, path = run / "jobs" / f"{name}.json", run / "models" / f"{name}.joblib"
                if check.exists():
                    receipt = read(check)
                else:
                    model = Bundle(method, spec, FEATURES, SEED, THREADS)
                    model.fit(train, validation=validation, fixed_rounds=rounds)
                    receipt = {"rounds": int(model.rounds_)}
                    if validation is None:
                        joblib.dump(model, path)
                        np.testing.assert_array_equal(model.predict(train.head(32)),
                                                      joblib.load(path).predict(train.head(32)))
                        receipt["model_sha256"] = digest_file(path)
                    else:
                        error = np.abs(model.predict(validation) - validation.y.to_numpy()) / validation.fixed.to_numpy()
                        receipt["score"] = float(pd.Series(error).groupby(validation.meter.to_numpy()).mean().mean())
                    write(check, receipt)
                count += 1
                print(f"{count}/36 {name}", flush=True)
                if validation is not None:
                    return receipt
                if receipt["model_sha256"] != digest_file(path):
                    raise ValueError("Model checkpoint hash differs")
                return joblib.load(path)

            choices = {}
            for fold, (train, validation, _, _) in folds.items():
                floor = scale_floor(train)
                train, validation = normalize(train, floor), normalize(validation, floor)
                for method in METHODS:
                    trials = []
                    for spec in candidates(method):
                        if spec["candidate"] not in CANDIDATES:
                            continue
                        spec = dict(spec, rounds=min(spec["rounds"], 400))
                        row = fit(f"cv_{fold}_{method}_{spec['candidate']}", method, spec, train, validation)
                        trials.append((row["score"], spec["candidate"], spec, row["rounds"]))
                    score, _, spec, rounds = min(trials)
                    choices[f"{fold}_{method}"] = dict(specification=spec, rounds=max(1, rounds), score=score)
            write(report / "source_selection.json", choices)

            predictions = []

            def save(method, mode, phase, fold, target, prediction):
                out = target[["pair", "meter", "arm", "scheme", "day", "hour", "fixed", "y"]].copy()
                out = out.assign(fold=fold, method=method, mode=mode, phase=phase, prediction=np.asarray(prediction))
                if not np.isfinite(out.prediction).all():
                    raise ValueError("Nonfinite prediction")
                out.to_parquet(run / "predictions" / f"{fold}_{method}_{mode}_{phase}.parquet", index=False)
                predictions.append(out)

            for fold, (_, _, versions, evaluation) in folds.items():
                # Apply the same scale learned from the same 48k starting rows.
                floor = scale_floor(versions["legacy"].iloc[:BASE])
                for phase, target in evaluation.items():
                    for name in ("last1", "last168", "profile"):
                        save(name, "seasonal", phase, fold, target, target[name])
                for mode, train in versions.items():
                    train = normalize(train, floor)
                    phases = PHASES if mode == "legacy" else ("pilot_late",)
                    normalized = {phase: normalize(evaluation[phase], floor) for phase in phases}
                    for method in METHODS:
                        choice = choices[f"{fold}_{method}"]
                        model = fit(f"final_{fold}_{mode}_{method}", method, choice["specification"], train,
                                    rounds=choice["rounds"])
                        for phase, target in normalized.items():
                            save(method, mode, phase, fold, target, model.predict(target))
            if count != 36:
                raise ValueError("Unexpected number of completed jobs")
            summaries(predictions, report)
            status("complete", completed=count, total=36, pairs=len(pairs))
            print("COMPLETE", flush=True)
        except BaseException as exc:
            status("failed", error=str(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
