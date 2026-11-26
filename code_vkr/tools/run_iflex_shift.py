"""Run a fixed-time, matched-control tariff forecasting pilot on iFlex Phase 2."""
import importlib.metadata
import msvcrt
import os
from pathlib import Path
import sys
import traceback

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.baselines.models import Bundle, candidates
from vkr_energy.study.common import digest, digest_file, now, read, write

ID = "iflex_shift_v1"
REGION_GROUPS = ("Ber_", "Bo_", "Os_", "Trom_", "Trond_")
PHASE = "Phase_2"
HOMES_PER_GROUP = 32
BUDGET = 130_000
THREADS = 4
SEED = 11
METHODS = ("lightgbm", "catboost")
VARIANTS = ("regular", "pooled", "aware")
FEATURES = [f"scaled_lag_{d}" for d in range(1, 8)] + [
    "scaled_profile", "scaled_recent", "scaled_recent_mean", "scaled_recent_std",
    "log_scale", "past_temperature", "past_temperature_mean", "hour_sin", "hour_cos",
    "dow_sin", "dow_cos", "day_since_start", "usage"]
PRICE = ["active", "price", "max_price"]


def build_features(frame):
    output = []
    first = frame.Date.min()
    for identifier, part in frame.groupby("ID", sort=False):
        part = part.sort_values("From").reset_index(drop=True)
        expected = pd.date_range(part.From.iloc[0], periods=len(part), freq="h", tz="UTC")
        if len(part) != 116 * 24 or not expected.equals(pd.DatetimeIndex(part.From)):
            raise ValueError(f"Unexpected Phase 2 grid: {identifier}")
        values = part.y.to_numpy()
        temperature = part.Temperature.to_numpy()
        starts = np.arange(8 * 24, len(part), 24)
        hours = np.arange(24)
        indices = (starts[:, None] + hours).ravel()
        last = starts - 8
        past = values[last[:, None] - (23 - hours)]
        past_temp = temperature[last[:, None] - (23 - hours)]
        row = part.iloc[indices].copy().reset_index(drop=True)
        row["recent"] = np.repeat(values[last], 24)
        row["recent_mean"] = np.repeat(past.mean(axis=1), 24)
        row["recent_std"] = np.repeat(past.std(axis=1), 24)
        row["past_temperature"] = np.repeat(temperature[last], 24)
        row["past_temperature_mean"] = np.repeat(past_temp.mean(axis=1), 24)
        lag_indices = indices[:, None] - 24 * np.arange(1, 8)
        lags = values[lag_indices]
        # The previous day's late intervals finish after the forecast origin.
        lags[row.Hour.to_numpy() > 17, 0] = np.nan
        for d, values_by_day in enumerate(lags.T, 1):
            row[f"lag_{d}"] = values_by_day
        row["profile"] = np.nanmedian(lags, axis=1)
        hist = values[starts[:, None] - 175 + np.arange(168)]
        row["scale"] = np.repeat(hist.mean(axis=1), 24)
        row["last1"] = row.profile
        row["day_since_start"] = (row.Date - first).dt.days
        row["hour_sin"] = np.sin(2 * np.pi * (row.Hour - 1) / 24)
        row["hour_cos"] = np.cos(2 * np.pi * (row.Hour - 1) / 24)
        row["dow_sin"] = np.sin(2 * np.pi * row.Date.dt.dayofweek / 7)
        row["dow_cos"] = np.cos(2 * np.pi * row.Date.dt.dayofweek / 7)
        output.append(row)
    return pd.concat(output, ignore_index=True)


def prepare(data):
    people = pd.read_csv(data / "participants.csv", dtype={"ID": str})
    groups = people.Group_Phase2.fillna("")
    people = people[groups.str.startswith(REGION_GROUPS) & people.Participation_status_Phase2.eq("OK")].copy()
    people["hash"] = people.ID.map(lambda identifier: digest([ID, identifier]))
    people = people.sort_values("hash").groupby("Group_Phase2").head(HOMES_PER_GROUP)
    households = people.ID.tolist()
    frame = pd.read_parquet(data / "hourly.parquet",
                            filters=[("Participation_Phase", "==", PHASE), ("ID", "in", households)])
    frame["Date"] = pd.to_datetime(frame.Date)
    if frame.duplicated(["ID", "Date", "Hour"]).any():
        raise ValueError("Repeated hourly consumption keys")
    clock = frame["From"].dt.tz_localize(None) - frame.Date
    if not clock.eq(pd.to_timedelta(frame.Hour - 1, unit="h")).all():
        raise ValueError("Hour does not align with Date and From")
    days = pd.read_csv(data / "experiment_days.csv", parse_dates=["Date"])
    days = days.loc[days.Participation_Phase.eq(PHASE), ["Date", "Group", "Price_signal"]]
    price = pd.read_csv(data / "price_signals.csv").rename(columns={"Experiment_price_NOK_kWh": "price"})
    days = days.merge(price[["Price_signal", "Hour", "price"]], on="Price_signal", validate="many_to_many")
    frame = frame.merge(people[["ID", "Region", "Group_Phase2", "Control_Price_Phase2"]],
                        on="ID", validate="many_to_one")
    frame = frame.merge(days, left_on=["Date", "Group_Phase2", "Hour"], right_on=["Date", "Group", "Hour"],
                        how="left", suffixes=("", "_assigned"), validate="many_to_one")
    if not frame.Price_signal.fillna("").eq(frame.Price_signal_assigned.fillna("")).all():
        raise ValueError("Price-signal assignments disagree with metered table")
    if not np.allclose(frame.Experiment_price_NOK_kWh, frame.price, equal_nan=True, rtol=0, atol=1e-8):
        raise ValueError("Hourly experimental prices disagree")
    frame["active"] = frame.Price_signal_assigned.notna()
    frame["price"] = frame.price.fillna(0)
    frame["max_price"] = frame.groupby(["ID", "Date"]).price.transform("max")
    frame["peak"] = frame.active & frame.price.gt(1.10) & frame.price.ge(.90 * frame.max_price)
    frame["control"] = frame.Control_Price_Phase2.eq("Control group")
    frame = frame.rename(columns={"Region": "usage", "Demand_kWh": "y"})
    frame = frame.drop(columns=["Price_signal", "Price_signal_assigned", "Group",
                                "Experiment_price_NOK_kWh", "Participation_Phase", "Control_Price_Phase2"])
    if frame.ID.nunique() != len(households) or frame.duplicated(["ID", "From"]).any():
        raise ValueError("Hourly and participant tables differ")
    prepared = build_features(frame)
    return prepared


def normalize(frame, floor):
    out = frame.copy()
    out["scale"] = out.scale.clip(lower=floor)
    out["log_scale"] = np.log1p(out.scale)
    for name in (s for s in FEATURES if s.startswith("scaled_")):
        out[name] = (out[name.removeprefix("scaled_")] / out.scale).astype("float32")
    return out


def pair_control(frame, active):
    keys = ["usage", "Date", "Hour"]
    return frame[frame.control].merge(active[keys].drop_duplicates(), on=keys, validate="many_to_one")


def train_sample(frame, variant):
    eligible = frame[~frame.active] if variant == "regular" else frame
    if len(eligible) < BUDGET:
        raise ValueError(f"Too few training rows for {variant}: {len(eligible)}")
    return eligible.sample(n=BUDGET, random_state=SEED).sort_index()


def main():
    data = ROOT / "data/iflex"
    run = ROOT / "runs" / ID
    report = ROOT.parent / "vkr/results" / ID
    intake = ROOT.parent / "vkr/results/iflex_intake_v1/intake.json"
    for folder in (run / "jobs", run / "models", run / "predictions", report):
        folder.mkdir(parents=True, exist_ok=True)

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
            status("running", phase="verify_inputs", completed=0, total=18)
            manifest = read(intake)
            if digest_file(data / "hourly.parquet") != manifest["prepared_sha256"]:
                raise ValueError("Prepared input does not match intake receipt")
            verified = ["experiment_days.csv", "participants.csv", "price_signals.csv"]
            for name in verified:
                if digest_file(data / name) != manifest["inputs"][name]["sha256"]:
                    raise ValueError(f"Input does not match intake receipt: {name}")
            sources = [Path(__file__), intake, ROOT / "uv.lock", ROOT.parent / "vkr/iflex_shift_protocol.md",
                       ROOT / "src/vkr_energy/baselines/models.py", ROOT / "src/vkr_energy/baselines/features.py",
                       ROOT / "src/vkr_energy/history/features.py", ROOT / "src/vkr_energy/study/common.py"]
            frozen = dict(hashes={str(p.relative_to(ROOT.parent)): digest_file(p) for p in sources},
                          packages={m: importlib.metadata.version(m) for m in
                                    ["catboost", "lightgbm", "pandas", "numpy", "pyarrow", "scikit-learn"]},
                          threads=THREADS, seed=SEED, budget=BUDGET)
            path = run / "frozen.json"
            if path.exists() and read(path) != frozen:
                raise ValueError("Frozen pilot inputs changed")
            write(path, frozen)
            write(report / "protocol_snapshot.json", frozen)
            status("running", phase="prepare", completed=0, total=18)
            frame = prepare(data)
            ordinary = frame[frame.Date.lt("2021-02-01")]
            validation = frame[frame.Date.ge("2021-02-01") & frame.Date.lt("2021-03-01")]
            before_march = frame[frame.Date.lt("2021-03-01")]
            target = frame[frame.Date.ge("2021-03-01")].copy()
            peaks = target[target.peak]
            controls = pair_control(target, peaks)
            if peaks.Date.nunique() < 8 or peaks.usage.nunique() < 4 or controls.empty:
                raise ValueError("Insufficient independent March dates or matched regional controls")
            cells = peaks[["usage", "Date", "Hour"]].drop_duplicates()
            if len(cells.merge(controls[["usage", "Date", "Hour"]].drop_duplicates())) != len(cells):
                raise ValueError("Some peak cells have no contemporaneous regional controls")
            write(report / "preflight.json", dict(meters=frame.ID.nunique(), regions=sorted(target.usage.unique()),
                  march_peak_dates=peaks.Date.nunique(), march_peak_region_hours=len(cells),
                  march_peak_rows=len(peaks), march_matched_control_rows=len(controls)))
            print(f"Prepared {frame.ID.nunique()} households, {peaks.Date.nunique()} March event dates", flush=True)
            current = 0
            selections = {}
            summary = []
            by_cell = []

            def fit(model_name, method, spec, variant, train, valid=None, rounds=None):
                nonlocal current
                status("running", phase=model_name, completed=current, total=18)
                checkpoint = run / "jobs" / f"{model_name}.json"
                model_path = run / "models" / f"{model_name}.joblib"
                if checkpoint.exists():
                    record = read(checkpoint)
                else:
                    columns = FEATURES + PRICE if variant == "aware" else FEATURES
                    model = Bundle(method, spec, columns, SEED, THREADS)
                    model.fit(train, validation=valid, fixed_rounds=rounds)
                    record = {"rounds": model.rounds_}
                    if valid is None:
                        joblib.dump(model, model_path)
                        np.testing.assert_array_equal(model.predict(train.head(32)),
                                                      joblib.load(model_path).predict(train.head(32)))
                        record["model_sha256"] = digest_file(model_path)
                    else:
                        error = np.abs(model.predict(valid) - valid.y.to_numpy())
                        record["mae"] = float(error.mean())
                    write(checkpoint, record)
                current += 1
                print(f"{current}/18 {model_name}", flush=True)
                if valid is not None:
                    return record
                if record["model_sha256"] != digest_file(model_path):
                    raise ValueError("Saved model hash changed")
                return joblib.load(model_path)

            for variant in VARIANTS:
                sample = train_sample(ordinary, variant)
                floor = max(.05, float(sample.drop_duplicates(["ID", "Date"]).scale.quantile(.05)))
                train = normalize(sample, floor)
                valid = normalize(validation[~validation.active] if variant == "regular" else validation, floor)
                for method in METHODS:
                    scores = []
                    for spec in candidates(method):
                        if spec["candidate"] not in (1, 5):
                            continue
                        spec = dict(spec, rounds=400)
                        name = f"cv_{variant}_{method}_{spec['candidate']}"
                        record = fit(name, method, spec, variant, train, valid)
                        scores.append((record["mae"], spec["candidate"], spec, record["rounds"]))
                    mae, _, spec, rounds = min(scores)
                    selections[f"{variant}_{method}"] = dict(mae=mae, spec=spec, rounds=max(1, rounds))
            write(report / "source_selection.json", selections)

            def evaluate(name, prediction):
                saved = target[["ID", "usage", "Date", "Hour", "Group_Phase2", "control", "active", "peak", "y"]].copy()
                saved["prediction"] = np.asarray(prediction)
                saved["error"] = saved.prediction - saved.y
                if not np.isfinite(saved.prediction).all():
                    raise ValueError(f"Nonfinite predictions: {name}")
                saved["abs_error"] = saved.error.abs()
                saved.to_parquet(run / "predictions" / f"{name}.parquet", index=False)
                for scope, rows in [("peak", saved[saved.peak]), ("control", pair_control(saved, saved[saved.peak])),
                                    ("event_all", saved[saved.active]), ("ordinary", saved[~saved.active])]:
                    cells = rows.groupby(["usage", "Date", "Hour"]).agg(
                        y=("y", "mean"), error=("error", "mean"), mae=("abs_error", "mean"), homes=("ID", "nunique"))
                    cells = cells.reset_index().assign(model=name, scope=scope)
                    by_cell.append(cells)
                    summary.append(dict(model=name, scope=scope, rows=len(rows),
                                        mae=rows.abs_error.mean(), bias=rows.error.mean(),
                                        wape=rows.abs_error.sum()/rows.y.sum(),
                                        macro_cell_mae=cells.mae.mean(), group_mean_mae=cells.error.abs().mean()))

            evaluate("history_profile", target.profile)
            evaluate("week_ago", target.lag_7)
            for variant in VARIANTS:
                sample = train_sample(before_march, variant)
                floor = max(.05, float(sample.drop_duplicates(["ID", "Date"]).scale.quantile(.05)))
                train, forecast = normalize(sample, floor), normalize(target, floor)
                for method in METHODS:
                    name = f"{variant}_{method}"
                    choice = selections[name]
                    model = fit(name, method, choice["spec"], variant, train, rounds=choice["rounds"])
                    evaluate(name, model.predict(forecast))
            if current != 18:
                raise ValueError("Not all planned jobs completed")
            summary = pd.DataFrame(summary)
            cells = pd.concat(by_cell, ignore_index=True)
            summary.to_csv(report / "summary.csv", index=False)
            cells.to_csv(report / "region_day_hour.csv", index=False)
            peak = cells[cells.scope.eq("peak")].pivot(index=["usage", "Date", "Hour"], columns="model", values="mae")
            comparisons = {}
            for method in METHODS:
                old, new = f"pooled_{method}", f"aware_{method}"
                daily = (peak[old] - peak[new]).groupby("Date").mean()
                regional = (peak[old] - peak[new]).groupby("usage").mean()
                control = summary[summary.scope.eq("control")].set_index("model").macro_cell_mae
                comparisons[method] = dict(
                    peak_mae_change_pct=float(100 * (peak[new].mean() / peak[old].mean() - 1)),
                    control_mae_change_pct=float(100 * (control[new] / control[old] - 1)),
                    improved_dates=int(daily.gt(0).sum()), dates=len(daily),
                    improved_regions=int(regional.gt(0).sum()), regions=len(regional))
            write(report / "comparison.json", comparisons)
            status("complete", completed=current, total=18, target_rows=len(target))
            print("COMPLETE", flush=True)
        except BaseException as exc:
            status("failed", error=str(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
