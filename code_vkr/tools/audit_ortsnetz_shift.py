"""Recompute OrtsNetz diagnostics from saved forecasts without opening the reserve."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import read, write

RUN = "ortsnetz_shift_v1"
KEYS = ["pair", "meter", "arm", "scheme", "day", "hour"]
GROUP = ["method", "mode", "phase", "scheme", "arm", "pair", "day"]
METRICS = ["mae", "nmae", "bias", "y"]


def verify_forecasts(run, report):
    frames = {}
    records = []
    cohort = pd.read_csv(report / "matched_pairs.csv")
    reserved = pd.read_csv(report.parent / "ortsnetz_regime_audit_v1/cohort.csv").query("reserved").meter
    for path in sorted((run / "predictions").glob("*.parquet")):
        data = pd.read_parquet(path)
        mode = data[["fold", "method", "mode", "phase"]].drop_duplicates()
        if len(mode) != 1 or not data.fixed.gt(0).all() or not np.isfinite(data.prediction).all():
            raise ValueError(f"Invalid prediction file: {path}")
        fold, _, _, phase = mode.iloc[0]
        previous = frames.setdefault((fold, phase), data.set_index(KEYS, verify_integrity=True)[["y", "fixed"]])
        pd.testing.assert_frame_equal(previous, data.set_index(KEYS, verify_integrity=True)[["y", "fixed"]])
        homes = cohort[cohort.fold.eq(fold)]
        if set(data.meter) != set(homes.pilot) | set(homes.control) or data.meter.isin(reserved).any():
            raise ValueError(f"Unexpected evaluation houses: {path}")
        left = data[data.arm.eq("pilot")].set_index(["pair", "day", "hour"]).sort_index()
        right = data[data.arm.eq("control")].set_index(["pair", "day", "hour"]).sort_index()
        pd.testing.assert_index_equal(left.index, right.index)
        if not data.groupby(["arm", "pair", "day"]).size().eq(24).all():
            raise ValueError(f"Missing target hours: {path}")
        error = data.prediction - data.y
        data = data.assign(mae=error.abs(), nmae=error.abs() / data.fixed, bias=error)
        records.append(data.groupby(GROUP)[METRICS].mean())
    if len(records) != 72 or len(list((run / "jobs").glob("*.json"))) != 36:
        raise ValueError("Missing predictions or fit checkpoints")
    calculated = pd.concat(records, verify_integrity=True).sort_index()
    expected = pd.read_csv(report / "pair_days.csv", parse_dates=["day"]).set_index(GROUP).sort_index()
    pd.testing.assert_frame_equal(calculated, expected, check_exact=False, atol=1e-12, rtol=0)
    return calculated.reset_index()


def contrast_rows(daily):
    per_pair = daily.groupby(GROUP[:-1])[METRICS].mean()
    results = []
    for (method, scheme), sample in daily[daily.method.isin(["lightgbm", "catboost"])].groupby(["method", "scheme"]):
        old = per_pair.loc[(method, "legacy")].xs(scheme, level="scheme").unstack("arm")
        for metric in ("mae", "nmae"):
            gap = old[metric].pilot - old[metric].control
            late = sample[sample.phase.eq("pilot_late") & sample.arm.eq("pilot")]
            versions = late.groupby(["mode", "pair"])[metric].mean().unstack("mode")
            dates = late.groupby(["mode", "day"])[metric].mean().unstack("mode")
            sensitivity = {}
            for phase in ("pilot_week", "pilot_late"):
                for baseline in ("ripple", "uncontrolled"):
                    change = gap.loc[phase] - gap.loc[baseline]
                    omitted = (change.sum() - change) / (len(change) - 1)
                    sensitivity[f"{phase}_vs_{baseline}"] = dict(
                        change=float(change.mean()), positive_pairs=int(change.gt(0).sum()),
                        pairs=len(change), leave_one_pair_out=[float(omitted.min()), float(omitted.max())])
            records = dict(method=method, scheme=scheme, metric=metric,
                           gaps=gap.groupby("phase").mean().to_dict(), sensitivity=sensitivity,
                           late_gain_vs_fresh_reference_pct=float(100*(1-versions.recent_pilot.mean()/versions.recent_reference.mean())),
                           late_gain_vs_legacy_pct=float(100*(1-versions.recent_pilot.mean()/versions.legacy.mean())),
                           late_pair_improvements=int(versions.recent_pilot.lt(versions.recent_reference).sum()),
                           late_day_improvements=int(dates.recent_pilot.lt(dates.recent_reference).sum()),
                           late_days=len(dates))
            results.append(records)
    return results


def weather_coverage():
    weather = pd.read_parquet(ROOT / "data/ortsnetz/weather_klo_2023_2024.parquet").set_index("timestamp_utc")
    last = weather.temperature_c.shift().rolling(24).mean()
    local_issue = last.index.tz_convert("Europe/Zurich")
    temperatures = last[local_issue.hour == 0]
    days = temperatures.index.tz_convert("Europe/Zurich").tz_localize(None).normalize()
    cold = pd.Series(temperatures.to_numpy() <= 0, index=days)
    cold = cold[cold.index.year.isin([2023, 2024])]
    windows = []
    for _, group in cold.groupby(cold.ne(cold.shift()).cumsum()):
        if group.iloc[0]:
            windows.append(dict(start=str(group.index[0].date()), end=str(group.index[-1].date()), days=len(group)))
    return dict(rule="Previous 24-hour mean observed temperature at issue up to one hour before local midnight <=0 °C. Availability only.",
                days_by_year={int(k): int(v) for k, v in cold.groupby(cold.index.year).sum().items()},
                episodes=windows)


def main():
    run = ROOT / "runs" / RUN
    report = ROOT.parent / "vkr/results" / RUN
    if read(report / "status.json")["state"] != "complete":
        raise ValueError("The run is not complete")
    daily = verify_forecasts(run, report)
    seasonal = daily[daily.arm.eq("pilot") & daily["mode"].eq("seasonal")].groupby(
        ["scheme", "phase", "method", "pair"])[["mae", "nmae"]].mean().groupby(
            level=[0, 1, 2]).mean().reset_index()
    write(report / "diagnostics.json", dict(
        fits=36, forecast_files=72, matching_keys_verified=True, reserve_checked_for_exclusion=True,
        pair_day_statistics_recomputed=True, contrasts=contrast_rows(daily),
        seasonal=seasonal.to_dict("records"), alternative_weather_coverage=weather_coverage()))
    print("Verified 36 fit checkpoints, 72 forecast files and all pair-day scores.")


if __name__ == "__main__":
    main()
