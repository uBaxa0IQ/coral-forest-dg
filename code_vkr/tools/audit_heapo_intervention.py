"""Check overlap across measured heating-curve interventions without fitting a model."""
import os
from pathlib import Path
import sys
import traceback
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import digest, digest_file, now, read, write

RUN = "heapo_visit_audit_v1"
CURVE = "HeatPump_HeatingCurveSetting_Changed"
OTHER = ["HeatPump_HeatingLimitSetting_Changed", "DHW_TemperatureSetting_Changed",
         "HeatDistribution_Circulation_PumpStagePosition_Changed"]
PREFIX = "heapo_data/"
BEFORE = pd.Timedelta(days=30)
AFTER = pd.Timedelta(days=30)
GAP = pd.Timedelta(days=2)
EXPECTED_HOURS = 28 * 24


def read_csv(archive, path, columns=None):
    with archive.open(PREFIX + path) as stream:
        return pd.read_csv(stream, sep=";", usecols=columns)


def read_weather(archive, station):
    data = read_csv(archive, f"weather_data/hourly/{station}.csv", ["Timestamp", "Temperature_avg_hourly"])
    ts = pd.to_datetime(data.Timestamp, utc=True, errors="raise")
    weather = pd.Series(data.Temperature_avg_hourly.to_numpy(), index=ts, name="temperature")
    return weather[~weather.index.duplicated(keep=False)]


def hourly_energy(archive, home, visit):
    raw = read_csv(archive, f"smart_meter_data/15min/{home}.csv",
                   ["Timestamp", "kWh_received_Total", "AffectsTimePoint"])
    raw.index = pd.to_datetime(raw.pop("Timestamp"), utc=True, errors="raise")
    raw = raw[(raw.index >= visit - BEFORE) & (raw.index < visit + AFTER)].sort_index()
    if not raw.index.is_unique or not raw.index.minute.isin([0, 15, 30, 45]).all():
        return None
    energy = raw.kWh_received_Total
    energy = energy.where(np.isfinite(energy) & energy.ge(0))
    # Keep only complete hours whose source labels support their side of the visit.
    before_energy = energy.where(raw.AffectsTimePoint.eq("before visit")).resample("h").sum(min_count=4)
    after_energy = energy.where(raw.AffectsTimePoint.eq("after visit")).resample("h").sum(min_count=4)
    a = before_energy.loc[(before_energy.index >= visit - BEFORE) & (before_energy.index < visit - GAP)]
    b = after_energy.loc[(after_energy.index >= visit + GAP) & (after_energy.index < visit + AFTER)]
    return a, b


def bin_means(energy, weather):
    panel = pd.concat([energy.rename("kwh"), weather.reindex(energy.index)], axis=1).dropna()
    local = panel.index.tz_convert("Europe/Zurich")
    cells = panel.assign(temperature_bin=np.floor(panel.temperature / 3),
                         hour=local.hour, weekend=local.dayofweek >= 5)
    return panel, cells.groupby(["temperature_bin", "hour", "weekend"]).kwh.agg(["mean", "size"])


def main():
    path = ROOT / "data/heapo_original/heapo_data.zip"
    report = ROOT.parent / "vkr/results" / RUN
    report.mkdir(parents=True, exist_ok=True)

    def status(state, **detail):
        write(report / "status.json", dict(state=state, updated_at_utc=now(), pid=os.getpid(), **detail))

    try:
        status("running", phase="verify_archive")
        sha = digest_file(path)
        if sha != read(path.with_suffix(".zip.download.json"))["sha256"]:
            raise ValueError("Original HEAPO archive hash differs")
        with zipfile.ZipFile(path) as archive:
            homes = read_csv(archive, "meta_data/households.csv")
            protocols = read_csv(archive, "reports/protocols.csv",
                                 ["Household_ID", "Visit_Date", CURVE, *OTHER]).dropna(
                                     subset=["Household_ID", "Visit_Date"])
            protocols["visit"] = pd.to_datetime(protocols.Visit_Date, utc=True, errors="raise")
            cohort = homes[(homes.Installation_HasPVSystem.eq(False))
                           & homes.SmartMeterData_Available_15min.eq(True)
                           & homes.Protocols_HasMultipleVisits.eq(False)
                           & homes.Household_ID.ne(100101)]
            protocols = protocols[protocols.Household_ID.isin(cohort.Household_ID)]
            cohort = cohort.merge(protocols, on="Household_ID", validate="one_to_one")
            cohort = cohort[cohort[CURVE].notna() & cohort.Weather_ID.notna()].copy()
            cohort["group"] = cohort[CURVE].eq(True).map({True: "curve_changed", False: "curve_unchanged"})
            cohort["reserved"] = cohort.Household_ID.map(
                lambda h: int(digest([RUN, int(h)])[:8], 16) % 3 == 0)
            cohort[["Household_ID", "group", "visit", "reserved"]].to_csv(report / "cohort.csv", index=False)
            development = cohort[~cohort.reserved].to_dict("records")
            weather_cache = {}
            metrics = []
            for number, item in enumerate(development, 1):
                home = int(item["Household_ID"])
                visit = item["visit"]
                status("running", phase="audit", checked=number - 1, total=len(development))
                metric = dict(household_id=home, visit=visit.isoformat(), group=item["group"],
                              other_change_documented=any(item[c] == True for c in OTHER),
                              before_hours=0, after_hours=0, matched_hours=0)
                energy = hourly_energy(archive, home, visit)
                if energy is not None:
                    station = item["Weather_ID"]
                    if station not in weather_cache:
                        weather_cache[station] = read_weather(archive, station)
                    before, bin_before = bin_means(energy[0], weather_cache[station])
                    after, bin_after = bin_means(energy[1], weather_cache[station])
                    paired = bin_before.join(bin_after, how="inner", lsuffix="_before", rsuffix="_after")
                    paired = paired[(paired.size_before >= 2) & (paired.size_after >= 2)]
                    weights = np.minimum(paired.size_before, paired.size_after)
                    metric.update(before_hours=len(before), after_hours=len(after), matched_hours=int(weights.sum()))
                    if len(before) >= .85 * EXPECTED_HOURS and len(after) >= .85 * EXPECTED_HOURS and weights.sum() >= 144:
                        a = float(np.average(paired.mean_before, weights=weights))
                        b = float(np.average(paired.mean_after, weights=weights))
                        metric.update(pre_kwh=a, post_kwh=b, difference_kwh=b-a,
                                      relative_change_pct=100*(b/a-1) if a > 0 else np.nan)
                metrics.append(metric)
                if number % 10 == 0:
                    print(f"Audited {number}/{len(development)} development households", flush=True)
        estimates = pd.DataFrame(metrics)
        estimates.to_csv(report / "development_quality.csv", index=False)
        groups = []
        for group, values in estimates.groupby("group"):
            eligible = values[values.relative_change_pct.notna()]
            row = dict(group=group, development_homes=len(values), matched_homes=len(eligible),
                       with_other_documented_change=int(eligible.other_change_documented.sum()))
            if len(eligible):
                row.update(median_kwh_change=float(eligible.difference_kwh.median()),
                           median_change_pct=float(eligible.relative_change_pct.median()),
                           lower_homes=int(eligible.difference_kwh.lt(0).sum()))
            groups.append(row)
        write(report / "summary.json", dict(
            source_sha256=sha, development=len(development), reserved=int(cohort.reserved.sum()),
            groups=groups, model_fits=0,
            rule="Documented no-PV, unique visit, documented curve flag. Development only. "
                 "28-day windows on each side with two-day guard. At least 85% complete hours "
                 "and 144 matched hours after conditioning on local hour, weekend and 3 C temperature bins.",
            limitation="Comparison uses observed temperature after data collection. Other settings "
                       "can change at the same visit, and the matched comparison is descriptive."))
        status("complete", development=len(development), eligible=sum(g["matched_homes"] for g in groups))
        print("COMPLETE", flush=True)
    except BaseException as exc:
        status("failed", error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
