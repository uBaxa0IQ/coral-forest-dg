"""Audit coverage and freeze a whole-home OrtsNetz cohort before forecasting."""
import os
from pathlib import Path
import sys
import traceback
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_ortsnetz_intake import read_member
from vkr_energy.study.common import digest, digest_file, now, read, write

RUN = "ortsnetz_regime_audit_v1"
ZONE = "Europe/Zurich"
TIME = "timestamp_utc"
Y = "kWh_to_installation"
REGIMES = {
    "ripple_winter": ("2023-01-01", "2023-03-01"),
    "no_control_common": ("2023-12-20", "2024-01-17"),
    "no_control_unit": ("2023-12-20", "2024-02-28"),
    "pilot_summer_common": ("2024-08-29", "2024-09-05"),
    "pilot_summer_tou_dyn": ("2024-07-18", "2024-09-05"),
    "pilot_winter": ("2024-11-19", "2024-12-20"),
}
EQUIPMENT = ["1_ewh", "1_hp", "1_hp-wh", "1_direct_heating", "1_storage_heating"]


def candidate_meters(meta):
    object_size = meta.groupby("0_object_id").size()
    one_meter = meta["0_object_id"].map(object_size).eq(1)
    stable = ~meta["1_change"] & ~meta["1_ev"] & ~meta["2_ev_control"]
    valid = (meta["0_installation_type"].eq("Single-family house") & one_meter & stable
             & meta["0_max_net_injection"].isna() & meta[EQUIPMENT[:3]].any(axis=1))
    treated = meta["2_hp_control"] | meta["2_wh_control"]
    policy = meta["2_grid_tariff"]
    end = pd.to_datetime(meta["2_tariff_to"])
    treated = treated & policy.isin(["UNIT", "TOU", "DYN"]) & end.ge("2024-12-20")
    controls = policy.isna() & ~(meta["2_hp_control"] | meta["2_wh_control"])
    eligible = meta[valid & (treated | controls)][["0_meter_id", "0_object_id", *EQUIPMENT,
                                                  "2_hp_control", "2_wh_control"]].copy()
    eligible["scheme"] = policy.loc[eligible.index].fillna("ripple_reference")
    eligible.columns = ["meter", "object", "ewh", "hp", "hp_wh", "direct_heating", "storage_heating",
                        "hp_control", "wh_control", "scheme"]
    eligible["equipment"] = eligible[["ewh", "hp", "hp_wh", "direct_heating", "storage_heating"]].astype(int).astype(str).agg("".join, axis=1)
    eligible["reserved"] = eligible.object.map(lambda k: int(digest([RUN, int(k)])[:8], 16) % 4 == 0)
    return eligible.sort_values("meter")


def load_hourly(archive, meter):
    with archive.open(f"smart_meter_data/{meter}.csv") as stream:
        quarter = pd.read_csv(stream, sep=";", usecols=[TIME, Y, "kWh_to_grid"])
    index = pd.DatetimeIndex(pd.to_datetime(quarter.pop(TIME), utc=True, errors="raise"))
    if not index.is_unique or not index.is_monotonic_increasing or not index.floor("15min").equals(index):
        raise ValueError(f"Unexpected time grid for meter {meter}")
    quarter.index = index
    consumption = quarter[Y].where(np.isfinite(quarter[Y]) & quarter[Y].ge(0))
    valid = consumption.resample("h").count()
    hourly = consumption.resample("h").sum(min_count=4).where(valid.eq(4))
    # Tighten the metadata condition using the publisher's measured injection criterion.
    export = int(quarter.kWh_to_grid.gt(.025).sum())
    return hourly.rename("y"), export


def coverage(series, interval):
    start, finish = (pd.Timestamp(d, tz=ZONE).tz_convert("UTC") for d in interval)
    index = pd.date_range(start, finish, freq="h", inclusive="left")
    aligned = series.reindex(index)
    return float(aligned.notna().mean()), int(aligned.notna().sum())


def main():
    data = ROOT / "data/ortsnetz"
    report = ROOT.parent / "vkr/results" / RUN
    report.mkdir(parents=True, exist_ok=True)

    def status(state, **fields):
        write(report / "status.json", dict(state=state, updated_at_utc=now(), pid=os.getpid(), **fields))

    try:
        status("running", phase="verify")
        source = ROOT.parent / "vkr/results/ortsnetz_intake_v1/intake.json"
        expected = read(source)["archive"]["sha256"]
        if digest_file(data / "dataset.zip") != expected:
            raise ValueError("Archive changed since intake")
        results = []
        panels = []
        with zipfile.ZipFile(data / "dataset.zip") as archive:
            candidates = candidate_meters(read_member(archive, "metadata.csv"))
            for k, row in enumerate(candidates.itertuples(index=False), 1):
                series, export = load_hourly(archive, row.meter)
                values = row._asdict() | {"export_quarters": export}
                for name, window in REGIMES.items():
                    share, hours = coverage(series, window)
                    values[f"{name}_coverage"] = share
                    values[f"{name}_hours"] = hours
                values["eligible_winter"] = bool(values["ripple_winter_coverage"] >= .95
                                                 and values["pilot_winter_coverage"] >= .95 and export < 10)
                results.append(values)
                if not row.reserved and values["eligible_winter"]:
                    panels.append(series.dropna().reset_index().assign(meter=row.meter))
                if k % 20 == 0:
                    print(f"Audited {k}/{len(candidates)} meters", flush=True)
                    status("running", phase="coverage", checked=k, total=len(candidates))
        frame = pd.DataFrame(results)
        frame.to_csv(report / "cohort.csv", index=False)
        if panels:
            path = data / "development_hourly.parquet"
            partial = path.with_suffix(".partial")
            pd.concat(panels, ignore_index=True).to_parquet(partial, index=False, compression="zstd")
            partial.replace(path)
        cohorts = frame.groupby(["scheme", "reserved"]).eligible_winter.agg(["size", "sum"]).reset_index()
        cohorts = cohorts.rename(columns={"size": "metadata_candidates", "sum": "eligible_winter"})
        write(report / "summary.json", dict(
            archive_sha256=expected, periods={k: list(v) for k, v in REGIMES.items()},
            cohort=cohorts.to_dict("records"), model_fits=0, development_panel_sha256=digest_file(path) if panels else None))
        status("complete", meters=len(frame), eligible_winter=int(frame.eligible_winter.sum()))
        print("COMPLETE", flush=True)
    except BaseException as exc:
        status("failed", error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
