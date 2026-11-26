"""Fetch the pinned OrtsNetz archive and audit its meter and regime metadata."""
import os
from pathlib import Path, PurePosixPath
import sys
import traceback
import zipfile

import pandas as pd
import requests

from fetch_research_data import download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import digest_file, now, write

RUN = "ortsnetz_intake_v1"
PUBLISHER = "https://zenodo.org/records/21398769"
ARCHIVE_URL = PUBLISHER + "/files/dataset.zip?download=1"
EXPECTED_SIZE = 904206916
EXPECTED_MD5 = "dd40d5e24aee2a3563bc36285b463dbd"
STATION_API = ("https://data.geo.admin.ch/api/stac/v1/collections/"
               "ch.meteoschweiz.ogd-smn/items/klo")


def read_member(archive, filename):
    members = [m for m in archive.namelist() if PurePosixPath(m).name == filename]
    if len(members) != 1:
        raise ValueError(f"Expected one archive member named {filename}")
    with archive.open(members[0]) as stream:
        return pd.read_csv(stream, sep=";")


def main():
    data = ROOT / "data/ortsnetz"
    report = ROOT.parent / "vkr/results" / RUN
    data.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)

    def status(state, **fields):
        write(report / "status.json", dict(state=state, pid=os.getpid(), updated_at_utc=now(), **fields))

    try:
        status("running", phase="download")
        path = data / "dataset.zip"
        source = download(ARCHIVE_URL, path, EXPECTED_SIZE, EXPECTED_MD5, max_bytes=EXPECTED_SIZE)
        if source["bytes"] != EXPECTED_SIZE or source["md5"] != EXPECTED_MD5:
            raise ValueError("Archive differs from pinned release")
        status("running", phase="schema")
        with zipfile.ZipFile(path) as archive:
            meta = read_member(archive, "metadata.csv")
            tariffs = read_member(archive, "tariff_data.csv")
            names = {PurePosixPath(n).stem for n in archive.namelist()
                     if "smart_meter_data" in PurePosixPath(n).parts and n.endswith(".csv")}
            if (len(meta) != 2447 or not meta["0_meter_id"].is_unique
                    or names != set(meta["0_meter_id"].astype(str))):
                raise ValueError("Meter files disagree with the published catalogue")
            dates = pd.to_datetime(tariffs.timestamp_utc, utc=True, errors="raise")
            if (not dates.is_unique or not dates.is_monotonic_increasing
                    or not dates.diff().dropna().eq(pd.Timedelta(minutes=15)).all()):
                raise ValueError("Unexpected tariff time grid")
        groups = meta.groupby(["0_installation_type", "2_grid_tariff", "2_wh_control",
                               "2_hp_control", "2_ev_control"], dropna=False).size().reset_index(name="meters")
        groups.to_csv(report / "meter_groups.csv", index=False)
        controlled = meta["2_wh_control"].eq(True) | meta["2_hp_control"].eq(True)
        types = meta["0_installation_type"].value_counts(dropna=False).to_dict()
        clocks = dict(first=dates.min().isoformat(), last=dates.max().isoformat(), rows=len(dates))
        info = dict(dataset=PUBLISHER, archive=source, meters=len(meta), controlled_meter_flags=int(controlled.sum()),
                    meter_types=types, tariff_grid=clocks,
                    controlled_tariff_counts=meta.loc[controlled, "2_grid_tariff"].fillna("missing").value_counts().to_dict(),
                    raw_meter_observations_read=0, model_fits=0)
        write(report / "intake.json", info)
        print(f"{len(meta)} meter files, {controlled.sum()} meters marked for heat/water control", flush=True)
        status("running", phase="weather")
        try:
            response = requests.get(STATION_API, timeout=(10, 20))
            response.raise_for_status()
            assets = response.json()["assets"]
            selected = [(name, info["href"]) for name, info in assets.items()
                        if "_h_historical_2020-" in name and name.endswith(".csv")]
            if len(selected) != 1:
                raise ValueError("Cannot identify single hourly KLO archive for 2023–24")
            name, url = selected[0]
            source_weather = download(url, data / name, max_bytes=100_000_000)
            weather = pd.read_csv(data / name, sep=";", usecols=["reference_timestamp", "tre200h0"])
            weather["timestamp_utc"] = pd.to_datetime(weather.reference_timestamp, dayfirst=True, utc=True)
            weather = weather[weather.timestamp_utc.dt.year.isin([2023, 2024])]
            weather = weather[["timestamp_utc", "tre200h0"]].sort_values("timestamp_utc")
            weather = weather.rename(columns={"tre200h0": "temperature_c"})
            if not weather.timestamp_utc.is_unique or weather.temperature_c.notna().sum() < 17000:
                raise ValueError("Kloten weather coverage is insufficient")
            weather_file = data / "weather_klo_2023_2024.parquet"
            weather.to_parquet(weather_file, index=False)
            info["weather"] = dict(source=source_weather, valid=int(weather.temperature_c.notna().sum()),
                                   parquet_sha256=digest_file(weather_file))
        except (requests.RequestException, KeyError, ValueError) as exc:
            info["weather_pending"] = str(exc)
            print(f"Weather station data require a separate check: {exc}", flush=True)
        write(report / "intake.json", info)
        status("complete", meters=len(meta), weather_ready="weather" in info)
        print("COMPLETE", flush=True)
    except BaseException as exc:
        status("failed", error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
