"""Fetch and validate the official iFlex files before the tariff-shift pilot."""
import hashlib
import msvcrt
import os
from pathlib import Path
import sys
import time
import traceback
from urllib.parse import quote

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import digest_file, now, write


ID = "iflex_intake_v1"
RECORD = "8248802"
FILES = {
    "experiment_days.csv": ("c056a53c7e9a1658252f0ee4cdcd3606", 7733),
    "price_signals.csv": ("30a2e389bea7ed262d4471d58d6c513f", 5513),
    "participants.csv": ("944350f912d64a8f04c919214da58d26", 790749),
    "iFlex dataset.RData": ("7547c0931b0cda997609d9e7df70fdd2", 40332391),
    "data_hourly.csv": ("8cf5a5cacb1f30ef74c1d6a70a7e8d97", 1056579079),
}
HOURLY = ["ID", "From", "Date", "Hour", "Participation_Phase", "Demand_kWh",
          "Price_signal", "Experiment_price_NOK_kWh", "Temperature"]


def source_matches(path, expected, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "md5").hexdigest() == expected


def fetch(folder, name):
    path = folder / name
    expected, size = FILES[name]
    if source_matches(path, expected, size):
        return path
    temporary = path.with_name(path.name + ".partial")
    key = quote(name, safe="")
    urls = [f"https://zenodo.org/records/{RECORD}/files/{key}?download=1",
            f"https://zenodo.org/api/records/{RECORD}/files/{key}/content"]
    for attempt in range(4):
        try:
            with requests.get(urls[attempt % len(urls)], timeout=(12, 45), stream=True) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    amount = 0
                    for chunk in response.iter_content(1024 * 1024):
                        amount += len(chunk)
                        if amount > size:
                            raise ValueError(f"Unexpected response size for {name}")
                        output.write(chunk)
            if not source_matches(temporary, expected, size):
                raise ValueError(f"Publisher checksum mismatch: {name}")
            temporary.replace(path)
            return path
        except (requests.RequestException, ValueError) as exc:
            print(f"{name}, attempt {attempt + 1}: {type(exc).__name__}", flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Download did not complete: {name}")


def compact_chunks(path):
    sys.path.insert(0, str(ROOT.parent / ".tools/iflex_parser"))
    import pyreadr
    from pyreadr.custom_errors import LibrdataError, PyreadrError

    try:
        catalog = pyreadr.list_objects(str(path))
        names = [item["object_name"] for item in catalog
                 if set(HOURLY).issubset(item.get("columns") or [])]
        if len(names) != 1:
            raise ValueError(f"Cannot identify hourly table in compact export: {catalog}")
        table = pyreadr.read_r(str(path), use_objects=names)[names[0]]
    except (LibrdataError, PyreadrError) as exc:
        raise ValueError(f"Unsupported RData object: {exc}") from exc
    return (table.iloc[start:start + 250000][HOURLY] for start in range(0, len(table), 250000))


def convert(chunks, path, participants, status):
    temp = path.with_suffix(".partial")
    schema = pa.schema([
        ("ID", pa.string()), ("From", pa.timestamp("ns", tz="UTC")), ("Date", pa.date32()),
        ("Hour", pa.int8()), ("Participation_Phase", pa.string()), ("Demand_kWh", pa.float64()),
        ("Price_signal", pa.string()), ("Experiment_price_NOK_kWh", pa.float64()),
        ("Temperature", pa.float64()),
    ])
    counts = {}
    coverage = {}
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for index, chunk in enumerate(chunks, 1):
            frame = chunk.copy()
            for col in ["ID", "Participation_Phase", "Price_signal"]:
                frame[col] = frame[col].astype("string")
            frame["From"] = pd.to_datetime(frame["From"], utc=True)
            frame["Date"] = pd.to_datetime(frame["Date"]).dt.date
            frame["Hour"] = pd.to_numeric(frame["Hour"], errors="raise").astype("int8")
            if not frame.Hour.between(1, 24).all() or not frame.ID.isin(participants).all():
                raise ValueError("Unexpected hour labels or participant IDs")
            for col in ["Demand_kWh", "Experiment_price_NOK_kWh", "Temperature"]:
                frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float64")
            if frame[["From", "Date", "ID", "Participation_Phase"]].isna().any().any():
                raise ValueError("Null hourly index fields")
            for phase, part in frame.groupby("Participation_Phase"):
                item = coverage.setdefault(str(phase), {"households": set(), "first": part.Date.min(),
                                                       "last": part.Date.max(), "missing_demand": 0,
                                                       "negative_demand": 0, "price_labeled_rows": 0})
                item["households"].update(part.ID.unique())
                item["first"] = min(item["first"], part.Date.min())
                item["last"] = max(item["last"], part.Date.max())
                item["missing_demand"] += int(part.Demand_kWh.isna().sum())
                item["negative_demand"] += int(part.Demand_kWh.lt(0).sum())
                item["price_labeled_rows"] += int(part.Price_signal.notna().sum())
                counts[str(phase)] = counts.get(str(phase), 0) + len(part)
            writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
            if index % 8 == 0:
                status("running", phase="convert", rows=sum(counts.values()))
    if not counts or sum(counts.values()) < 1000000:
        raise ValueError("Hourly table is unexpectedly small")
    temp.replace(path)
    return {phase: dict(item, households=len(item["households"]), first=str(item["first"]),
                        last=str(item["last"]), rows=counts[phase]) for phase, item in coverage.items()}


def main():
    source = ROOT / "data/iflex"
    run = ROOT / "runs" / ID
    report = ROOT.parent / "vkr/results" / ID
    for folder in (source, run, report):
        folder.mkdir(parents=True, exist_ok=True)

    def status(state, **details):
        write(report / "status.json", dict(state=state, updated_at_utc=now(),
                                          pid=os.getpid(), **details))

    with (run / "coordinator.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            paths = {}
            for name in list(FILES)[:4]:
                status("running", phase="download", file=name)
                paths[name] = fetch(source, name)
                print(f"Verified {name}", flush=True)
            people = pd.read_csv(paths["participants.csv"], dtype={"ID": "string"})
            if not people.ID.is_unique:
                raise ValueError("Duplicate participant IDs")
            days = pd.read_csv(paths["experiment_days.csv"])
            signals = pd.read_csv(paths["price_signals.csv"])
            if not signals.groupby("Price_signal").Hour.apply(
                    lambda hours: set(hours) == set(range(1, 25)) and len(hours) == 24).all():
                raise ValueError("Price profile is missing some hours")
            hourly = source / "hourly.parquet"
            status("running", phase="convert", source="RData")
            try:
                coverage = convert(compact_chunks(paths["iFlex dataset.RData"]), hourly, people.ID, status)
                hourly_source = "iFlex dataset.RData"
            except (ImportError, ValueError, RuntimeError, TypeError, NotImplementedError) as exc:
                print(f"Compact export could not be used: {str(exc)[:1000]}", flush=True)
                hourly_source = "data_hourly.csv"
                status("running", phase="download", file=hourly_source)
                paths[hourly_source] = fetch(source, hourly_source)
                status("running", phase="convert", source=hourly_source)
                coverage = convert(pd.read_csv(paths[hourly_source], usecols=HOURLY, chunksize=250000,
                                               dtype={"ID": "string"}), hourly, people.ID, status)
            write(report / "intake.json", dict(
                doi=f"10.5281/zenodo.{RECORD}", source_used=hourly_source,
                inputs={name: dict(md5=FILES[name][0], sha256=digest_file(path)) for name, path in paths.items()},
                prepared_sha256=digest_file(hourly), phases=coverage, event_rows=len(days),
                event_columns=list(days.columns), price_profiles=signals.Price_signal.nunique(),
                participant_rows=len(people), model_fits=0))
            status("complete", rows=sum(item["rows"] for item in coverage.values()))
            print("COMPLETE", flush=True)
        except BaseException as exc:
            status("failed", error=str(exc))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
