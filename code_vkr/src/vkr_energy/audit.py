"""Descriptive BDG2 survey. This inspects outcomes; it is not a blind test."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

METERS = ("electricity", "chilledwater", "hotwater", "steam", "gas", "water", "irrigation", "solar")
ENERGY_METERS = set(METERS) - {"water", "irrigation"}


def longest_run(mask):
    """Longest contiguous True run; empty input has length zero."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def read_meter(root, meter, cleaned):
    name = f"cleaned/{meter}_cleaned.csv" if cleaned else f"raw/{meter}.csv"
    frame = pd.read_csv(root / "meters" / name, index_col=0)
    frame.index = pd.to_datetime(frame.index, errors="raise")
    frame.index.name = "timestamp"
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Duplicate or unsorted timestamps: {name}")
    expected = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    if not frame.index.equals(expected):
        raise ValueError(f"Unexpected BDG2 hourly time grid: {name}")
    return frame


def survey(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(root / "metadata/metadata.csv")
    if metadata.building_id.duplicated().any():
        raise ValueError("Nonunique building metadata")
    metadata = metadata.set_index("building_id", drop=False)
    weather = pd.read_csv(root / "weather/weather.csv")
    weather["timestamp"] = pd.to_datetime(weather.timestamp)
    if weather.duplicated(["site_id", "timestamp"]).any():
        raise ValueError("Nonunique weather join keys")
    meta_features = []
    for column in metadata:
        role = "candidate"
        reason = "Availability and usefulness must be checked inside source folds"
        if column in {"building_id", "site_id", "building_id_kaggle", "site_id_kaggle"}:
            role, reason = "identifier", "Join/split keys, excluded from the initial model"
        elif column in {"eui", "site_eui", "source_eui", "energystarscore", "rating", "leed_level"}:
            role, reason = "excluded_initially", "Potential outcome-derived or retrospective rating; provenance/time not verified"
        elif column in METERS:
            role, reason = "meter_presence", "Missing means meter absent, not missing predictor measurement"
        meta_features.append(dict(feature=column, missing_fraction=float(metadata[column].isna().mean()),
                                  unique_nonmissing=int(metadata[column].nunique()), role=role, reason=reason))
    pd.DataFrame(meta_features).to_csv(output / "metadata_features.csv", index=False)
    weather_rows, weather_features = [], []
    for site in sorted(metadata.site_id.unique()):
        w = weather[weather.site_id == site].set_index("timestamp")
        for year in [2016, 2017]:
            grid = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
            aligned = w.reindex(grid)
            row = dict(site_id=site, year=year, expected_hours=len(grid), weather_rows=int((w.index.year == year).sum()))
            for col in weather.columns.difference(["site_id", "timestamp"]):
                row[col + "_coverage"] = float(aligned[col].notna().mean())
            weather_rows.append(row)
    for column in weather.columns.difference(["site_id", "timestamp"]):
        weather_features.append(dict(feature=column, missing_fraction=float(weather[column].isna().mean()),
                                     negative_count=int((weather[column] < 0).sum())))
    wsummary = pd.DataFrame(weather_rows)
    wsummary.to_csv(output / "weather_by_site_year.csv", index=False)
    pd.DataFrame(weather_features).to_csv(output / "weather_features.csv", index=False)
    rows, meter_rows, monthly = [], [], []
    for meter in METERS:
        print("survey", meter, flush=True)
        raw, clean = read_meter(root, meter, False), read_meter(root, meter, True)
        if not raw.columns.equals(clean.columns) or not raw.index.equals(clean.index):
            raise ValueError(f"Raw/clean alignment mismatch: {meter}")
        if not set(raw.columns) <= set(metadata.index):
            raise ValueError(f"Missing metadata: {meter}")
        a, b = raw.to_numpy(), clean.to_numpy()
        valid_a, valid_b = np.isfinite(a), np.isfinite(b)
        changed = valid_a & valid_b & (a != b)
        substantive_changed = valid_a & valid_b & ~np.isclose(a, b, rtol=1e-10, atol=1e-8, equal_nan=True)
        introduced = ~valid_a & valid_b
        removed = valid_a & ~valid_b
        meter_rows.append(dict(meter=meter, kind="energy" if meter in ENERGY_METERS else "volume",
                               unit="kWh" if meter in ENERGY_METERS else "litre", buildings=len(raw.columns),
                               sites=int(metadata.loc[raw.columns, "site_id"].nunique()), hours=len(raw),
                               cells=int(a.size), raw_valid=int(valid_a.sum()), clean_valid=int(valid_b.sum()),
                               removed_by_cleaning=int(removed.sum()), changed_retained_values=int(changed.sum()),
                               retained_values_notclose=int(substantive_changed.sum()),
                               max_retained_abs_difference=float(np.max(np.abs(a[valid_a & valid_b] - b[valid_a & valid_b]), initial=0.)),
                               introduced_by_cleaning=int(introduced.sum()), raw_zero=int((a == 0).sum()),
                               clean_zero=int((b == 0).sum()), raw_negative=int((a < 0).sum()), clean_negative=int((b < 0).sum())))
        # Record per-building quality rather than silently removing difficult domains.
        for j, building in enumerate(raw.columns):
            m = metadata.loc[building]
            av, bv = a[:, j], b[:, j]
            record = dict(building_id=building, site_id=m.site_id, primaryspaceusage=m.primaryspaceusage,
                          sqm=float(m.sqm), meter=meter, raw_coverage=float(valid_a[:, j].mean()),
                          clean_coverage=float(valid_b[:, j].mean()), raw_zero_fraction=float(np.mean(av == 0)),
                          clean_negative_count=int(np.sum(bv < 0)), removed_count=int(removed[:, j].sum()),
                          clean_max_missing_hours=longest_run(~valid_b[:, j]),
                          raw_max_zero_hours=longest_run(av == 0),
                          clean_median=float(np.nanmedian(bv)) if valid_b[:, j].any() else None,
                          clean_p99=float(np.nanquantile(bv, .99)) if valid_b[:, j].any() else None)
            for year in [2016, 2017]:
                mask = raw.index.year == year
                record[f"clean_coverage_{year}"] = float(valid_b[mask, j].mean())
                record[f"clean_max_missing_hours_{year}"] = longest_run(~valid_b[mask, j])
            rows.append(record)
        for period, positions in pd.Series(np.arange(len(clean)), index=clean.index).groupby(clean.index.to_period("M")):
            mask = np.asarray(positions)
            for site, group in metadata.loc[raw.columns].groupby("site_id"):
                columns = raw.columns.get_indexer(group.index)
                cells = np.ix_(mask, columns)
                monthly.append(dict(meter=meter, site_id=site, month=str(period), buildings=len(columns),
                                    expected_cells=int(len(mask) * len(columns)), raw_valid=int(valid_a[cells].sum()),
                                    clean_valid=int(valid_b[cells].sum())))
        del raw, clean, a, b, valid_a, valid_b, changed, introduced, removed
    quality = pd.DataFrame(rows)
    quality.to_csv(output / "building_quality.csv", index=False)
    meters = pd.DataFrame(meter_rows)
    meters.to_csv(output / "meter_summary.csv", index=False)
    pd.DataFrame(monthly).to_csv(output / "monthly_coverage.csv", index=False)
    electricity = quality[quality.meter == "electricity"].copy()
    sensitivity = []
    for threshold in [.8, .9, .95, .98]:
        good = electricity[(electricity.sqm > 0) & (electricity.clean_negative_count == 0) &
                           (electricity.clean_coverage_2016 >= threshold) & (electricity.clean_coverage_2017 >= threshold)]
        sensitivity.append(dict(min_annual_coverage=threshold, buildings=len(good), sites=good.site_id.nunique(),
                                potential_hours=int(len(good) * 17544),
                                by_site=good.groupby("site_id").size().to_dict()))
    site_rows = []
    for site, group in electricity.groupby("site_id"):
        site_rows.append(dict(site_id=site, electricity_buildings=len(group),
                              median_clean_coverage=float(group.clean_coverage.median()),
                              eligible_90=int(((group.clean_coverage_2016 >= .9) & (group.clean_coverage_2017 >= .9) & (group.sqm > 0) & (group.clean_negative_count == 0)).sum()),
                              eligible_95=int(((group.clean_coverage_2016 >= .95) & (group.clean_coverage_2017 >= .95) & (group.sqm > 0) & (group.clean_negative_count == 0)).sum())))
    pd.DataFrame(site_rows).to_csv(output / "electricity_sites.csv", index=False)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    summary = dict(commit=manifest["commit"], metadata_buildings=len(metadata), metadata_sites=metadata.site_id.nunique(),
                   metadata_columns=len(metadata.columns), weather_rows=len(weather),
                   downloaded_bytes=sum(f["bytes"] for f in manifest["files"]),
                   meter_summary=meter_rows, electricity_sensitivity=sensitivity,
                   exposure="Descriptive inspection of 2016 and 2017 outcomes across all sites. These data were not kept blind during dataset selection.",
                   cleaned_caveat="Official S-H-ESD/zero screening is not established as causal online preprocessing. Cleaned results alone cannot establish deployment forecasting performance.",
                   timezone="Hourly local standard time; DST ignored per upstream documentation.",
                   source_manifest_sha256=sha256((root / "manifest.json").read_bytes()).hexdigest())
    (output / "survey.json").write_text(json.dumps(summary, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding="utf-8")
    return summary
