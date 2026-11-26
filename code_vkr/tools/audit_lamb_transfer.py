"""Audit the localized regional effect using saved forecasts and original readings."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import read, write, digest_file, now


def totals(frame, error_column):
    return dict(rows=len(frame), buildings=frame.building_id.nunique(), mae_kwh=float(frame[error_column].mean()),
                wape_pct=float(100 * frame[error_column].sum() / frame.y.sum()))


def main():
    run = ROOT / "runs/source_diversity_v1"
    manifest = read(run / "prepared/manifest.json")
    output = ROOT.parent / "vkr/results/research_reset_v1/lamb_audit"
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(ROOT / "data/bdg2/metadata/metadata.csv").set_index("building_id")
    zones = metadata.groupby("site_id").timezone.first().to_dict()
    pieces, fingerprints = [], {}
    reference = None
    for case in manifest["cases"]:
        if case["source_count"] != 3 or "Lamb" in case["sources"]:
            continue
        condition = "europe_available" if any(str(zones[s]).startswith("Europe/") for s in case["sources"]) else "north_america_only"
        for seed in (11, 29):
            path = run / "predictions" / f"fit__{case['key']}__s{seed}.parquet"
            receipt = read(run / "evaluations" / (path.stem + ".json"))
            if digest_file(path) != receipt["predictions_sha256"]:
                raise ValueError("Forecast archive changed")
            fingerprints[path.name] = receipt["predictions_sha256"]
            frame = pd.read_parquet(path, filters=[("site_id", "==", "Lamb")])
            frame = frame.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
            if reference is None:
                reference = frame.copy()
            pd.testing.assert_frame_equal(frame[["building_id", "timestamp", "y"]], reference[["building_id", "timestamp", "y"]])
            current = frame[["building_id", "timestamp"]].copy()
            current["absolute_error"] = np.abs(frame.lightgbm - frame.y)
            current["signed_error"] = frame.lightgbm - frame.y
            current["condition"], current["case"], current["seed"] = condition, case["key"], seed
            pieces.append(current)
    raw = pd.concat(pieces, ignore_index=True)
    if not (raw.groupby(["building_id", "timestamp", "condition"]).size() == 6).all():
        raise ValueError("Incomplete regional memberships")
    hourly = raw.groupby(["building_id", "timestamp", "condition"])[["absolute_error", "signed_error"]].mean().unstack("condition")
    hourly.columns = [a + "_" + b for a, b in hourly.columns]
    frame = reference.merge(hourly.reset_index(), on=["building_id", "timestamp"], validate="one_to_one")
    frame["extra_absolute_error"] = frame.absolute_error_north_america_only - frame.absolute_error_europe_available
    source = Path(manifest["reference_root"])
    features = pd.read_parquet(source / "prepared/h24_test_Lamb.parquet", columns=["building_id", "timestamp", "scale", "scaled_load_std_24", "scaled_load_diff_1"])
    frame = frame.merge(features, on=["building_id", "timestamp"], how="left", validate="one_to_one")
    if frame.scale.isna().any():
        raise ValueError("Missing causal features")
    for name in ("persistence_1", "persistence_day", "persistence_week", "persistence_day_week"):
        frame["error_" + name] = np.abs(frame[name] - frame.y)
    # Direct agreement with both original raw and cleaned readings on evaluated hours.
    ids = sorted(frame.building_id.unique())
    checks = []
    for kind, file in (("raw", "raw/electricity.csv"), ("cleaned", "cleaned/electricity_cleaned.csv")):
        path = ROOT / "data/bdg2/meters" / file
        data = pd.read_csv(path, usecols=lambda c: c in set(ids) or c == "timestamp", index_col=0)
        # Published BDG2 timestamp column may have an unnamed CSV index.
        if not set(ids).issubset(data.columns):
            data = pd.read_csv(path, index_col=0)[ids]
        data.index = pd.to_datetime(data.index)
        for building, group in frame.groupby("building_id"):
            observed = data[building].reindex(pd.DatetimeIndex(group.timestamp)).to_numpy(dtype=float)
            checks.append(dict(kind=kind, building_id=building, rows=len(group), missing=int(np.isnan(observed).sum()),
                               changed=int((~np.isclose(observed, group.y, rtol=1e-9, atol=1e-8, equal_nan=False)).sum()),
                               nonpositive=int((observed <= 0).sum())))
    pd.DataFrame(checks).to_csv(output / "raw_cleaned_agreement.csv", index=False)
    error_columns = ["absolute_error_europe_available", "absolute_error_north_america_only"] + ["error_" + name for name in ("persistence_1", "persistence_day", "persistence_week", "persistence_day_week")]
    buildings = []
    for building, group in frame.groupby("building_id"):
        row = dict(building_id=building, mean_kwh=float(group.y.mean()), minimum_kwh=float(group.y.min()),
                   zero_hours=int((group.y == 0).sum()), low_relative_hours=int((group.y / group.scale < .1).sum()),
                   extra_error_kwh=float(group.extra_absolute_error.sum()), area_sqm=float(metadata.loc[building, "sqm"]))
        for column in error_columns:
            row[column + "_wape"] = 100 * group[column].sum() / group.y.sum()
        buildings.append(row)
    by_building = pd.DataFrame(buildings).sort_values("extra_error_kwh", ascending=False)
    by_building["share_extra_error_pct"] = 100 * by_building.extra_error_kwh / by_building.extra_error_kwh.sum()
    by_building.to_csv(output / "by_building.csv", index=False)
    labels = dict(quarter="Q" + frame.timestamp.dt.quarter.astype(str),
                  day_type=np.where(frame.timestamp.dt.dayofweek >= 5, "weekend", "weekday"),
                  volatility=np.where(frame.scaled_load_std_24 < .1, "low", np.where(frame.scaled_load_std_24 < .3, "medium", "high")),
                  target_change_retrospective=np.where(np.abs(frame.y - frame.persistence_1) / frame.scale >= .2, "large", "small"))
    regimes = []
    for family, label in labels.items():
        for value, group in frame.groupby(label):
            row = dict(family=family, regime=value, rows=len(group), buildings=group.building_id.nunique(), extra_error_kwh=float(group.extra_absolute_error.sum()))
            for column in error_columns:
                row[column + "_wape"] = 100 * group[column].sum() / group.y.sum()
            regimes.append(row)
    pd.DataFrame(regimes).to_csv(output / "regimes.csv", index=False)
    sensitivity = []
    for remove in (0, 1, 3):
        kept = frame[~frame.building_id.isin(by_building.building_id.iloc[:remove])]
        for column in error_columns:
            sensitivity.append(dict(removed_top_buildings=remove, method=column, **totals(kept, column)))
    pd.DataFrame(sensitivity).to_csv(output / "sensitivity.csv", index=False)
    lines = ["# Аудит локального сбоя Lamb", "", "Сохранённые прогнозы, без обучения. Разбор исследовательский: он не заменяет независимую проверку гипотезы.", ""]
    for column in error_columns:
        result = totals(frame, column)
        lines.append(f"- {column}: WAPE {result['wape_pct']:.3f}%, MAE {result['mae_kwh']:.3f} кВт·ч.")
    lines += ["", f"Дополнительная абсолютная ошибка положительна у {int((by_building.extra_error_kwh > 0).sum())}/{len(by_building)} зданий. Доля первого здания в суммарной дополнительной ошибке — {by_building.share_extra_error_pct.iloc[0]:.1f}%, первых трёх — {by_building.share_extra_error_pct.iloc[:3].sum():.1f}%.",
              f"Тестовых часов с нулевой целью: {int((frame.y == 0).sum())}/{len(frame)}. Сравнение сырых и очищенных показаний сохранено отдельно; правила чувствительности не меняют основной тест.", "",
              "target_change_retrospective использует фактическое будущее только для описания ошибок. Перенос между регионами смешивает свойства зданий, источников и выбранные настройки; причинное влияние географии не установлено."]
    (output / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(output / "provenance.json", dict(script_sha256=digest_file(__file__), prediction_hashes=fingerprints, fits=0, created_at_utc=now()))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
