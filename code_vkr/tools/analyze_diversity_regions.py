"""Post-hoc regional breakdown of saved errors; zero fits or predictions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vkr_energy.study.common import read, write, digest_file, now


def main():
    run = ROOT / "runs/source_diversity_v1"
    output = ROOT.parent / "vkr/results/source_diversity_v1/regional_diagnostic"
    manifest = read(run / "prepared/manifest.json")
    metadata = pd.read_csv(ROOT / "data/bdg2/metadata/metadata.csv")
    zones = metadata.groupby("site_id").timezone.first()
    regions = {}
    for site in manifest["sites"]:
        zone = str(zones.loc[site])
        if zone.startswith("Europe/"):
            regions[site] = "Europe"
        elif zone.startswith(("US/", "America/", "Canada/")):
            regions[site] = "North America"
        else:
            raise ValueError("Unsupported geographic label: " + zone)
    pieces, fingerprints = [], {}
    for case in manifest["cases"]:
        if case["source_count"] != 3:
            continue
        for seed in (11, 29):
            path = run / "evaluations" / f"fit__{case['key']}__s{seed}.csv"
            expected = read(path.with_suffix(".json"))["stats_sha256"]
            if digest_file(path) != expected:
                raise ValueError("Saved statistics changed")
            fingerprints[path.name] = expected
            frame = pd.read_csv(path)
            frame = frame[(frame.method == "lightgbm") & (frame.lead_hour == 0)]
            for site in manifest["sites"]:
                if regions[site] != "Europe" or site in case["sources"]:
                    continue
                selected = frame[frame.site_id == site].copy()
                selected["condition"] = "other_european_source" if any(regions[s] == "Europe" for s in case["sources"]) else "north_america_only"
                selected["sources"] = ",".join(case["sources"])
                pieces.append(selected)
    raw = pd.concat(pieces, ignore_index=True)
    members = raw.groupby(["site_id", "building_id", "condition", "seed"]).case.nunique()
    if not (members == 3).all():
        raise ValueError("Expected three portfolios in each regional condition")
    columns = ["n", "sum_y", "sum_abs"]
    by_building = raw.groupby(["site_id", "building_id", "condition", "seed"])[columns].mean().reset_index()
    known = by_building[by_building.condition == "other_european_source"].set_index(["site_id", "building_id", "seed"]).sort_index()
    unknown = by_building[by_building.condition == "north_america_only"].set_index(["site_id", "building_id", "seed"]).sort_index()
    if not known.index.equals(unknown.index):
        raise ValueError("Regional building sets differ")
    np.testing.assert_allclose(known[["n", "sum_y"]], unknown[["n", "sum_y"]], rtol=1e-12, atol=1e-7)
    average = by_building.groupby(["site_id", "building_id", "condition"])[columns].mean().reset_index()
    sites = average.groupby(["site_id", "condition"])[columns].sum().reset_index()
    seeds = by_building.groupby(["site_id", "condition", "seed"])[columns].sum().reset_index()
    cases = raw.groupby(["site_id", "condition", "case", "sources", "seed"])[columns].sum().reset_index()
    summary = average.groupby("condition")[columns].sum().reset_index()
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("by_site", sites), ("by_seed", seeds), ("by_portfolio", cases), ("summary", summary)):
        frame["wape_pct"] = 100 * frame.sum_abs / frame.sum_y
        frame["mae_kwh"] = frame.sum_abs / frame.n
        frame.to_csv(output / (name + ".csv"), index=False)
    lines = ["# Разведочный региональный разбор сохранённых ошибок", "", "Дата разбора: 14 ноября 2026 года. Обучения и предсказания не выполнялись.", "",
             "Европейская тестовая площадка отсутствует среди источников в обоих условиях. Сравниваются тройки только из Северной Америки и тройки, содержащие другую европейскую площадку. По три портфеля в каждом условии, два seed, одинаковые тестовые здания/часы, по 150 исходных зданий и 180 тысяч строк. Усредняются ошибки, не прогнозы.", ""]
    for site, frame in sites.groupby("site_id"):
        a = frame[frame.condition == "other_european_source"].iloc[0]
        b = frame[frame.condition == "north_america_only"].iloc[0]
        lines.append(f"- {site}: другая европейская площадка среди источников {a.wape_pct:.3f}%; только Северная Америка {b.wape_pct:.3f}%; разница {b.wape_pct-a.wape_pct:+.3f} п.п.")
    lines += ["", "Это post-hoc срез уже исследованного набора. Он формирует гипотезу, не подтверждает новый метод или причинное влияние региона: состав зданий, другие свойства источников и выбранные настройки различаются. Эффект сосредоточен на Lamb, на Robin/Wolf выраженного ухудшения нет. Два seed и пересекающиеся портфели не являются независимыми региональными повторениями. Для обратного переноса в сохранённых тройках нет портфеля только из трёх европейских площадок.", "",
              "Следующий обоснованный шаг — аудит показаний, абсолютных ошибок и режимов Lamb, затем отдельный зафиксированный протокол регионального переноса при подтверждении содержательной причины. Это уточнение исследовательского сценария, а не продолжение перебора числа источников."]
    (output / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(output / "provenance.json", dict(script_sha256=digest_file(__file__), evaluation_hashes=fingerprints,
                                           regions=regions, fits=0, post_hoc=True, created_at_utc=now()))
    print(sites[["site_id", "condition", "wape_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
