from pathlib import Path
import numpy as np
import pandas as pd
from ..baselines.metrics import SUMS, derive
from ..baselines.report import aggregate
from ..study.common import read, write, digest, digest_file, now


def matched_comparison(frame, left, right, keys, config):
    a = frame[frame.scope == left].drop(columns="scope")
    b = frame[frame.scope == right].drop(columns="scope")
    result = a.merge(b, on=keys, suffixes=("_left", "_right"), validate="one_to_one")
    if len(result) != len(a) or len(result) != len(b):
        raise ValueError("Incomplete diversity comparison")
    np.testing.assert_allclose(result.n_left, result.n_right, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.sum_y_left, result.sum_y_right, rtol=1e-12, atol=1e-6)
    result["difference_pp"] = result.wape_pct_left - result.wape_pct_right
    result["relative_increase_pct"] = 100 * (result.mae_kwh_left / result.mae_kwh_right.where(result.mae_kwh_right > 1e-12) - 1)
    result["large_gap"] = (result.difference_pp >= config["large_gap_pp"]) & (result.relative_increase_pct >= config["large_gap_relative_pct"])
    return result


def reference_statistics(manifest, target_keys):
    source = Path(manifest["reference_root"])
    if digest_file(source / "final_protocol.json") != manifest["reference_gate_sha256"]:
        raise ValueError("Reference final gate changed")
    rows = []
    for task in read(source / "final_protocol.json")["jobs"]:
        if task["axis"] != "site" or task["horizon"] != 24 or task["condition"] != "unseen":
            continue
        path = source / "evaluations" / (task["key"] + ".csv")
        receipt = read(path.with_suffix(".json"))
        if digest_file(path) != receipt["stats_sha256"]:
            raise ValueError("Reference statistics changed")
        predictions = source / "predictions" / (task["key"] + ".parquet")
        if digest_file(predictions) != receipt["prediction_sha256"]:
            raise ValueError("Reference predictions changed")
        keys = pd.read_parquet(predictions, columns=["building_id", "timestamp", "y"])
        if digest(keys.astype(str).values.tolist()) != target_keys[task["outer"]]:
            raise ValueError("Reference targets differ from current diversity targets")
        frame = pd.read_csv(path)
        frame = frame[frame.method == "lightgbm"].copy()
        frame["site_id"], frame["scope"], frame["partition"], frame["case"] = task["outer"], "eleven_unseen_500k_reference", -1, "old_reference"
        rows.append(frame)
    if not rows:
        raise ValueError("No complete source reference")
    return pd.concat(rows, ignore_index=True)


def aggregate_groups(frame, keys):
    return pd.DataFrame([dict(zip(keys, group if isinstance(group, tuple) else (group,)), **aggregate(part))
                         for group, part in frame.groupby(keys, observed=True)])


def summarize(run, report, manifest, gate):
    config = read(run / "config.json")
    parts, fit_rows, target_keys = [], [], {}
    for task in gate["jobs"]:
        path = run / "evaluations" / (task["key"] + ".csv")
        receipt = read(path.with_suffix(".json"))
        if digest_file(path) != receipt["stats_sha256"]:
            raise ValueError("Diversity evaluation changed")
        for site, key in receipt["target_keys"].items():
            if site in target_keys and target_keys[site] != key:
                raise ValueError("Target hours or values differ between models")
            target_keys[site] = key
        parts.append(pd.read_csv(path))
        fit = read(run / "jobs" / (task["key"] + ".json"))
        if fit["training_rows"] != manifest["final_rows"] or fit["training_buildings"] != manifest["final_buildings"]:
            raise ValueError("Final budgets differ")
        case = next(c for c in manifest["cases"] if c["key"] == task["case"])
        fit_rows.append(dict(case=case["key"], source_count=case["source_count"], seed=task["seed"],
                             rows=fit["training_rows"], buildings=fit["training_buildings"], rounds=fit["rounds"], seconds=fit["seconds"], **task["specification"]))
    raw = pd.concat(parts, ignore_index=True)
    counts = raw[raw.lead_hour == 0].groupby(["partition", "seed", "scope", "site_id", "building_id", "method"], observed=True).size()
    for scope, expected in (("three_known", 1), ("three_unseen", 3), ("eleven_unseen", 1)):
        if not (counts.xs(scope, level="scope") == expected).all():
            raise ValueError("Missing or repeated portfolio memberships")
    reference = reference_statistics(manifest, target_keys)
    raw = pd.concat([raw, reference], ignore_index=True)
    keys = ["scope", "site_id", "building_id", "method", "lead_hour"]
    averaged = raw.groupby(keys, observed=True)[SUMS].mean().reset_index()
    derive(averaged).to_csv(report / "by_building.csv", index=False)
    by_site = aggregate_groups(averaged, ["scope", "site_id", "method", "lead_hour"])
    by_site.to_csv(report / "by_site_and_lead.csv", index=False)
    main = averaged[averaged.lead_hour == 0]
    summary = aggregate_groups(main, ["scope", "method"])
    macros = by_site[by_site.lead_hour == 0].groupby(["scope", "method"]).building_nmae_pct.mean().rename("macro_site_nmae_pct").reset_index()
    summary = summary.merge(macros, on=["scope", "method"], validate="one_to_one")
    summary.to_csv(report / "summary.csv", index=False)
    comparison_keys = ["site_id", "method", "lead_hour"]
    models = by_site[by_site.method == "lightgbm"]
    matched_comparison(models, "three_unseen", "three_known", comparison_keys, config).to_csv(report / "three_source_transfer.csv", index=False)
    matched_comparison(models, "three_unseen", "eleven_unseen", comparison_keys, config).to_csv(report / "source_diversity_effect.csv", index=False)
    # Evaluate repetition separately for each partition and seed. Broad control
    # is reused, so these four checks are not independent domain replications.
    part_keys = ["partition", "seed", "scope", "site_id", "building_id", "method", "lead_hour"]
    per_partition = raw.groupby(part_keys, observed=True)[SUMS].mean().reset_index()
    narrow = per_partition[per_partition.scope.isin(["three_known", "three_unseen"])]
    broad = per_partition[per_partition.scope == "eleven_unseen"]
    replicated = []
    for partition in range(config["partitions"]):
        copy = broad.copy()
        copy["partition"] = partition
        replicated.append(copy)
    partition_stats = aggregate_groups(pd.concat([narrow] + replicated, ignore_index=True), ["partition", "seed", "scope", "site_id", "method", "lead_hour"])
    model_partition = partition_stats[(partition_stats.method == "lightgbm") & (partition_stats.lead_hour == 0)]
    check_keys = ["partition", "seed", "site_id", "method", "lead_hour"]
    transfer = matched_comparison(model_partition, "three_unseen", "three_known", check_keys, config)
    diversity = matched_comparison(model_partition, "three_unseen", "eleven_unseen", check_keys, config)
    transfer.to_csv(report / "transfer_per_partition_seed.csv", index=False)
    diversity.to_csv(report / "diversity_per_partition_seed.csv", index=False)
    repetition = transfer.groupby("site_id").large_gap.sum().rename("transfer_large_checks").to_frame()
    repetition["diversity_large_checks"] = diversity.groupby("site_id").large_gap.sum()
    repetition.to_csv(report / "repeated_effects.csv")
    pd.DataFrame(fit_rows).to_csv(report / "fits.csv", index=False)
    lines = ["# Разнообразие исходных площадок: 3 против 11", "", "Статус: завершено. Это последнее заранее ограниченное разведочное сравнение разнообразия источников в текущей постановке BDG2; новый метод не разрабатывался.", "",
             f"Прогноз всех 24 часов следующих суток; те же {len(manifest['target_plan']['target_buildings'])} новых зданий и часы, что в scenario_survey_v1. Итоговые модели используют одинаковые {manifest['final_buildings']} исходных зданий и {manifest['final_rows']:,} строк. Тестовые здания исключены из обучения и исходного подбора всех моделей.", "", "## Ошибки", ""]
    labels = dict(three_known="3 источника, знакомая площадка", three_unseen="3 источника, неизвестная площадка", eleven_unseen="11 источников, неизвестная площадка", eleven_unseen_500k_reference="Прежний сильный контроль: 11 источников, 500 тысяч строк; бюджет отличается")
    for row in summary[summary.method == "lightgbm"].itertuples():
        lines.append(f"- {labels[row.scope]}: WAPE {row.wape_pct:.3f}%, MAE {row.mae_kwh:.3f} кВт·ч, макро-NMAE площадок {row.macro_site_nmae_pct:.3f}%.")
    total_checks = config["partitions"] * len(config["final_seeds"])
    lines += ["", "## Повторяемость", "", f"Крупный разрыв: ≥{config['large_gap_pp']} п.п. WAPE и ≥{config['large_gap_relative_pct']}% относительного роста ошибки. Требование повторения — все {total_checks} комбинации двух разбиений и двух seed. Это описательный порог, не статистическая значимость.",
              f"- Перенос при трёх источниках: повторение у {int((repetition.transfer_large_checks == total_checks).sum())}/12 площадок.",
              f"- Ухудшение 3 против 11 источников при одинаковом бюджете: повторение у {int((repetition.diversity_large_checks == total_checks).sum())}/12 площадок.", "",
              "## Границы вывода", "", "Оба разбиения выбраны только по числу исходных зданий в метаданных, без просмотра ошибок. Отбираются близкие по числу доступных зданий тройки; второе разбиение не повторяет тройки первого. Внутри каждого портфеля выбраны одинаковые по числу наборы зданий с выравниванием по площадкам в пределах их вместимости. Рецепты выбираются заново только на этих доступных исходных зданиях и площадках.",
              "Сравнение меняет состав исходных площадок/зданий и выбранные настройки, сохраняя их число, объём обучения, признаки и семейство алгоритмов. Оно оценивает переносимость при таком доступном портфеле; не изолирует единственную физическую причину ошибки. Фактическое число строк внутренних обучений зависит от доступности доменов и времени и публикуется в локальных receipts.",
              "Знакомый случай при трёх источниках усредняет ошибки моделей, содержащих площадку в источниках; неизвестный — моделей остальных троек. Это средние ошибок, не ансамбль прогнозов. Те же широкие контроли используются в двух разбиениях; разбиения, seed и домены не являются независимыми наблюдениями. Когорта уже исследовалась, многочисленные проверки остаются разведочными.",
              "Нормирование и сильные причинные признаки сохранены. Прежний контроль на 500 тысячах строк имеет другой бюджет и служит отдельным практическим ориентиром, не чистым сравнением разнообразия. Все площадки и оба эффекта опубликованы независимо от результата.", "",
              "[Протокол](../../source_diversity_protocol.md) · [Общие ошибки](summary.csv) · [Перенос при трёх источниках](three_source_transfer.csv) · [Эффект разнообразия](source_diversity_effect.csv) · [Повторяемость](repeated_effects.csv)"]
    (report / "results_brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(report / "integrity.json", dict(complete=True, final_models=len(gate["jobs"]),
                                          equal_training_building_and_row_budgets=True, exact_target_hashes_match_all_models_and_old_reference=True,
                                          complete_portfolio_memberships=True, completed_at_utc=now()))
    return summary
