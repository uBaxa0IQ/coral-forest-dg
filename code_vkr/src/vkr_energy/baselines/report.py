"""Matched aggregation: average errors across models, never ensemble predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from ..study.common import read, write, digest_file, now
from .metrics import SUMS, derive


def aggregate(rows):
    total = rows[SUMS].sum().to_frame().T
    result = derive(total).iloc[0].to_dict()
    per_building = derive(rows)
    result["buildings"] = len(rows)
    result["defined_nmae_buildings"] = int(per_building.nmae_pct.notna().sum())
    result["building_nmae_pct"] = float(per_building.nmae_pct.mean())
    result["wape_pct"] = float(100 * total.sum_abs.iloc[0] / total.sum_y.iloc[0])
    return result


def summarize(run, report, config, manifest, gate):
    all_stats, fit_rows = [], []
    for task in gate["jobs"]:
        path = run / "evaluations" / (task["key"] + ".csv")
        receipt = read(path.with_suffix(".json"))
        if digest_file(path) != receipt["stats_sha256"]:
            raise ValueError("Evaluation statistics changed")
        all_stats.append(pd.read_csv(path))
        fitted = read(run / "jobs" / (task["key"] + ".json"))
        fit_rows.append(dict(outer=task["outer"], method=task["method"], seed=task["seed"],
                             selected_rounds=task["rounds"], training_rows=fitted["training_rows"], seconds=fitted["seconds"],
                             **task["specification"]))
    for site in manifest["sites"]:
        frame = pd.read_csv(run / "evaluations" / (site + "__references.csv"))
        frame["seed"], frame["outer"] = -1, site
        all_stats.append(frame)
    raw = pd.concat(all_stats, ignore_index=True)
    raw.to_csv(report / "evaluation_statistics.csv", index=False)
    keys = ["scope", "method", "site_id", "building_id"]
    # Seen: 11 source-model memberships x 2 seeds; unseen: 1 membership x 2.
    grouped = raw.groupby(keys, observed=True, sort=True)
    average = grouped[SUMS].mean().reset_index()
    counts = grouped.size().rename("evaluated_models").reset_index()
    average = average.merge(counts, on=keys, validate="one_to_one")
    per_building = derive(average)
    per_building.to_csv(report / "by_building.csv", index=False)
    site_rows = []
    for (scope, method, site), frame in average.groupby(["scope", "method", "site_id"], sort=True):
        site_rows.append(dict(scope=scope, method=method, site_id=site, **aggregate(frame)))
    by_site = pd.DataFrame(site_rows)
    by_site.to_csv(report / "by_site.csv", index=False)
    summaries = []
    for (scope, method), frame in average.groupby(["scope", "method"], sort=True):
        sites = by_site[(by_site.scope == scope) & (by_site.method == method)]
        summaries.append(dict(scope=scope, method=method, sites=len(sites),
                              macro_site_nmae_pct=float(sites.building_nmae_pct.mean()), **aggregate(frame)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(report / "summary.csv", index=False)
    normalization_comparison = None
    if config.get("normalized_reference_run"):
        reference = pd.read_csv(report.parent / config["normalized_reference_run"] / "summary.csv")
        comparison = summary.merge(reference, on=["scope", "method"], suffixes=("_raw", "_normalized"), validate="one_to_one")
        if len(comparison) != len(summary):
            raise ValueError("Reference scopes/methods differ")
        np.testing.assert_allclose(comparison.n_raw, comparison.n_normalized, rtol=0, atol=0)
        np.testing.assert_allclose(comparison.sum_y_raw, comparison.sum_y_normalized, rtol=1e-12, atol=1e-6)
        comparison["wape_difference_pp"] = comparison.wape_pct_raw - comparison.wape_pct_normalized
        comparison["mae_difference_kwh"] = comparison.mae_kwh_raw - comparison.mae_kwh_normalized
        normalization_comparison = comparison[["scope", "method", "n_raw", "wape_pct_normalized", "wape_pct_raw",
                                               "wape_difference_pp", "mae_kwh_normalized", "mae_kwh_raw", "mae_difference_kwh"]]
        normalization_comparison.to_csv(report / "normalization_comparison.csv", index=False)
    full = summary[summary.scope == "unseen_full"]
    for method in config["methods"] + config["references"]:
        row = full[full.method == method].iloc[0]
        if int(round(row.n)) != manifest["full_test_rows"] or row.buildings != manifest["buildings"] or row.sites != len(manifest["sites"]):
            raise ValueError("Incomplete external evaluation")
    seen = by_site[by_site.scope == "seen_paired"].set_index(["method", "site_id"])
    unseen = by_site[(by_site.scope == "unseen_paired") & by_site.method.isin(config["methods"])].set_index(["method", "site_id"])
    paired = []
    for index, row in unseen.iterrows():
        known = seen.loc[index]
        if known.n != row.n or not np.isclose(known.sum_y, row.sum_y):
            raise ValueError("Seen and unseen hours/targets differ")
        paired.append(dict(method=index[0], site_id=index[1], rows=int(row.n),
                           seen_mae_kwh=known.mae_kwh, unseen_mae_kwh=row.mae_kwh,
                           seen_wape_pct=known.wape_pct, unseen_wape_pct=row.wape_pct,
                           seen_nmae_pct=known.building_nmae_pct, unseen_nmae_pct=row.building_nmae_pct,
                           nmae_increase_pp=row.building_nmae_pct - known.building_nmae_pct))
    pd.DataFrame(paired).to_csv(report / "seen_vs_unseen.csv", index=False)
    # Descriptive intervals resample domains, not dependent hourly observations.
    comparisons = []
    rng = np.random.default_rng(11)
    persistence = by_site[(by_site.scope == "unseen_full") & (by_site.method == "persistence_1")].set_index("site_id")
    for method in config["methods"]:
        model = by_site[(by_site.scope == "unseen_full") & (by_site.method == method)].set_index("site_id")
        delta = model.building_nmae_pct - persistence.building_nmae_pct
        samples = rng.choice(delta.to_numpy(), size=(10000, len(delta)), replace=True).mean(axis=1)
        comparisons.append(dict(method=method, improved_sites=int((delta < 0).sum()), sites=len(delta),
                                 mean_nmae_difference_pp=float(delta.mean()), ci_low=float(np.quantile(samples, .025)),
                                 ci_high=float(np.quantile(samples, .975))))
    pd.DataFrame(comparisons).to_csv(report / "domain_comparisons.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(report / "fits.csv", index=False)
    write(report / "integrity.json", dict(complete=True, full_test_rows=manifest["full_test_rows"],
                                          models=len(gate["jobs"]), common_rows_and_targets=True,
                                          saved_models_replayed_during_fit=True,
                                          selection_sha256=gate["selection_sha256"], checked_at_utc=now()))
    lines = ["# Настроенные базовые модели на BDG2", "", "Статус: все обучения и оценки завершены.", "",
             f"{len(manifest['sites'])} площадок, {manifest['buildings']} здания; {manifest['full_test_rows']:,} допустимых часов 2017 года для неизвестных площадок.",
             "Все результаты — прогноз на один час с обновляемой фактической историей. Ошибки двух seed усреднены, прогнозы не ансамблировались.", "",
             "## Полный внешний тест", ""]
    if not config.get("normalize_inputs", True) or not config.get("normalize_target", True):
        lines[2:2] = ["Режим: абляция недельного масштабирования. Деление физических нагрузочных входов и/или цели на недельный масштаб отключено согласно protocol.json. Исторические отношения и прочие признаки сохранены.", ""]
    for _, row in full.sort_values("wape_pct").iterrows():
        lines.append(f"- {row.method}: MAE {row.mae_kwh:.2f} кВт·ч; WAPE {row.wape_pct:.2f}%; sMAPE {row.smape_pct:.2f}%; макро-NMAE площадок {row.macro_site_nmae_pct:.2f}%.")
    lines += ["", "## Обобщение", "", "На одинаковой выборке часов сравниваются ошибки одного здания, когда его площадка входила в обучение, и когда была исключена. Для знакомого случая усреднены ошибки 11 моделей разных внешних разбиений. Это не ансамбль и не ошибка на обучающих строках: обе оценки относятся к 2017 году.", ""]
    for method, frame in pd.DataFrame(paired).groupby("method"):
        lines.append(f"- {method}: среднее по площадкам WAPE на знакомых {frame.seen_wape_pct.mean():.2f}%, на неизвестных {frame.unseen_wape_pct.mean():.2f}%. Это макросреднее площадок на парной выборке, не глобальная WAPE полного теста выше.")
    lines += ["", "## Границы вывода", "", "Настройки и число итераций выбраны только по исходным доменам 2016 года. Итоговое обучение использует до миллиона сбалансированных строк за 2016 год, а не все доступные строки. Все тестовые домены ранее исследовались: результат остаётся разведочным и не является новым независимым подтверждением. Метрики статей имеют другие данные и протоколы и напрямую не сопоставляются.", "", "[Протокол](../../baseline_protocol.md) · [Разбор литературы](../../literature_review.md) · [Все площадки](by_site.csv) · [Знакомые и неизвестные](seen_vs_unseen.csv) · [Выбранные настройки](final_protocol.json)"]
    if normalization_comparison is not None:
        lines += ["", "## Сопоставление с нормированием", "",
                  "Сравниваются одинаковые строки и цели; параметры заново выбирались только на исходных доменах с тем же бюджетом. Отключено деление физических нагрузочных признаков и цели на недельное среднее. Отношения нагрузки, log_scale168, календарь, погода и метаданные сохранены, поэтому эта проверка относится именно к недельному масштабированию.", ""]
        for method in config["methods"]:
            row = normalization_comparison[(normalization_comparison.scope == "unseen_full") & (normalization_comparison.method == method)].iloc[0]
            lines.append(f"- {method}: WAPE с масштабированием {row.wape_pct_normalized:.2f}%, без него {row.wape_pct_raw:.2f}% (изменение {row.wape_difference_pp:+.2f} п.п.).")
        lines += ["", "[Протокол абляции](../../no_scaling_protocol.md) · [Все сопоставления](normalization_comparison.csv)"]
    (report / "results_brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
