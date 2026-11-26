"""Report every predefined setting, including weak or absent transfer effects."""
import numpy as np
import pandas as pd
from ..baselines.metrics import SUMS, derive
from ..baselines.report import aggregate
from ..study.common import read, write, digest_file, now


def paired(frame, keys):
    known = frame[frame.condition == "known"].drop(columns="condition")
    unseen = frame[frame.condition == "unseen"].drop(columns="condition")
    result = known.merge(unseen, on=keys, suffixes=("_known", "_unseen"), validate="one_to_one")
    if len(result) != len(known) or len(result) != len(unseen):
        raise ValueError("Incomplete paired scenario results")
    np.testing.assert_allclose(result.n_known, result.n_unseen, rtol=0, atol=1e-8)
    np.testing.assert_allclose(result.sum_y_known, result.sum_y_unseen, rtol=1e-12, atol=1e-6)
    result["wape_gap_pp"] = result.wape_pct_unseen - result.wape_pct_known
    result["relative_error_increase_pct"] = 100 * (result.mae_kwh_unseen / result.mae_kwh_known.where(result.mae_kwh_known > 1e-12) - 1)
    result["large_gap"] = (result.wape_gap_pp >= 1) & (result.relative_error_increase_pct >= 10)
    return result


def summarize(run, report, manifest, gate):
    pieces = []
    fit_rows = []
    for task in gate["jobs"]:
        path = run / "evaluations" / (task["key"] + ".csv")
        receipt = read(path.with_suffix(".json"))
        if digest_file(path) != receipt["stats_sha256"]:
            raise ValueError("External statistics changed")
        pieces.append(pd.read_csv(path))
        fitted = read(run / "jobs" / (task["key"] + ".json"))
        fit_rows.append(dict(key=task["key"], axis=task["axis"], domain=task["outer"], horizon=task["horizon"],
                             condition=task["condition"], seed=task["seed"], rows=fitted["training_rows"],
                             rounds=fitted["rounds"], seconds=fitted["seconds"], **task["specification"]))
    raw = pd.concat(pieces, ignore_index=True)
    keys = ["axis", "horizon", "domain", "building_id", "method", "condition", "lead_hour"]
    averaged = raw.groupby(keys, observed=True)[SUMS].mean().reset_index()
    derive(averaged).to_csv(report / "by_building.csv", index=False)
    rows = []
    for group_key, part in averaged.groupby(["axis", "horizon", "domain", "method", "condition", "lead_hour"], observed=True):
        rows.append(dict(zip(["axis", "horizon", "domain", "method", "condition", "lead_hour"], group_key), **aggregate(part)))
    domains = pd.DataFrame(rows)
    domains.to_csv(report / "by_domain_and_lead.csv", index=False)
    domain_main = domains[(domains.lead_hour == 0) & (domains.method == "lightgbm")]
    domain_pairs = paired(domain_main, ["axis", "horizon", "domain", "method", "lead_hour"])
    per_seed = []
    for group_key, part in raw[(raw.method == "lightgbm") & (raw.lead_hour == 0)].groupby(["axis", "horizon", "domain", "seed", "condition"], observed=True):
        per_seed.append(dict(zip(["axis", "horizon", "domain", "seed", "condition"], group_key), **aggregate(part)))
    seed_pairs = paired(pd.DataFrame(per_seed), ["axis", "horizon", "domain", "seed"])
    seed_pairs.to_csv(report / "domain_gaps_per_seed.csv", index=False)
    repeat = seed_pairs.groupby(["axis", "horizon", "domain"]).large_gap.sum().rename("seeds_with_large_gap").reset_index()
    domain_pairs = domain_pairs.merge(repeat, on=["axis", "horizon", "domain"], validate="one_to_one")
    domain_pairs.to_csv(report / "domain_gaps.csv", index=False)
    main = averaged[averaged.lead_hour == 0]
    rows = []
    for (axis, horizon, method, condition), part in main.groupby(["axis", "horizon", "method", "condition"], observed=True):
        local_domains = domains[(domains.axis == axis) & (domains.horizon == horizon) & (domains.method == method) & (domains.condition == condition) & (domains.lead_hour == 0)]
        rows.append(dict(axis=axis, horizon=horizon, method=method, condition=condition,
                         domains=len(local_domains), macro_domain_nmae_pct=float(local_domains.building_nmae_pct.mean()),
                         **aggregate(part)))
    summary = pd.DataFrame(rows)
    summary.to_csv(report / "summary.csv", index=False)
    # References use identical target hours and must be independent of model membership/seed.
    for _, part in raw[(raw.method != "lightgbm") & (raw.lead_hour == 0)].groupby(["axis", "horizon", "domain", "building_id", "method"], observed=True):
        for name in SUMS:
            np.testing.assert_allclose(part[name], part[name].iloc[0], rtol=1e-12, atol=1e-6)
    fits = pd.DataFrame(fit_rows)
    equality = fits.pivot(index=["axis", "horizon", "domain", "seed"], columns="condition", values="rows")
    np.testing.assert_array_equal(equality.known, equality.unseen)
    fits.to_csv(report / "fits.csv", index=False)
    setting_pairs = paired(summary[summary.method == "lightgbm"], ["axis", "horizon", "method"])
    lines = ["# Выбор постановки исследования DG на BDG2", "", "Статус: завершено. Это разведочное сравнение четырёх заранее заданных постановок; собственный метод не разрабатывался.", "",
             "## Что сравнивается", "", "Новые площадки и новые типы использования зданий; прогноз на один час и прямой прогноз всех 24 часов следующих суток. Тестовые здания исключены из обоих вариантов обучения. Знакомый контроль использует другие здания того же домена. Настройки, число деревьев и объём обучения совпадают внутри пары и выбраны только по доменам неизвестного варианта.", "",
             "## Все постановки", ""]
    for row in setting_pairs.itertuples():
        local = domain_pairs[(domain_pairs.axis == row.axis) & (domain_pairs.horizon == row.horizon)]
        reference = summary[(summary.axis == row.axis) & (summary.horizon == row.horizon) & (summary.condition == "unseen") & (summary.method != "lightgbm")].sort_values("wape_pct").iloc[0]
        lines += [f"- {row.axis}, h={row.horizon}: WAPE знакомого домена {row.wape_pct_known:.2f}%, неизвестного {row.wape_pct_unseen:.2f}%; разрыв {row.wape_gap_pp:+.2f} п.п. Макро-NMAE доменов {row.macro_domain_nmae_pct_known:.2f}% → {row.macro_domain_nmae_pct_unseen:.2f}%.",
                  f"  Повторяющийся крупный разрыв у {int((local.seeds_with_large_gap == 2).sum())}/{len(local)} доменов. Лучший простой прогноз по общей WAPE: {reference['method']} — {reference['wape_pct']:.2f}%. Тест: {int(row.n_known):,} часов, {int(row.buildings_known)} зданий."]
    lines += ["", "Крупный доменный разрыв заранее помечен как ≥1 п.п. WAPE и ≥10% относительного роста ошибки на обоих seed. Это описательный порог, не проверка статистической значимости; все домены и исходные значения сохраняются.", "",
              "## Ограничения", "", "Это ограниченный двухэтапный поиск обычного LightGBM: 6 кандидатов → 2, два исходных разбиения по доменам и времени, до 500 тысяч итоговых строк и двух seed. Это не окончательная настройка всех конкурентов и не подтверждение гипотезы нового метода.",
              "Пара сохраняет одинаковый бюджет и настройки, но меняет состав обучающих зданий. История неизвестного здания доступна только на момент прогноза, используется недельное причинное масштабирование. Данные внутри прогнозируемых суток не поступают в признаки. Наблюдаемая будущая погода не используется.",
              "Для суток оцениваются до четырёх полных дней каждого месяца на здание; нужны фактические цели и доступные суточные/недельные профили для одинаковой проверки простых прогнозов. Дни с пропусками исключены. Почасовая задача использует ранее зафиксированные парные часы. Метрики разных задач и разных осей нельзя считать причинным эффектом горизонта или напрямую сравнивать с метриками статей.",
              "Вся когорта ранее изучалась. Выбор наиболее удобной постановки по этим результатам остаётся разведочным; окончательный протокол и критерии подтверждения нужно зафиксировать отдельно. Нельзя сообщать только самый большой найденный разрыв.", "",
              "[Протокол](../../scenario_survey_protocol.md) · [Все доменные разрывы](domain_gaps.csv) · [Повторяемость по seed](domain_gaps_per_seed.csv) · [Все методы](summary.csv) · [По зданиям](by_building.csv)"]
    (report / "results_brief.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(report / "integrity.json", dict(complete=True, final_models=len(gate["jobs"]),
                                          equal_known_unseen_training_budgets=True, common_target_hours_and_values=True,
                                          persistence_independent_of_membership=True, target_buildings_excluded_in_both_conditions=True,
                                          completed_at_utc=now()))
    return summary
