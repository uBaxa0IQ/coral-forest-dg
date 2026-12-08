"""Export the report's actual study settings; do not fit or evaluate models."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "code_nir/runs"
REPORT = ROOT / "nir/report"
EXPORT = REPORT / "reproducibility"
METHODS = {
    "rf": "Случайный лес", "hist_gbdt": "Градиентный бустинг",
    "irf": "IRF", "crf": "CRF", "meta": "Meta-forests",
    "maxrm": "MaxRM-RF", "era": "Era Splitting",
    "directional_era": "Directional Era Splitting", "anchor": "Anchor Boosting",
}
FIELDS = {
    "n_estimators": "Число деревьев", "max_depth": "Глубина",
    "min_samples_leaf": "Минимум объектов в листе",
    "max_features": "Правило отбора признаков для разбиения",
    "max_iter": "Число итераций", "max_leaf_nodes": "Число листьев",
    "learning_rate": "Шаг обучения", "l2_regularization": "Коэффициент L2",
    "max_thresholds": "Максимум порогов на признак", "penalty": r"$\lambda$",
    "lambda1": r"$\lambda_1$", "lambda2": r"$\lambda_2$",
    "robust": "Минимаксная коррекция", "iterations": "Число метаитераций",
    "trees_per_forest": "Деревьев в отдельном лесе",
    "sampling_ratio": "Относительный объём подвыборки",
    "alpha": r"$\alpha$", "beta": r"$\beta$",
    "use_mmd": "Учёт MMD", "use_accuracy": "Учёт доли правильных ответов",
    "feature_masking": "Исключение использованных признаков",
    "strength": r"Вес доменного критерия $s$", "max_bins": "Максимум интервалов на признак",
    "gamma": r"$\gamma$", "num_boost_round": "Число итераций",
    "num_leaves": "Число листьев", "min_data_in_leaf": "Минимум объектов в листе",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_parameters(method):
    return {"boltzmann_alpha": 0.0} if method in {"era", "directional_era"} else {}


def tex_value(value):
    if value is None:
        return "без ограничения"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if value == "sqrt":
        return r"$\sqrt{p}$"
    return (format(value, "g") if isinstance(value, (float, int)) else str(value)).replace(".", "{,}")


def main():
    EXPORT.mkdir(exist_ok=True)
    source = RUNS / "tuned_v4/source_protocol.json"
    protocol = read(source)["protocol"]
    inputs = [source]
    candidates = []
    values = defaultdict(lambda: defaultdict(dict))
    for task, spaces in protocol["spaces"].items():
        for method, configs in spaces.items():
            if method not in METHODS:
                continue
            assert len(configs) == 24
            for config in configs:
                candidates.append(dict(task=task, method=METHODS[method], candidate=config["candidate"],
                                       retained_for_full_check=config["reference"],
                                       parameters=json.dumps(config["parameters"], ensure_ascii=False, sort_keys=True),
                                       fixed_parameters=json.dumps(fixed_parameters(method), sort_keys=True)))
                for key, value in config["parameters"].items():
                    values[method][key][json.dumps(value)] = value
    with (EXPORT / "search_candidates.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader(); writer.writerows(candidates)

    selections = []
    for path in sorted((RUNS / "tuned_v4/selection").glob("*.json")):
        result = read(path)
        if result["method"] not in METHODS:
            continue
        if result["context"]["id"] in {"beijing_pm25", "appliances"}:
            path = RUNS / "real_regression_v5/selection" / path.name
            result = read(path)
        assert result["target_read"] is False
        assert result["screen_failed"] == result["full_failed"] == 0
        inputs.append(path)
        selections.append(dict(task=result["context"]["task"], dataset=result["context"]["dataset"],
                               scenario=result["context"]["scenario"], method=METHODS[result["method"]],
                               candidate=result["selected"], parameters=json.dumps(result["parameters"], ensure_ascii=False, sort_keys=True),
                               fixed_parameters=json.dumps(fixed_parameters(result["method"]), sort_keys=True)))
    assert len(selections) == 110
    with (EXPORT / "selected_parameters.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selections[0]))
        writer.writeheader(); writer.writerows(selections)

    def formatted(items):
        def order(v):
            return (0, float(v)) if isinstance(v, (int, float)) else (1, str(v))
        return ", ".join(tex_value(v) for v in sorted(items, key=order))

    lines = [r"\begingroup", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{longtable}{|>{\RaggedRight\arraybackslash}p{.22\textwidth}|>{\RaggedRight\arraybackslash}p{.73\textwidth}|}",
             r"\caption{Значения гиперпараметров в рассматриваемых конфигурациях}\label{tab:app-search}\\",
             r"\hline \tablehead{Метод} & \tablehead{Параметры и значения} \\ \hline", r"\endfirsthead",
             r"\multicolumn{2}{l}{Продолжение таблицы~\thetable}\\",
             r"\hline \tablehead{Метод} & \tablehead{Параметры и значения} \\ \hline", r"\endhead",
             r"\hline\endfoot"]
    for method, name in METHODS.items():
        if method == "directional_era":
            assert values[method] == values["era"]
            continue
        if method == "era":
            name = "Era Splitting и Directional Era Splitting"
        descriptions = []
        for key, entries in values[method].items():
            descriptions.append(FIELDS[key] + ": " + formatted(entries.values()))
        if method == "era":
            descriptions.append(r"$\alpha$ в формуле~\eqref{eq:era-split-score}: 0 (фиксирован)")
        lines.append(name + " & " + "; ".join(descriptions) + r". \\ \hline")
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    (REPORT / "generated/appendix_search.tex").write_text("\n".join(lines), encoding="utf-8")

    domains = {}
    for context in protocol["contexts"]:
        c = context["context"]
        domain_order = list(context["source_domains"]) if c["dataset"].startswith("acs_") else sorted(context["source_domains"])
        if c["dataset"].startswith("acs_"):
            domain_order = ["CA", "TX", "NY", "FL", "IL", "WA", "GA", "AZ"]
        validation_domains = (["2016-W06", "2016-W08", "2016-W10", "2016-W12"] if c["dataset"] == "appliances"
                              else [domain_order[i] for i in [0, len(domain_order)-1, len(domain_order)//3, 2*len(domain_order)//3]])
        domains[c["id"]] = dict(dataset=c["dataset"], task=c["task"], scenario=c["scenario"],
                                selection_source_rows=c["n"], selection_source_domains=context["source_domains"],
                                validation_domains=validation_domains, validation_folds=context["folds"])
    real_source = RUNS / "real_regression_v5/source_protocol.json"
    inputs.append(real_source)
    for name, data in read(real_source)["protocol"]["data"].items():
        domains[name]["final_sources"] = [item["domains"] for item in data["final_sources"]]
    targets = RUNS / "real_regression_v5/target_inputs.json"
    inputs.append(targets)
    domains["real_regression_target_sizes"] = {key: value["domains"] for key, value in read(targets).items()}
    for task in ["acs_income", "acs_public_coverage"]:
        path = RUNS / f"tuned_v4/raw_labels_{task}.json"
        inputs.append(path)
        domains[task]["target_sizes"] = read(path)["domains"]
    (EXPORT / "data_splits.json").write_text(json.dumps(domains, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (REPORT / "generated/appendix_sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(selections)} selected configurations and {len(candidates)} search candidates.")


if __name__ == "__main__":
    main()
