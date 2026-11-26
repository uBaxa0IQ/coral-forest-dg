"""Prepare report figures from saved v4 metrics; never fit or select models."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "nir/results/tuned_v4"
REPORT = ROOT / "nir/report"
GENERATED = REPORT / "generated"
IMAGES = REPORT / "images"
ORDER = ["iid", "covariate", "spurious", "concept", "heteroscedastic", "missingness", "label_prior"]
LABELS = ["Без\nсдвига", "Сдвиг\nпризнаков", "Смена знака\nсвязи", "Изменение\nзависимости", "Изменение\nшума", "Рост\nпропусков", "Сдвиг долей\nклассов"]
METHODS = {
    "classification": ["irf", "crf", "meta", "anchor"],
    "regression": ["irf", "maxrm", "era", "directional_era", "anchor"],
}
NAMES = {"irf": "IRF", "crf": "CRF", "meta": "Meta-forests", "anchor": "Anchor Boosting", "maxrm": "MaxRM-RF", "era": "Era Splitting", "directional_era": "Directional Era Splitting", "rf": "Случайный лес", "hist_gbdt": "Градиентный бустинг"}
STYLE = {"irf": ("#246B9C", "o"), "crf": ("#D08A28", "s"), "meta": ("#31876F", "D"), "anchor": ("#985598", "o"), "maxrm": ("#D08A28", "s"), "era": ("#246B9C", "D"), "directional_era": ("#D08A28", "s")}


def number(value, places=4):
    return f"{value:.{places}f}".replace(".", ",")


def prepare():
    GENERATED.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    raw = pd.read_csv(RESULTS / "macro_metrics.csv")
    # Regression primary is NEGATIVE MSE, not MSE. Gains therefore use f - b.
    data = raw[(raw.variant == "tuned") & (raw.method != "extra_trees")].copy()
    if data.duplicated(["context", "data_replica", "model_seed", "method"]).any():
        raise ValueError("Duplicate metric rows")
    target = pd.read_csv(RESULTS / "target_metrics.csv")
    reg = target[target.task == "regression"]
    if not np.allclose(reg.primary, -reg.mse, rtol=0, atol=1e-12):
        raise ValueError("Unexpected sign of stored regression primary")

    pairs, summaries = [], []
    for task, methods in METHODS.items():
        frame = data[(data.kind == "synthetic") & (data.task == task)]
        keys = ["context", "data_replica", "model_seed"]
        pivot = frame.pivot(index=keys, columns="method", values="primary")
        if frame.groupby(keys).source_variance.nunique().max() != 1:
            raise ValueError("Source variance differs between paired methods")
        variance = frame.groupby(keys).source_variance.first()
        if not (variance > 0).all():
            raise ValueError("Invalid source variance")
        for method in methods:
            base = "rf" if method in {"irf", "crf", "meta", "maxrm"} else "hist_gbdt"
            gain = (pivot[method] - pivot[base]) / (variance if task == "regression" else 1)
            if gain.isna().any():
                raise ValueError("Missing paired result")
            by_replica = gain.groupby(["context", "data_replica"]).mean()
            for (context, replica), value in by_replica.items():
                pairs.append(dict(task=task, context=context, replica=int(replica), method=method, baseline=base, gain=float(value)))
            for context, values in by_replica.groupby("context"):
                if len(values) != 10:
                    raise ValueError("Expected ten independent data replicas")
                half = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
                mean = float(values.mean())
                summaries.append(dict(task=task, context=context, scenario=context.removeprefix(task + "_"), method=method, baseline=base, mean=mean, ci_low=mean-half, ci_high=mean+half, replicas=len(values)))
    pd.DataFrame(pairs).to_csv(GENERATED / "study_paired_gains.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(GENERATED / "study_scenario_gains.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True})
    for task in METHODS:
        scenarios = ORDER if task == "classification" else ORDER[:-1]
        groups = [["irf", "crf", "meta"], ["anchor"]] if task == "classification" else [["irf", "maxrm"], ["era", "directional_era", "anchor"]]
        fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.5))
        fig.subplots_adjust(left=.115, right=.98, top=.92, bottom=.09, hspace=.66)
        for panel, (ax, methods) in enumerate(zip(axes, groups)):
            x = np.arange(len(scenarios))
            offsets = np.linspace(-.18, .18, len(methods)) if len(methods) > 1 else [0.]
            ax.set_facecolor("#FAFBFD")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DCE2E9", lw=.65)
            ax.axhline(0, color="#202A35", lw=1.2, zorder=2)
            for method, offset in zip(methods, offsets):
                rows = summary[(summary.task == task) & (summary.method == method)].set_index("scenario").loc[scenarios]
                mean = rows["mean"].to_numpy()
                errors = np.vstack([mean - rows.ci_low.to_numpy(), rows.ci_high.to_numpy() - mean])
                color, marker = STYLE[method]
                ax.errorbar(x + offset, mean, yerr=errors, fmt=marker, color=color, markeredgecolor="white", markeredgewidth=.5, markersize=5.7, elinewidth=1.1, capsize=2.5, capthick=1.1, label=NAMES[method], zorder=3)
            ax.set_xlim(-.5, len(scenarios)-.5)
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, -.0001), max(hi, .0001))
            ax.set_xticks(x, LABELS[:len(scenarios)])
            ax.tick_params(axis="both", length=0, pad=6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:.3f}".replace(".", ",")))
            ax.set_ylabel("Выигрыш AUROC" if task == "classification" else "Разность MSE /\nдисперсия отклика")
            base_name = "случайный лес" if panel == 0 else "градиентный бустинг"
            ax.set_title(f"{'а' if panel == 0 else 'б'}) Базовый ансамбль: {base_name}", loc="left", fontweight="bold", pad=11)
            ax.legend(frameon=False, fontsize=8.4, loc="best", handlelength=1, borderpad=.2)
            for spine in ax.spines.values():
                spine.set_visible(False)
        for ext in ["pdf", "png"]:
            fig.savefig(IMAGES / f"study_{task}.{ext}", dpi=210, facecolor="white")
        plt.close(fig)

    real = data[data.kind == "real"].groupby(["context", "method"]).primary.mean().unstack("context")
    reference = pd.read_csv(RESULTS / "real_summary.csv")
    for method in ["rf", "hist_gbdt", *METHODS["classification"]]:
        for context in ["acs_income", "acs_public_coverage"]:
            expected = reference[(reference.method == method) & (reference.context == context) & (reference.variant == "tuned")].primary.item()
            if not np.isclose(real.loc[method, context], expected, rtol=0, atol=1e-12):
                raise ValueError("Real means differ from saved summary")
    row_end = " " + chr(92) * 2
    lines = [r"\begin{table}[htbp]", r"\caption{Средний AUROC на целевых штатах}", r"\label{tab:study-real}", r"\centering", r"\begin{tabularx}{\textwidth}{|X|c|c|}", r"\hline", "Метод & ACS Income & ACS Public Coverage" + row_end, r"\hline"]
    for method in ["rf", "hist_gbdt", "irf", "crf", "meta", "anchor"]:
        cells = []
        for context in ["acs_income", "acs_public_coverage"]:
            val = real.loc[method, context]
            cell = number(val)
            if np.isclose(val, real.loc[["rf", "hist_gbdt", *METHODS["classification"]], context].max()):
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.extend([NAMES[method] + " & " + " & ".join(cells) + row_end, r"\hline"])
    lines.extend([r"\end{tabularx}", r"\end{table}", ""])
    (GENERATED / "study_real_table.tex").write_text("\n".join(lines), encoding="utf-8")
    provenance = {"inputs": {name: sha256((RESULTS/name).read_bytes()).hexdigest() for name in ["macro_metrics.csv", "target_metrics.csv", "real_summary.csv", "source_selection.csv"]}, "variant": "tuned", "excluded_method": "extra_trees", "baseline_by_family": {"forest": "rf", "boosting": "hist_gbdt"}, "regression_storage": "primary = negative MSE", "regression_gain": "(method.primary - baseline.primary) / same full-source variance", "averaging": "paired domain means in macro_metrics; average two model seeds within each of ten data replicas; equal replica means within each scenario", "intervals": "two-sided marginal 95% Student t intervals for mean paired gains over ten independent synthetic data replicas; descriptive comparisons, no multiplicity-adjusted significance claims", "real_scope": "descriptive means over overlapping source resamples and five target states; no real-data confidence intervals"}
    (GENERATED / "study_results_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Prepared two figures, one real-data table and calculation provenance.")


if __name__ == "__main__":
    prepare()
