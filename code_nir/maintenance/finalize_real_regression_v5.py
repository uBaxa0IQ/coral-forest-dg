"""Audit saved predictions and prepare the report table; never train models."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "code/runs/real_regression_v5"
RESULTS = ROOT / "nir/results/real_regression_v5"
OUT = ROOT / "nir/report/generated"
METHODS = ["rf", "hist_gbdt", "irf", "maxrm", "era", "directional_era", "anchor"]
NAMES = ["Случайный лес", "Градиентный бустинг", "IRF", "MaxRM-RF", "Era Splitting", "Directional Era Splitting", "Anchor Boosting"]


def h(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    frozen = json.loads((RUN/"final_protocol.json").read_text(encoding="utf-8"))
    checked, discrepancies, rows = 0, [], []
    irf_nodes, irf_trees, certified_trees = 0, 0, 0
    replays = list((RUN/"source_replays").glob("*.json"))
    assert len(replays) == 14 and all(json.loads(p.read_text())["predictions_bytes_identical"] for p in replays)
    for item in frozen["protocol"]["tasks"]:
        ds, replica, seed, method = item
        key = f"{ds}__r{replica}__s{seed}__{method}"
        source = RUN/"fits"/f"{key}.json"
        assert h(source) == frozen["protocol"]["fits"][key]
        fit = json.loads(source.read_text())
        assert h(RUN/"models"/f"{key}.joblib") == fit["model_sha256"]
        if method == "irf":
            for audit in fit["checks"].values():
                assert audit["minimum_leaf_rows"] >= fit["parameters"]["min_samples_leaf"]
                irf_nodes += audit["nodes"]
                irf_trees += audit["trees"]
        elif method == "maxrm":
            for audit in fit["checks"].values():
                certified_trees += audit["certified_trees"]
                for c in audit["certificates"]:
                    tol = 1e-6*max(1.,abs(c["primal"]))
                    assert c["status"] == "optimal" and -tol <= c["gap"] <= tol and c["epigraph_violation"] <= tol
        result = json.loads((RUN/"evaluations"/f"{key}.json").read_text())
        path = RUN/"predictions"/f"{key}.parquet"
        assert h(path) == result["prediction_sha256"]
        assert result["model_reload_probe_max_difference"] <= 1e-12
        saved = pd.read_parquet(path)
        for metric in result["metrics"]:
            group = saved[saved["__env"] == metric["domain"]]
            residual = group["__y"].to_numpy()-group[metric["variant"]].to_numpy()
            mse = float(np.mean(np.square(residual)))
            rmse = float(np.sqrt(mse))
            delta = abs(mse-metric["mse"])
            assert delta <= 1e-10*max(1.,mse) and abs(rmse-metric["rmse"]) < 1e-9
            discrepancies.append(delta)
            rows.append(dict(dataset=ds, method=method, variant=metric["variant"], replica=replica, seed=seed, domain=metric["domain"], rmse=rmse))
            checked += 1
    df = pd.DataFrame(rows)
    independently = df.groupby(["dataset", "method", "variant", "replica", "seed"]).rmse.mean().groupby(["dataset", "method", "variant", "replica"]).mean().groupby(["dataset", "method", "variant"]).mean()
    summary = pd.read_csv(RESULTS/"summary.csv").set_index(["dataset", "method", "variant"])
    assert np.allclose(independently, summary.loc[independently.index,"rmse"], rtol=0, atol=1e-10)
    table = summary.xs("tuned", level="variant")["rmse"].unstack("dataset").loc[METHODS]
    assert set(table.columns) == {"beijing_pm25", "appliances"} and np.isfinite(table.to_numpy()).all()
    end = " " + chr(92)*2
    text = [r"\begin{table}[H]", r"\caption{Средний RMSE на реальных регрессионных задачах}", r"\label{tab:study-real-regression}", r"\centering", r"\begin{tabularx}{\textwidth}{|X|c|c|}", r"\hline", r"Метод & \shortstack{Beijing PM2.5\\мкг/м$^3$} & \shortstack{Appliances\\Вт$\cdot$ч}"+end, r"\hline"]
    for method, name in zip(METHODS,NAMES):
        cells=[]
        for ds in ["beijing_pm25", "appliances"]:
            val=table.loc[method,ds]
            cell=f"{val:.3f}".replace(".",",")
            if np.isclose(val,table[ds].min(),rtol=0,atol=1e-12):
                cell=r"\textbf{"+cell+"}"
            cells.append(cell)
        text.extend([name+" & "+" & ".join(cells)+end,r"\hline"])
    text.extend([r"\end{tabularx}",r"\end{table}",""])
    OUT.mkdir(exist_ok=True)
    (OUT/"study_real_regression.tex").write_text("\n".join(text),encoding="utf-8")
    audit=dict(method_jobs=84, independently_recomputed_domain_metrics=checked, max_mse_difference=max(discrepancies), source_selection_replays=14, irf_audited_trees=irf_trees, irf_audited_nodes=irf_nodes, maxrm_certified_trees=certified_trees, all_saved_model_hashes_match=True, all_saved_prediction_hashes_match=True, all_source_model_probes_match=True, table_matches_independently_recomputed_predictions=True, input_summary_sha256=h(RESULTS/"summary.csv"), generated_table_sha256=h(OUT/"study_real_regression.tex"), known_targets_reused=True)
    (RESULTS/"independent_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(audit))
    print(table.to_string())


if __name__ == "__main__":
    main()
