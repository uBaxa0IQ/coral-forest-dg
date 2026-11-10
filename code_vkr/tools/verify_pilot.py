"""Independent metric equations and artifact/split checks for the saved pilot."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT.parent / "vkr/results/bdg2_pilot")
    args = parser.parse_args()
    report = args.report
    protocol = json.loads((report / "development_protocol.json").read_text(encoding="utf-8"))
    integrity = json.loads((report / "integrity.json").read_text(encoding="utf-8"))
    assert integrity["completed"] and integrity["jobs"] == integrity["expected_jobs"]
    assert hash_file(report / "development_protocol.json") == integrity["protocol_sha256"]
    run = ROOT / "runs" / report.name
    assert hash_file(run / "panel.parquet") == protocol["panel_sha256"]
    for path, expected in protocol["runtime_sha256"].items():
        assert hash_file(ROOT / path) == expected, path
    panel = pd.read_parquet(run / "panel.parquet")
    table = pd.read_csv(report / "by_site.csv")
    building_table = pd.read_csv(report / "by_building.csv")
    metric_checks = []
    for check in integrity["saved_model_replays"]:
        site, method, seed = check["job"].split("__")
        path = run / "predictions" / (check["job"] + ".parquet")
        model_path = run / "models" / (check["job"] + ".joblib")
        assert hash_file(path) == check["prediction_sha256"]
        assert hash_file(model_path) == check["model_sha256"]
        prediction = pd.read_parquet(path)
        train = panel[panel.site_id != site]
        validation = panel[panel.site_id == site]
        assert set(prediction.row_id) == set(validation.row_id)
        assert not set(train.row_id) & set(validation.row_id)
        assert not set(train.building_id) & set(validation.building_id)
        assert not set(train.site_id) & set(validation.site_id)
        assert prediction.set_index("row_id").y.equals(validation.set_index("row_id").y)
        processor, _ = joblib.load(model_path)
        numeric = protocol["config"]["numeric_features"]
        expected_medians = np.nanmedian(train[numeric].to_numpy(), axis=0)
        expected_medians = np.nan_to_num(expected_medians, nan=0.)
        np.testing.assert_allclose(processor.named_transformers_["numeric"].statistics_, expected_medians, rtol=0, atol=0)
        def values(group):
            actual, forecast = group.y.to_numpy(), group.prediction.to_numpy()
            squared = np.square(actual - forecast)
            rmse = np.sqrt(sum(squared) / len(squared))
            return dict(rmse_kwh=rmse, mae_kwh=sum(abs(actual - forecast)) / len(actual),
                        rmsle=np.sqrt(sum(np.square(np.log1p(actual) - np.log1p(forecast))) / len(actual)),
                        nrmse_by_observed_mean=rmse / max(sum(actual) / len(actual), 1e-12))
        saved_row = table[(table.site_id == site) & (table.method == method) & (table.seed == int(seed))].iloc[0]
        maximum = 0.
        for key, value in values(prediction).items():
            maximum = max(maximum, abs(saved_row[key] - value))
            np.testing.assert_allclose(saved_row[key], value, rtol=1e-12, atol=1e-10)
        for building, group in prediction.groupby("building_id"):
            saved = building_table[(building_table.building_id == building) & (building_table.method == method) & (building_table.seed == int(seed))].iloc[0]
            for key, value in values(group).items():
                np.testing.assert_allclose(saved[key], value, rtol=1e-12, atol=1e-10)
        metric_checks.append(dict(job=check["job"], max_site_metric_absolute_difference=maximum))
    summary = pd.read_csv(report / "summary.csv").set_index("method")
    for method, group in table.groupby("method"):
        np.testing.assert_allclose(summary.loc[method, "macro_site_rmsle"], group.rmsle.mean(), rtol=1e-12)
        np.testing.assert_allclose(summary.loc[method, "worst_site_rmsle"], group.rmsle.max(), rtol=1e-12)
        np.testing.assert_allclose(summary.loc[method, "macro_building_nrmse"], building_table[building_table.method == method].nrmse_by_observed_mean.mean(), rtol=1e-12)
    result = dict(verified=True, jobs=len(metric_checks), site_metrics_recomputed=len(metric_checks) * 4,
                  building_metrics_recomputed=len(building_table) * 4,
                  source_only_imputer_checks=len(metric_checks), source_runtime_hashes_match=True,
                  artifact_hashes_match=True, train_validation_sites_buildings_rows_disjoint=True, checks=metric_checks)
    (report / "independent_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}))


if __name__ == "__main__":
    main()
