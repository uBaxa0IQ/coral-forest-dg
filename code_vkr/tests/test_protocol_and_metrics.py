import numpy as np
import pandas as pd
import pytest
from vkr_energy.data import preprocessing, validate_site_split
from vkr_energy.metrics import regression_metrics
from vkr_energy.methods import make_method
from threadpoolctl import threadpool_limits


def test_validation_does_not_change_imputation_or_category_vocabulary():
    config = dict(numeric_features=["x"], categorical_features=["kind"])
    train = pd.DataFrame(dict(x=[1., 3., np.nan], kind=["a", "b", "a"]))
    validation = pd.DataFrame(dict(x=[np.nan, 1e9], kind=["unseen", "unseen"]))
    p = preprocessing(config).fit(train)
    result = p.transform(validation)
    assert result[0, 0] == 2.
    assert p.named_transformers_["numeric"].statistics_[0] == 2.
    assert np.all(result[:, 1:] == 0.)


def test_site_and_entity_overlap_is_rejected():
    train = pd.DataFrame(dict(site_id=["A", "B"], building_id=["a", "b"], row_id=["a:1", "b:1"]))
    validation = pd.DataFrame(dict(site_id=["C"], building_id=["c"], row_id=["c:1"]))
    validate_site_split(train, validation)
    validation.loc[0, "building_id"] = "a"
    with pytest.raises(ValueError, match="building_id"):
        validate_site_split(train, validation)


def test_metric_units_and_logarithmic_scale():
    result = regression_metrics([0., 3.], [0., 0.])
    assert result["mae_kwh"] == 1.5
    assert np.isclose(result["rmse_kwh"], 3 / np.sqrt(2))
    assert np.isclose(result["rmsle"], np.log(4) / np.sqrt(2))
    assert np.isclose(result["nrmse_by_observed_mean"], np.sqrt(2))
    with pytest.raises(ValueError):
        regression_metrics([-1.], [0.])


@pytest.mark.parametrize("method,p", [("hist_gbdt", {"max_iter": 3}), ("lightgbm", {"n_estimators": 3})])
def test_ordinary_baselines_predict_unseen_rows(method, p):
    rng = np.random.default_rng(521)
    X = rng.normal(size=(100, 3))
    with threadpool_limits(limits=1):
        m = make_method(method, 11, p).fit(X, X[:, 0], np.repeat(["A", "B"], 50))
        assert np.isfinite(m.predict(X[:7] + 1)).all()
