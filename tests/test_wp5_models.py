import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.wp5_models import GRIDS, MODELS, TUNED_ON_PV_SUB, make_baseline, make_pipeline, make_voting


@pytest.fixture(scope="module")
def data():
    return make_classification(n_samples=200, n_classes=4, n_informative=6, random_state=42)


def test_grids_match_readme():
    assert GRIDS["knn"] == {"clf__n_neighbors": [1, 3, 5, 11, 21],
                            "clf__metric": ["euclidean", "manhattan", "chebyshev", "cosine"]}
    assert GRIDS["perceptron"] == {"clf__eta0": [0.01, 0.1, 1]}
    assert GRIDS["linear_svm"] == {"clf__C": [0.01, 0.1, 1]}
    assert GRIDS["poly_svm"] == {"clf__degree": [2, 3], "clf__C": [1, 10]}
    assert GRIDS["rbf_svm"] == {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]}
    assert GRIDS["tree"] == {"clf__criterion": ["entropy", "gini"], "clf__max_depth": [5, 10, 20, None]}
    assert GRIDS["forest"] == {"clf__n_estimators": [50, 100, 300], "clf__max_features": ["sqrt", 0.3]}
    assert GRIDS["bagging"] == {}
    assert set(GRIDS) == set(MODELS)
    assert TUNED_ON_PV_SUB == {"poly_svm", "rbf_svm"}


@pytest.mark.parametrize("model", MODELS)
def test_every_model_fits_and_predicts(model, data):
    X, y = data
    assert make_pipeline(model).fit(X, y).predict(X).shape == (200,)


def test_bagging_uses_100_bootstrap_trees_with_all_features():
    clf = make_pipeline("bagging").named_steps["clf"]
    assert clf.n_estimators == 100 and clf.bootstrap and clf.estimator.max_features is None


def test_scaler_choices():
    assert make_pipeline("knn", scaler="none").named_steps["scale"] == "passthrough"
    assert isinstance(make_pipeline("knn", scaler="minmax").named_steps["scale"], MinMaxScaler)
    assert isinstance(make_pipeline("knn").named_steps["scale"], StandardScaler)
    with pytest.raises(ValueError):
        make_pipeline("knn", scaler="robust")


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        make_pipeline("xgboost")


def test_svd_step_only_when_requested():
    assert "reduce" not in make_pipeline("forest").named_steps
    assert make_pipeline("forest", svd_components=10).named_steps["reduce"].n_components == 10


def test_baselines(data):
    X, y = data
    assert (make_baseline("most_frequent").fit(X, y).predict(X) == np.bincount(y).argmax()).all()
    assert make_baseline("stratified").random_state == 42
    with pytest.raises(ValueError):
        make_baseline("uniform")


def test_voting_is_hard(data):
    X, y = data
    v = make_voting(make_pipeline("knn"), make_pipeline("rbf_svm"), make_pipeline("forest"))
    assert v.voting == "hard" and v.fit(X, y).predict(X).shape == (200,)
