import numpy as np
import pytest
from sklearn.datasets import make_classification

from src.wp5_eval import (
    binomial_ensemble_error,
    confusion,
    evaluate,
    make_cv,
    paired_ci,
    precision_at_k,
    predict_scores,
    tune,
)
from sklearn import get_config
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.wp5_models import GRIDS, make_pipeline


@pytest.fixture(scope="module")
def data3():
    return make_classification(n_samples=300, n_classes=3, n_informative=5, random_state=42)


def test_binomial_error_course_example():
    assert binomial_ensemble_error(0.35, 25) == pytest.approx(0.0604, abs=1e-4)
    assert binomial_ensemble_error(0.2, 3) == pytest.approx(0.104, abs=1e-4)


def test_paired_ci_student():
    m, lo, hi = paired_ci(np.array([1, 2, 3, 4, 5.0]), np.zeros(5))
    assert (m, round(lo, 4), round(hi, 4)) == (3.0, 1.0368, 4.9632)


def test_confusion_keeps_absent_classes():
    cm = confusion(np.array([0, 0, 1]), np.array([0, 1, 1]), n_classes=4)
    assert cm.shape == (4, 4) and cm[0].tolist() == [0.5, 0.5, 0, 0] and cm[3].sum() == 0


def test_precision_at_k_hand_example():
    Xtr, ytr = np.array([[0.0], [0.1], [5.0], [5.1]]), np.array([0, 0, 1, 1])
    assert precision_at_k(Xtr, ytr, np.array([[0.05]]), np.array([0]), k=2) == 1.0
    assert precision_at_k(Xtr, ytr, np.array([[0.05]]), np.array([0]), k=4) == 0.5


def test_cv_never_splits_a_group(data3):
    X, y = data3
    groups = np.arange(300) // 3
    for tr, va in make_cv().split(X, y, groups):
        assert not set(groups[tr]) & set(groups[va])


def test_cv_seed_changes_folds(data3):
    X, y = data3
    groups = np.arange(300) // 3
    first = lambda seed: next(make_cv(seed=seed).split(X, y, groups))[1].tolist()
    assert first(42) != first(43)


def test_tune_one_row_per_config(data3):
    X, y = data3
    best, table = tune(make_pipeline("linear_svm"), GRIDS["linear_svm"], X, y, np.arange(300) // 3, np.arange(300))
    assert len(table) == 3 and {"params", "cv_mean", "cv_std", "train_mean"} <= set(table.columns)
    assert hasattr(best, "predict")


def test_tune_uses_only_given_rows(data3):
    X, y = data3
    X = X.copy()
    X[200:] = np.nan  # rows outside idx must never be touched
    best, _ = tune(make_pipeline("tree"), {"clf__max_depth": [2, 3]}, X, y, np.arange(300) // 3, np.arange(200))
    assert best.predict(X[:5]).shape == (5,)


def test_tune_with_empty_grid(data3):
    X, y = data3
    _, table = tune(make_pipeline("tree"), {}, X, y, np.arange(300) // 3, np.arange(300))
    assert len(table) == 1 and table.loc[0, "params"] == "{}"


class MemoryProbe(ClassifierMixin, BaseEstimator):
    """Records the scikit-learn working_memory (MB of distance chunks) seen during fit."""

    def __init__(self, c=0):
        self.c = c

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.working_memory_ = get_config()["working_memory"]
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


def test_tune_bounds_sklearn_working_memory(data3):
    # 8 parallel cosine kNN searches at the default 1024 MB each would fill the 15 GB machine
    X, y = data3
    best, _ = tune(Pipeline([("clf", MemoryProbe())]), {"clf__c": [0, 1]}, X, y, np.arange(300) // 3, np.arange(300))
    assert best.named_steps["clf"].working_memory_ <= 256


def test_evaluate_keys_and_ranges(data3):
    X, y = data3
    r = evaluate(make_pipeline("tree"), X, y, np.arange(240), np.arange(240, 300))
    assert set(r) == {"test_macro_f1", "test_accuracy", "test_precision_macro", "test_recall_macro",
                      "train_time_s", "infer_ms_per_image"}
    assert 0 <= r["test_macro_f1"] <= 1 and r["train_time_s"] > 0 and r["infer_ms_per_image"] > 0


def test_evaluate_counts_never_predicted_class_as_zero():
    X = np.array([[0.0], [0.0], [1.0], [1.0], [0.0], [1.0]])
    y = np.array([0, 0, 1, 1, 0, 2])  # class 2 only in test: never predicted
    r = evaluate(make_pipeline("tree", scaler="none"), X, y, np.arange(4), np.arange(4, 6))
    assert r["test_macro_f1"] == pytest.approx(0.5)  # F1 = 1 for class 0, 0 for class 2


def test_predict_scores_without_proba():
    X, y = make_classification(n_samples=200, random_state=42)
    s = predict_scores(make_pipeline("linear_svm").fit(X, y), X)
    assert s.shape == (200,) and s.dtype.kind == "f"


def test_predict_scores_with_proba():
    X, y = make_classification(n_samples=200, random_state=42)
    s = predict_scores(make_pipeline("forest").fit(X, y), X)
    assert s.shape == (200,) and ((0 <= s) & (s <= 1)).all()


def test_tune_reports_refit_time(data3):
    X, y = data3
    _, table = tune(make_pipeline("tree"), {"clf__max_depth": [2, 3]}, X, y, np.arange(300) // 3, np.arange(300))
    assert "refit_time_s" in table.columns and (table.refit_time_s > 0).all()
