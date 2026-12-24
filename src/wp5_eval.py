"""WP5 evaluation: grouped cross-validation, test metrics, timing and the course formulas (DM4, DM5)."""
from __future__ import annotations

import json
import time
from math import comb

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import config_context
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from src.config import SEED

# MB of the distance blocks scikit-learn computes at once (default 1024). The searches run 8 jobs at a
# time: a cosine kNN search on the full train split peaks at 1.6 GB per job at the default.
WORKING_MEMORY_MB = 256


def make_cv(n_splits: int = 5, seed: int = SEED) -> StratifiedGroupKFold:
    """k-fold CV (DM4) stratified by class; a near-duplicate group never sits on both sides of a fold."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def outer_jobs(pipe) -> int:
    """Processes for the folds: one for a forest, which uses every core itself.

    300 full-depth trees on the train split need about 1.5 GB: one forest per core would not fit in memory.
    """
    clf = pipe.steps[-1][1] if isinstance(pipe, Pipeline) else pipe
    return 1 if isinstance(clf, (RandomForestClassifier, BaggingClassifier)) else -1


def tune(pipe: Pipeline, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
         idx: np.ndarray) -> tuple[Pipeline, pd.DataFrame]:
    """Grid search by grouped 5-fold CV on the rows idx only, scored by macro-F1; refits the best model on idx.

    Returns the refitted best pipeline and one row per configuration: params (JSON, sorted keys),
    cv_mean, cv_std (validation macro-F1), train_mean (training macro-F1, to show overfitting) and
    refit_time_s (the same value on every row).
    """
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=make_cv(), return_train_score=True,
                          refit=True, n_jobs=outer_jobs(pipe), error_score="raise")
    with config_context(working_memory=WORKING_MEMORY_MB):
        search.fit(X[idx], y[idx], groups=groups[idx])
    res = search.cv_results_
    table = pd.DataFrame({
        "params": [json.dumps(p, sort_keys=True) for p in res["params"]],
        "cv_mean": res["mean_test_score"],
        "cv_std": res["std_test_score"],
        "train_mean": res["mean_train_score"],
        "refit_time_s": search.refit_time_,  # time of the final fit of the best configuration on idx
    })
    return search.best_estimator_, table


def evaluate(model, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray,
             fit: bool = True) -> dict[str, float]:
    """Fit on train_idx (unless fit=False), predict test_idx, return test metrics and timings.

    Macro averages run over the classes present in the test rows, with zero_division=0: a class that is
    never predicted counts as 0 instead of disappearing.
    """
    train_time = 0.0
    if fit:
        start = time.perf_counter()
        model.fit(X[train_idx], y[train_idx])
        train_time = time.perf_counter() - start
    start = time.perf_counter()
    pred = model.predict(X[test_idx])
    infer_time = time.perf_counter() - start
    y_true = y[test_idx]
    labels = np.unique(y_true)
    return {
        "test_macro_f1": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(y_true, pred)),
        "test_precision_macro": float(precision_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "train_time_s": float(train_time),
        "infer_ms_per_image": float(infer_time / len(test_idx) * 1000),
    }


def predict_scores(model, X: np.ndarray) -> np.ndarray:
    """Score of the positive class for ROC curves: predict_proba[:, 1] if available, else decision_function."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.decision_function(X), dtype=float)


def oof_scores(pipe, X: np.ndarray, y: np.ndarray, groups: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Out-of-fold positive-class scores of rows by grouped 5-fold CV: for choosing a threshold without the test set."""
    method = "predict_proba" if hasattr(pipe, "predict_proba") else "decision_function"
    with config_context(working_memory=WORKING_MEMORY_MB):
        scores = cross_val_predict(pipe, X[rows], y[rows], groups=groups[rows], cv=make_cv(), method=method,
                                   n_jobs=outer_jobs(pipe))
    return np.asarray(scores[:, 1] if scores.ndim == 2 else scores, dtype=float)


def threshold_at_tpr(y_true: np.ndarray, scores: np.ndarray, tpr_target: float) -> float:
    """Highest score threshold whose true-positive rate reaches tpr_target."""
    _, tpr, thresholds = roc_curve(y_true, scores)
    return float(thresholds[int(np.argmax(tpr >= tpr_target))])


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrix normalised by row (true class), always n_classes x n_classes; an empty row stays 0."""
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes)).astype(float)
    totals = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, totals, out=np.zeros_like(cm), where=totals > 0)


def precision_at_k(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
                   k: int = 10, metric: str = "euclidean") -> float:
    """Retrieval precision@k (DM1 content-based retrieval): share of the k nearest train images with the same label."""
    nn = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute").fit(X_train)
    neighbours = nn.kneighbors(X_test, return_distance=False)
    return float(np.mean(y_train[neighbours] == np.asarray(y_test)[:, None]))


def binomial_ensemble_error(eps: float, n_estimators: int) -> float:
    """Error of a majority vote of K independent classifiers with error eps (DM5): P(more than K/2 are wrong)."""
    K = n_estimators
    return float(sum(comb(K, k) * eps**k * (1 - eps) ** (K - k) for k in range(K // 2 + 1, K + 1)))


def paired_ci(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean of a - b and its paired Student confidence interval (n - 1 degrees of freedom)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean = float(d.mean())
    if len(d) < 2:
        return mean, float("nan"), float("nan")
    half = stats.t.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return mean, float(mean - half), float(mean + half)
