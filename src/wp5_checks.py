"""Control checks of the WP5 conclusions. All rows go to results/wp5_checks.csv.

  same_features  leaf-only color and texture features (the columns of hc_full), to compare with the full image at an
                 equal number of features (T5.6);
  field          the best laboratory models on the shared PlantDoc classes (T3.9);
  cv_full_train  grouped 5-fold CV of the Gaussian SVM on the full train split: T5.3 tunes it on PV-Sub only;
  roc_target     healthy vs diseased with a target TPR of 0.99, not 0.95 (T5.7).

The models reuse the best parameters of T5.3, without new tuning. The test split and PlantDoc are never used to choose anything.

Usage: python -m src.wp5_checks [--n-jobs 3]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import f1_score

import src.config as config
from src.wp3_lab_to_field import _scores, load_plantdoc, plantdoc_labels
from src.wp5_data import is_healthy, load_features, load_labels, load_split
from src.wp5_eval import evaluate, make_cv, oof_scores, predict_scores, threshold_at_tpr
from src.wp5_experiments import OFFICIAL, classifier_params, make_tuned, save_wp5

FIELD_SETS = (("hc_leaf",), ("hc_leaf", "vgg16_color"))
TPR_TARGET = 0.99
COLUMNS = ["check", "feature_set", "model", "n_features", "measured_on", "n_images", "macro_f1", "macro_f1_std", "accuracy",
           "tpr_target", "tpr", "fpr"]


def _inputs():
    y = load_labels(config.FEATURES)
    return y, load_split(y, config.DATA), classifier_params(OFFICIAL)


def same_features(model: str) -> list[dict]:
    y, split, params = _inputs()
    X, columns = load_features("hc_leaf", config.FEATURES)
    _, full_columns = load_features("hc_full", config.FEATURES)
    X = X[:, [columns.index(c) for c in full_columns]]
    scores = evaluate(make_tuned(model, params.get(model, {})), X, y, split.train_idx, split.test_idx)
    return [{"check": "same_features", "feature_set": "hc_leaf color+texture", "model": model, "n_features": X.shape[1],
             "measured_on": "test", "n_images": len(split.test_idx), "macro_f1": scores["test_macro_f1"],
             "accuracy": scores["test_accuracy"]}]


def field(feature_sets: tuple[str, ...]) -> list[dict]:
    y, split, params = _inputs()
    field_y, _ = plantdoc_labels()
    rows = np.flatnonzero(field_y >= 0)
    shared = np.unique(field_y[rows])
    lab, wild = [], []
    for name in feature_sets:
        X, columns = load_features(name, config.FEATURES)
        lab.append(X)
        wild.append(load_plantdoc(name, columns, len(field_y)))
    X, X_field = np.hstack(lab), np.hstack(wild)
    train, test = (idx[np.isin(y[idx], shared)] for idx in (split.train_idx, split.test_idx))
    pipe = make_tuned("rbf_svm", params.get("rbf_svm", {})).fit(X[train], y[train])
    return [{"check": "field", "feature_set": "+".join(feature_sets), "model": "rbf_svm", "n_features": X.shape[1],
             "measured_on": domain, "n_images": len(truth), **_scores(truth, pipe.predict(inputs))}
            for domain, truth, inputs in (("plantvillage", y[test], X[test]), ("plantdoc", field_y[rows], X_field[rows]))]


def cv_fold(k: int) -> float:
    y, split, params = _inputs()
    X, _ = load_features("hc_leaf", config.FEATURES)
    train = split.train_idx
    fit, held_out = list(make_cv().split(X[train], y[train], split.groups[train]))[k]
    pipe = make_tuned("rbf_svm", params.get("rbf_svm", {})).fit(X[train[fit]], y[train[fit]])
    return float(f1_score(y[train[held_out]], pipe.predict(X[train[held_out]]), average="macro"))


def roc_target() -> list[dict]:
    y, split, params = _inputs()
    X, columns = load_features("hc_leaf", config.FEATURES)
    diseased, train, test = (~is_healthy(y)).astype(int), split.train_idx, split.test_idx
    pipe = make_tuned("rbf_svm", params.get("rbf_svm", {}))
    with parallel_config(backend="sequential"):  # one fold at a time: each fit has its own kernel cache
        threshold = threshold_at_tpr(diseased[train], oof_scores(pipe, X, diseased, split.groups, train), TPR_TARGET)
    flagged = predict_scores(pipe.fit(X[train], diseased[train]), X[test]) >= threshold
    sick = diseased[test] == 1
    return [{"check": "roc_target", "feature_set": "hc_leaf", "model": "rbf_svm", "n_features": len(columns),
             "measured_on": "test", "n_images": len(test), "tpr_target": TPR_TARGET, "tpr": float(flagged[sick].mean()),
             "fpr": float(flagged[~sick].mean())}]


def run_checks(n_jobs: int = 3) -> pd.DataFrame:
    n_folds = make_cv().get_n_splits()
    jobs = ([delayed(same_features)(m) for m in ("linear_svm", "rbf_svm")] + [delayed(roc_target)()]
            + [delayed(field)(sets) for sets in FIELD_SETS] + [delayed(cv_fold)(k) for k in range(n_folds)])
    done = Parallel(n_jobs=n_jobs)(jobs)
    records, folds = [r for part in done[:-n_folds] for r in part], np.array(done[-n_folds:])
    y, split, _ = _inputs()
    records.append({"check": "cv_full_train", "feature_set": "hc_leaf", "model": "rbf_svm",
                    "n_features": len(load_features("hc_leaf", config.FEATURES)[1]), "measured_on": "train folds",
                    "n_images": len(split.train_idx), "macro_f1": folds.mean(), "macro_f1_std": folds.std()})
    df = pd.DataFrame(records).reindex(columns=COLUMNS)
    save_wp5(df, "wp5_checks", OFFICIAL)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Control checks of the WP5 conclusions.")
    parser.add_argument("--n-jobs", type=int, default=3, help="parallel fits; each one needs about 0.6 GB of RAM")
    print(run_checks(parser.parse_args().n_jobs).to_string(index=False))
