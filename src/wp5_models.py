"""WP5 classifiers: one scikit-learn Pipeline per model and the T5.3 grids (README §5, DM4, DM5).

Normalisation, optional reduction and the classifier sit in one Pipeline, so that nothing fitted on
training folds leaks into validation folds (T5.1).
"""
from __future__ import annotations

from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED

MODELS = ("knn", "perceptron", "linear_svm", "poly_svm", "rbf_svm", "tree", "forest", "bagging")

# Exact grids of README T5.3.
GRIDS: dict[str, dict[str, list]] = {
    "knn": {"clf__n_neighbors": [1, 3, 5, 11, 21],
            "clf__metric": ["euclidean", "manhattan", "chebyshev", "cosine"]},
    "perceptron": {"clf__eta0": [0.01, 0.1, 1]},
    "linear_svm": {"clf__C": [0.01, 0.1, 1]},
    "poly_svm": {"clf__degree": [2, 3], "clf__C": [1, 10]},
    "rbf_svm": {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]},
    "tree": {"clf__criterion": ["entropy", "gini"], "clf__max_depth": [5, 10, 20, None]},
    "forest": {"clf__n_estimators": [50, 100, 300], "clf__max_features": ["sqrt", 0.3]},
    "bagging": {},
}

# Kernel SVMs are tuned on PV-Sub (README §2.3 rule 3, §12).
TUNED_ON_PV_SUB = frozenset({"poly_svm", "rbf_svm"})


def _estimator(model: str):
    if model == "knn":
        return KNeighborsClassifier(algorithm="brute", n_jobs=-1)  # brute force supports the cosine distance
    if model == "perceptron":
        return Perceptron(max_iter=1000, random_state=SEED)  # one-vs-rest for 38 classes
    if model == "linear_svm":
        return LinearSVC(random_state=SEED)
    if model == "poly_svm":
        return SVC(kernel="poly")
    if model == "rbf_svm":
        return SVC(kernel="rbf")
    if model == "tree":
        return DecisionTreeClassifier(random_state=SEED)
    if model == "forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1)
    if model == "bagging":
        # All features at each split (max_features=None), so the gap to the forest shows what
        # the forest's random choice of m < d features adds (DM5).
        return BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, bootstrap=True,
                                 random_state=SEED, n_jobs=-1)
    raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")


def _scaler(scaler: str):
    if scaler == "none":
        return "passthrough"
    if scaler == "minmax":
        return MinMaxScaler()
    if scaler == "zscore":
        return StandardScaler()
    raise ValueError(f"unknown scaler {scaler!r}; expected 'none', 'minmax' or 'zscore'")


def make_pipeline(model: str, scaler: str = "zscore", svd_components: int | None = None) -> Pipeline:
    """Steps: 'scale', then 'reduce' (TruncatedSVD, only when svd_components is given), then 'clf'."""
    steps = [("scale", _scaler(scaler))]
    if svd_components:
        steps.append(("reduce", TruncatedSVD(n_components=svd_components, random_state=SEED)))
    steps.append(("clf", _estimator(model)))
    return Pipeline(steps)


def make_baseline(strategy: str) -> DummyClassifier:
    """T5.2 baselines: 'most_frequent' (majority class) or 'stratified' random guessing."""
    if strategy not in {"most_frequent", "stratified"}:
        raise ValueError(f"unknown baseline {strategy!r}; expected 'most_frequent' or 'stratified'")
    return DummyClassifier(strategy=strategy, random_state=SEED)


def make_voting(knn: Pipeline, rbf_svm: Pipeline, forest: Pipeline) -> VotingClassifier:
    """Majority vote of the best kNN, Gaussian SVM and random forest (hard vote: SVC has no predict_proba)."""
    return VotingClassifier([("knn", knn), ("rbf_svm", rbf_svm), ("forest", forest)], voting="hard")
