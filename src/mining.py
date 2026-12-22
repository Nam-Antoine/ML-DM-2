"""Pattern-mining methods of WP4: feature scores, selection curves, clustering, association rules.

Nothing here reads or writes files; src/wp4.py runs the tasks T4.1 to T4.7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import rand_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler, minmax_scale
from sklearn.svm import LinearSVC

from src.config import SEED


# --- feature selection (DM2.5) -------------------------------------------------------------------

def variance_score(X: np.ndarray) -> np.ndarray:
    """Variance after min-max scaling, so that the unit of a feature does not matter. Large = kept."""
    return minmax_scale(np.asarray(X, dtype=float)).var(axis=0)


def laplacian_score(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Laplacian score (DM2.5; He et al. 2005). Small = the feature respects the local structure.

    Graph: x_i and x_j are linked if one is among the k nearest neighbours of the other,
    S_ij = exp(-||x_i - x_j||^2 / t), with t the mean squared distance over the links.
    With D = diag(S1), L = D - S and f~ = f - (f'D1 / 1'D1) 1:  score = f~'L f~ / f~'D f~.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    dist, ind = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    rows = np.repeat(np.arange(n), k)
    cols, d2 = ind[:, 1:].ravel(), dist[:, 1:].ravel() ** 2
    S = csr_matrix((np.exp(-d2 / d2.mean()), (rows, cols)), shape=(n, n))
    S = S.maximum(S.T)
    D = np.asarray(S.sum(axis=1)).ravel()
    F = X - (D @ X) / D.sum()
    fDf = (D[:, None] * F**2).sum(0)
    fSf = (F * (S @ F)).sum(0)
    return np.where(fDf > 1e-12, (fDf - fSf) / np.maximum(fDf, 1e-12), np.inf)


def forest_importance(X, y, criterion: str, n_trees: int = 300) -> np.ndarray:
    """Mean decrease of impurity in a random forest (DM5): entropy = information gain, or Gini."""
    rf = RandomForestClassifier(n_trees, criterion=criterion, n_jobs=-1, random_state=SEED)
    return rf.fit(X, y).feature_importances_


def l1_svm_weights(X, y, C: float = 0.01) -> np.ndarray:
    """Mean |weight| over the one-vs-rest L1 linear SVMs; 0 = dropped for every class."""
    Xs = StandardScaler().fit_transform(X)

    def fit(c):
        svm = LinearSVC(penalty="l1", dual=False, C=C, class_weight="balanced", max_iter=20000, tol=1e-3,
                        random_state=SEED)
        return np.abs(svm.fit(Xs, y == c).coef_[0])

    return np.mean(Parallel(n_jobs=-1)(delayed(fit)(c) for c in np.unique(y)), axis=0)


def drop_redundant(order: list[str], pairs: set[frozenset]) -> list[str]:
    """Walk down a ranking and skip a feature that is redundant with one already kept."""
    kept: list[str] = []
    for f in order:
        if all(frozenset((f, g)) not in pairs for g in kept):
            kept.append(f)
    return kept


def correlated_pairs(X: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Pairs with |Pearson r| above the threshold."""
    r = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    i, j = np.where(np.triu(np.abs(r) > threshold, k=1))
    return pd.DataFrame({"feature_a": X.columns[i], "feature_b": X.columns[j], "pearson_r": r[i, j]})


def knn_cv_accuracy(X, y, folds, k: int = 5) -> float:
    scores = []
    for tr, va in folds:
        sc = StandardScaler().fit(X[tr])
        knn = KNeighborsClassifier(k).fit(sc.transform(X[tr]), y[tr])
        scores.append(knn.score(sc.transform(X[va]), y[va]))
    return float(np.mean(scores))


def forward_search(X, y, folds, n_features: int, k: int = 5) -> list[int]:
    """Wrapper, forward search (DM2.5): add the feature that gives the best kNN accuracy. Best first."""
    kept: list[int] = []
    with Parallel(n_jobs=-1) as pool:
        while len(kept) < n_features:
            rest = [j for j in range(X.shape[1]) if j not in kept]
            acc = pool(delayed(knn_cv_accuracy)(X[:, kept + [j]], y, folds, k) for j in rest)
            kept.append(rest[int(np.argmax(acc))])
    return kept


def backward_search(X, y, folds, k: int = 5) -> list[int]:
    """Wrapper, backward search (DM2.5): drop the feature whose removal costs the least. Last dropped first."""
    kept, dropped = list(range(X.shape[1])), []
    with Parallel(n_jobs=-1) as pool:
        while len(kept) > 1:
            acc = pool(delayed(knn_cv_accuracy)(X[:, [i for i in kept if i != j]], y, folds, k) for j in kept)
            dropped.append(kept.pop(int(np.argmax(acc))))
    return kept + dropped[::-1]


# --- clustering (DM3) ----------------------------------------------------------------------------

def kmeans_runs(X: np.ndarray, K: int, n_runs: int = 10) -> dict:
    """n_runs k-means with random initial centroids: best labels, and the Rand index between runs."""
    runs = [KMeans(K, init="random", n_init=1, random_state=SEED + r).fit(X) for r in range(n_runs)]
    best = min(runs, key=lambda m: m.inertia_)
    rand = [rand_score(runs[a].labels_, runs[b].labels_) for a in range(n_runs) for b in range(a)]
    return {"labels": best.labels_, "intra_var": best.inertia_ / len(X),
            "stability_mean": float(np.mean(rand)), "stability_std": float(np.std(rand))}


def linkage_tree(X: np.ndarray, method: str, metric: str = "euclidean") -> np.ndarray:
    if method == "ward":
        return linkage(X, "ward")
    return linkage(pdist(X, metric), method)


def cut_tree(Z: np.ndarray, K: int) -> np.ndarray:
    return fcluster(Z, K, criterion="maxclust")


def k_distance(X: np.ndarray, k: int) -> np.ndarray:
    """Distance of every point to its k-th neighbour, sorted (DBSCAN k-distance plot)."""
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return np.sort(d[:, k])


def knee(curve: np.ndarray) -> int:
    """Index of the point furthest from the chord between the two ends of the curve."""
    x = np.linspace(0, 1, len(curve))
    y = (curve - curve[0]) / (curve[-1] - curve[0])
    return int(np.argmax(np.abs(y - x)))


def dbscan(X: np.ndarray, min_pts: int) -> tuple[np.ndarray, float]:
    curve = k_distance(X, min_pts)
    eps = float(curve[knee(curve)])
    return DBSCAN(eps=eps, min_samples=min_pts, n_jobs=-1).fit_predict(X), eps


# --- association rules (DM1) ---------------------------------------------------------------------

LEVELS = ("low", "med", "high")


def tertile_edges(X: pd.DataFrame) -> pd.DataFrame:
    """1/3 and 2/3 quantiles of each descriptor, computed on train rows only."""
    return X.quantile([1 / 3, 2 / 3]).T.set_axis(["q1", "q2"], axis=1)


def discretise(X: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per item, e.g. 'yellow_ratio=high' (DM2 discretisation)."""
    out = {}
    for name, (q1, q2) in edges.iterrows():
        v = X[name].to_numpy()
        level = (v > q1).astype(int) + (v > q2)
        for i, tag in enumerate(LEVELS):
            out[f"{name}={tag}"] = level == i
    return pd.DataFrame(out, index=X.index)


def class_rules(items: pd.DataFrame, targets: pd.DataFrame, min_support=0.02, min_confidence=0.6,
                min_lift=1.5, max_antecedent=3) -> pd.DataFrame:
    """Apriori rules 'descriptor levels -> class' (or healthy=yes/no). Targets are only consequents."""
    from mlxtend.frequent_patterns import apriori

    rows = []
    frequent = apriori(items, min_support=min_support, use_colnames=True, max_len=max_antecedent)
    T = targets.to_numpy()
    prior = T.mean(axis=0)
    for sup_a, itemset in zip(frequent["support"], frequent["itemsets"]):
        covered = items[list(itemset)].to_numpy().all(axis=1)
        both = T[covered].sum(axis=0) / len(items)
        for j, target in enumerate(targets.columns):
            conf = both[j] / sup_a
            if both[j] >= min_support and conf >= min_confidence and conf >= min_lift * prior[j]:
                rows.append({"antecedent": " & ".join(sorted(itemset)), "consequent": target,
                             "n_items": len(itemset), "support": both[j], "confidence": conf,
                             "lift": conf / prior[j]})
    cols = ["antecedent", "consequent", "n_items", "support", "confidence", "lift"]
    return pd.DataFrame(rows, columns=cols)


def score_rule(rule, items: pd.DataFrame, targets: pd.DataFrame) -> dict[str, float]:
    """Support, confidence and lift of one mined rule on other transactions (test split)."""
    covered = items[rule.antecedent.split(" & ")].to_numpy().all(axis=1)
    hit = targets[rule.consequent].to_numpy()
    conf = hit[covered].mean() if covered.any() else np.nan
    return {"support_test": float((covered & hit).mean()), "confidence_test": float(conf),
            "lift_test": float(conf / hit.mean()) if hit.any() else np.nan}


def rule_classifier(rules: pd.DataFrame, items: pd.DataFrame) -> np.ndarray:
    """First matching rule by confidence, then support (Liu et al. 1998); '' when no rule matches."""
    pred = np.full(len(items), "", dtype=object)
    for r in rules.sort_values(["confidence", "support"], ascending=False).itertuples():
        covered = items[r.antecedent.split(" & ")].to_numpy().all(axis=1)
        pred[covered & (pred == "")] = r.consequent
    return pred
