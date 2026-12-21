"""Clustering metrics with the course formulas (DM3 Clustering, evaluation part).

External metrics are computed from the contingency table (rows = classes, columns = clusters).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def contingency(y, labels) -> np.ndarray:
    """Counts of class b (rows) in cluster c (columns)."""
    return pd.crosstab(np.asarray(y), np.asarray(labels)).to_numpy(dtype=float)


def external_metrics(y, labels) -> dict[str, float]:
    """Clustering accuracy, NMI (geometric normalisation), Rand and Jaccard (DM3)."""
    M = contingency(y, labels)
    n, n_b, n_c = M.sum(), M.sum(1), M.sum(0)
    # each cluster votes for its largest class
    acc = M.max(0).sum() / n
    nz = M > 0
    mi = (M[nz] * np.log(n * M[nz] / np.outer(n_b, n_c)[nz])).sum()
    h = np.sqrt((n_b * np.log(n_b / n)).sum() * (n_c * np.log(n_c / n)).sum())

    def pairs(v):
        return (v * (v - 1) / 2).sum()

    n11 = pairs(M)
    n10, n01 = pairs(n_b) - n11, pairs(n_c) - n11
    total = pairs(np.array([n]))
    return {
        "accuracy": float(acc),
        "nmi": float(mi / h) if h > 0 else 0.0,
        "rand": float((total - n10 - n01) / total),
        "jaccard": float(n11 / (n11 + n10 + n01)),
    }


def centroids(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cluster ids, cluster means)."""
    ids = np.unique(labels)
    return ids, np.stack([X[labels == k].mean(0) for k in ids])


def diameter(A: np.ndarray, chunk: int = 2000) -> float:
    """Largest pairwise distance inside one cluster, by blocks to limit memory."""
    sq = (A**2).sum(1)
    best = 0.0
    for s in range(0, len(A), chunk):
        d = sq[s:s + chunk, None] + sq[None, :] - 2 * A[s:s + chunk] @ A.T
        best = max(best, float(d.max()))
    return float(np.sqrt(max(best, 0.0)))


def internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Intra/inter-cluster variance, Davies-Bouldin and Dunn (DM3). d = Euclidean distance.

    DB   = 1/K sum_i max_{j != i} (mu_i + mu_j) / d(w_i, w_j), mu_i = mean distance to the centroid w_i
    Dunn = min_{i != j} d(w_i, w_j) / max_l diameter(l)
    """
    X = np.asarray(X, dtype=float)
    ids, W = centroids(X, labels)
    sizes = np.array([(labels == k).sum() for k in ids])
    dist = [np.linalg.norm(X[labels == k] - w, axis=1) for k, w in zip(ids, W)]
    intra = sum((d**2).sum() for d in dist) / len(X)
    inter = (sizes * ((W - X.mean(0)) ** 2).sum(1)).sum() / len(X)
    out = {"intra_var": float(intra), "inter_var": float(inter)}
    if len(ids) < 2:
        return out | {"davies_bouldin": np.nan, "dunn": np.nan}
    mu = np.array([d.mean() for d in dist])
    dw = np.linalg.norm(W[:, None] - W[None], axis=2)
    np.fill_diagonal(dw, np.inf)
    out["davies_bouldin"] = float(((mu[:, None] + mu[None]) / dw).max(1).mean())
    out["dunn"] = float(dw.min() / max(diameter(X[labels == k]) for k in ids))
    return out
