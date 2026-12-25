"""WP4 pattern mining: runs T4.1 to T4.7 and writes results/wp4_*.csv and figures/fig4x_*.png.

Usage:  python -m src.wp4 {selection,reduction,clustering,within_crop,similarity,rules,symptoms,timing,all}

Inputs: WP3 features (row i = image i of the index) and data/split.csv from T1.6 (image_id, split,
group_id). Without split.csv a provisional 80/20 split is used and everything goes to
results/provisional/ and figures/provisional/, which Git ignores.
Only pixel features are used as inputs. Crop, disease and healthy/diseased, parsed from the class
label, are only used as targets or to evaluate.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from minisom import MiniSom
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config, mining, plotting
from src.config import CLASSES, CROP_COLORS, CROPS, SEED
from src.evaluation import contingency, external_metrics, internal_metrics

FAMILIES = {"col_": "color", "tex_": "texture", "shp_": "shape", "les_": "lesion"}
SPACES = {"hc": "handcrafted, leaf only", "hc_full": "handcrafted, full image", "vgg16": "VGG16"}
RANKINGS = {"variance": "variance", "laplacian": "Laplacian score", "rf_entropy": "forest (entropy)",
            "rf_gini": "forest (Gini)", "l1_svm": "L1 SVM", "mean_rank": "mean rank", "forward": "forward search",
            "backward": "backward search"}
K_RANGE = range(2, 61)
WITHIN_CROPS = ("Tomato", "Apple", "Grape", "Corn_(maize)")

# rule descriptors (T4.6) and the hc_leaf column behind each of them
DESCRIPTORS = {
    "yellow_ratio": "les_yellow_ratio",
    "brown_ratio": "les_brown_ratio",
    "lesion_ratio": "les_area_ratio",
    "lesion_count": "les_blob_count",
    "mean_hue": "col_hsv_mean_h",
    "mean_saturation": "col_hsv_mean_s",
    "glcm_contrast": "tex_glcm_contrast_00",
    "glcm_homogeneity": "tex_glcm_homogeneity_00",
    "circularity": "shp_circularity",
}


# --- data ----------------------------------------------------------------------------------------

@dataclass
class Data:
    label: np.ndarray
    train: np.ndarray   # row numbers
    test: np.ndarray
    groups: np.ndarray  # near-duplicate group of every row
    sub: np.ndarray     # PV-Sub
    official: bool      # False = provisional split

    @cached_property
    def X(self) -> pd.DataFrame:
        X = pd.read_parquet(config.FEATURES / "hc_leaf.parquet")
        if len(X) != len(self.label):
            raise ValueError("hc_leaf.parquet and class_labels.npy do not have the same rows")
        return X

    @cached_property
    def crop(self) -> np.ndarray:
        return np.array([c.split("___")[0] for c in self.label])

    @cached_property
    def disease(self) -> np.ndarray:
        return np.array([c.split("___")[1] for c in self.label])

    @cached_property
    def healthy(self) -> np.ndarray:
        return self.disease == "healthy"

    def targets(self, rows) -> dict[str, np.ndarray]:
        return {"crop": self.crop[rows], "disease": self.disease[rows], "healthy": self.healthy[rows]}

    def out(self, base):
        path = base if self.official else base / "provisional"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save(self, df: pd.DataFrame, name: str) -> None:
        df.to_csv(self.out(config.RESULTS) / f"{name}.csv", index=False, float_format="%.6g")

    def savefig(self, fig, name: str) -> None:
        fig.savefig(self.out(config.FIGURES) / f"{name}.png")
        plt.close(fig)


def load() -> Data:
    label = np.load(config.FEATURES / "class_labels.npy")
    n = len(label)
    path = config.DATA / "split.csv"
    if path.exists():
        split = pd.read_csv(path)
        groups = np.full(n, -1)
        groups[split["image_id"]] = split["group_id"]
        train, test = (np.sort(split.loc[split["split"] == s, "image_id"]) for s in ("train", "test"))
        sub = np.sort(pd.read_csv(config.DATA / "subset_index.csv")["image_id"])
        if not set(sub) <= set(train):
            raise ValueError("subset_index.csv must contain train rows only")
        return Data(label, train, test, groups, sub, True)

    print("data/split.csv is missing (T1.6): provisional split, outputs in results/provisional/")
    rng = np.random.default_rng(SEED)
    train, test, sub = [], [], []
    for c in np.unique(label):
        rows = rng.permutation(np.flatnonzero(label == c))
        n_test = round(0.2 * len(rows))
        test.extend(rows[:n_test])
        train.extend(rows[n_test:])
        sub.extend(rows[n_test:n_test + 300])
    return Data(label, np.sort(train), np.sort(test), np.arange(n), np.sort(sub), False)


def family(feature: str) -> str:
    return FAMILIES[feature[:4]]


# --- T4.1 feature selection ----------------------------------------------------------------------

def wrapper_orders(X: pd.DataFrame, y, groups, max_features: int = 20) -> dict[str, list[str]]:
    """Forward and backward search with kNN (k=5) and grouped 5-fold CV. Returns features, best first.

    Written by hand: the search of mlxtend 0.25 does not run with scikit-learn 1.10, and the one of
    scikit-learn does not return the order of the features.
    """
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups))
    Z = X.to_numpy()
    orders = {"forward": mining.forward_search(Z, y, folds, min(max_features, Z.shape[1])),
              "backward": mining.backward_search(Z, y, folds)[:max_features]}
    return {name: [X.columns[i] for i in order] for name, order in orders.items()}


def run_selection(d: Data, wrapper_per_class: int = 100) -> pd.DataFrame:
    X, y = d.X, d.label
    Xtr, Xsub = X.iloc[d.train], X.iloc[d.sub].reset_index(drop=True)
    ysub, gsub = y[d.sub], d.groups[d.sub]

    scores = pd.DataFrame({"feature": X.columns, "family": [family(f) for f in X.columns]})
    scores["variance"] = mining.variance_score(Xtr)
    scores["laplacian"] = mining.laplacian_score(StandardScaler().fit_transform(Xsub))
    scores["rf_entropy"] = mining.forest_importance(Xtr, y[d.train], "entropy")
    scores["rf_gini"] = mining.forest_importance(Xtr, y[d.train], "gini")
    scores["l1_svm"] = mining.l1_svm_weights(Xsub, ysub)
    methods = ["variance", "laplacian", "rf_entropy", "rf_gini", "l1_svm"]
    for m in methods:
        scores[f"rank_{m}"] = scores[m].rank(ascending=m == "laplacian", method="first").astype(int)
    scores["mean_rank"] = scores[[f"rank_{m}" for m in methods]].mean(axis=1)

    pairs_file = config.RESULTS / "wp2_redundant_pairs.csv"
    pairs = pd.read_csv(pairs_file) if pairs_file.exists() else mining.correlated_pairs(Xtr)
    pairs = {frozenset(p) for p in pairs.iloc[:, :2].to_numpy()}
    orders = {m: list(scores.sort_values(f"rank_{m}")["feature"]) for m in methods}
    orders["mean_rank"] = list(scores.sort_values("mean_rank")["feature"])

    # wrappers: only features that are not redundant, and fewer images, because of the running time
    candidates = mining.drop_redundant(orders["rf_entropy"], pairs)
    small = pd.Series(np.arange(len(ysub))).groupby(ysub).head(wrapper_per_class).to_numpy()
    wrappers = wrapper_orders(Xsub.loc[small, candidates], ysub[small], gsub[small])
    for name, order in wrappers.items():
        scores[f"rank_{name}"] = scores["feature"].map({f: i + 1 for i, f in enumerate(order)})
    d.save(scores.sort_values("mean_rank"), "wp4_feature_ranking")

    # course experiment (DM2.5): quality against the number of selected features
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xsub, ysub, gsub))
    sizes = [k for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100) if k < X.shape[1]] + [X.shape[1]]

    def point(name, order, k):
        Z = Xsub[order[:k]].to_numpy()
        row = {"ranking": name, "n_features": k, "knn_accuracy": mining.knn_cv_accuracy(Z, ysub, folds)}
        # the rankings have seen the validation folds; the test images were never used (reported only)
        both = np.vstack([Z, X[order[:k]].to_numpy()[d.test]])
        split = [(np.arange(len(Z)), np.arange(len(Z), len(both)))]
        row["knn_accuracy_test"] = mining.knn_cv_accuracy(both, np.r_[ysub, y[d.test]], split)
        if name in ("variance", "laplacian"):
            labels = KMeans(len(CLASSES), n_init=5, random_state=SEED).fit_predict(StandardScaler().fit_transform(Z))
            m = external_metrics(ysub, labels)
            row |= {"kmeans_accuracy": m["accuracy"], "kmeans_nmi": m["nmi"]}
        return row

    all_orders = orders | wrappers
    curves = pd.DataFrame(Parallel(n_jobs=4)(
        delayed(point)(name, order, k) for name, order in all_orders.items() for k in sizes if k <= len(order)))
    d.save(curves, "wp4_selection_curves")

    tau = pd.DataFrame([{"ranking_a": a, "ranking_b": b,
                         "kendall_tau": kendalltau(scores[f"rank_{a}"], scores[f"rank_{b}"])[0]}
                        for i, a in enumerate(methods) for b in methods[i + 1:]])
    d.save(tau, "wp4_ranking_agreement")

    # hand-over to T5.4: best full ranking by CV on train, without redundant pairs
    mid = curves[curves["n_features"].isin([10, 20, 50]) & curves["ranking"].isin(orders)]
    best = mid.groupby("ranking")["knn_accuracy"].mean().idxmax()
    top = mining.drop_redundant(orders[best], pairs)
    selected = {"ranking": best, "top_k": top[:50], "top_10": top[:10], "top_20": top[:20], "top_50": top[:50],
                "redundant_pairs": "wp2_redundant_pairs.csv" if pairs_file.exists() else "|r| > 0.9 on train"}
    (d.out(config.RESULTS) / "wp4_selected_features.json").write_text(json.dumps(selected, indent=2) + "\n")

    _plot_importance(d, scores, methods)
    _plot_curves(d, curves)
    return scores


def _plot_importance(d: Data, scores: pd.DataFrame, methods: list[str]) -> None:
    # 1 = best feature, 0 = worst; the mean per family does not depend on the family size
    rel = 1 - (scores[[f"rank_{m}" for m in methods]] - 1) / (len(scores) - 1)
    rel.columns = [RANKINGS[m] for m in methods]
    by_family = rel.groupby(scores["family"]).mean().reindex(FAMILIES.values())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), gridspec_kw={"width_ratios": [1.6, 1]})
    by_family.plot.bar(ax=axes[0], width=0.8, rot=0)
    axes[0].axhline(0.5, color="gray", lw=0.8, ls="--")
    axes[0].set(xlabel="", ylabel="mean relative rank (1 = best)", title="(a) Rank of the features by family")
    axes[0].set_ylim(0, 1)
    axes[0].legend(ncol=3, fontsize=7, loc="upper center")
    share = scores.groupby("family")[["rf_entropy", "rf_gini"]].sum().reindex(FAMILIES.values())
    share.columns = [RANKINGS[m] for m in share.columns]
    share.index = [f"{f}\n({n})" for f, n in scores["family"].value_counts().reindex(share.index).items()]
    share.plot.bar(ax=axes[1], width=0.7, rot=0)
    axes[1].set(xlabel="(number of features)", ylabel="sum of importances", title="(b) Random forest")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    d.savefig(fig, "fig41_importance_by_family")


def _plot_curves(d: Data, curves: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for name, g in curves.groupby("ranking", sort=False):
        axes[0].plot(g["n_features"], g["knn_accuracy"], marker="o", ms=3, lw=1.2, label=RANKINGS[name])
        if name in ("variance", "laplacian"):
            axes[1].plot(g["n_features"], g["kmeans_accuracy"], marker="o", ms=3, label=RANKINGS[name])
            axes[2].plot(g["n_features"], g["kmeans_nmi"], marker="o", ms=3, label=RANKINGS[name])
    for ax, title, ylab in zip(axes, ("(a) kNN, 5-fold CV", "(b) k-means, K = 38", "(c) k-means, K = 38"),
                               ("accuracy", "clustering accuracy", "NMI")):
        ax.set(xscale="log", xlabel="number of features", ylabel=ylab, title=title)
        ax.legend(fontsize=7)
    axes[0].legend(fontsize=6, loc="lower right", handlelength=1.3, labelspacing=0.25, borderpad=0.3)  # off the curves
    fig.tight_layout()
    d.savefig(fig, "fig46_selection_curves")


# --- T4.2 reduced spaces -------------------------------------------------------------------------

def hc_pca(variance: float = 0.9, max_z: float = 5):
    """Z-score and PCA of the handcrafted features.

    The z-scores are clipped to [-5, 5]: some histogram bins are almost always 0 and reach z = 100 on a
    few images, which then form clusters of their own.
    """
    clip = FunctionTransformer(np.clip, kw_args={"a_min": -max_z, "a_max": max_z})
    return make_pipeline(StandardScaler(), clip, PCA(variance, svd_solver="full"))


def run_reduction(d: Data) -> pd.DataFrame:
    """Z-score + PCA for the handcrafted features, truncated SVD for HOG and VGG16, fitted on train."""
    rows = []

    def store(name, model, X):
        model.fit(X[d.train])
        Z = model.transform(X).astype(np.float32)
        last = model[-1]
        np.save(config.FEATURES / f"reduced_{name}.npy", Z)
        rows.append({"space": name, "method": type(last).__name__, "d": X.shape[1], "p": Z.shape[1],
                     "explained_variance": last.explained_variance_ratio_.sum()})

    for name, file in (("hc", "hc_leaf"), ("hc_full", "hc_full")):
        X = pd.read_parquet(config.FEATURES / f"{file}.parquet").to_numpy(dtype=np.float32)
        store(name, hc_pca(), X)
    for name, file in (("hog", "hog"), ("vgg16", "vgg16_color")):
        path = config.FEATURES / f"{file}.npy"
        if not path.exists():
            print(f"{path.name} is missing: skipped")
            continue
        X = np.load(path).astype(np.float32)
        store(name, make_pipeline(TruncatedSVD(100, random_state=SEED)), X)
    out = pd.DataFrame(rows)
    d.save(out, "wp4_reduced_spaces")
    return out


def reduced(name: str) -> np.ndarray | None:
    path = config.FEATURES / f"reduced_{name}.npy"
    return np.load(path) if path.exists() else None


# --- T4.3 global clustering ----------------------------------------------------------------------

def cluster_row(X, labels, targets, **info) -> dict:
    """One line of wp4_clustering_metrics.csv; DBSCAN noise (-1) is left out of the metrics."""
    ok = labels >= 0
    row = info | {"n_clusters": len(np.unique(labels[ok])), "noise_share": float((~ok).mean())}
    if row["n_clusters"] > 1:
        row |= internal_metrics(X[ok], labels[ok])
        for t, y in targets.items():
            row |= {f"{k}_{t}": v for k, v in external_metrics(y[ok], labels[ok]).items()}
    return row


def fit_som(X: np.ndarray, side: int = 20) -> tuple[MiniSom, np.ndarray]:
    som = MiniSom(side, side, X.shape[1], sigma=side / 4, learning_rate=0.5, topology="hexagonal",
                  neighborhood_function="gaussian", random_seed=SEED)
    Xs = X / X.std()
    som.pca_weights_init(Xs)
    som.train(Xs, 10 * len(X), random_order=True)
    winners = np.array([som.winner(x) for x in Xs])
    return som, winners


def run_clustering(d: Data) -> pd.DataFrame:
    targets = d.targets(d.sub)
    n_disease = len(np.unique(targets["disease"]))
    cuts = {"healthy": 2, "crop": len(CROPS), "disease": n_disease, "class": len(CLASSES)}
    rows, curves, trees = [], {}, {}
    for space in SPACES:
        Z = reduced(space)
        if Z is None:
            print(f"reduced_{space}.npy is missing: skipped")
            continue
        X = Z[d.sub].astype(float)

        def kmeans(K):
            r = mining.kmeans_runs(X, K)
            return cluster_row(X, r["labels"], targets, space=space, method="k-means", K=K,
                               stability_mean=r["stability_mean"], stability_std=r["stability_std"])

        rows += Parallel(n_jobs=-1)(delayed(kmeans)(K) for K in K_RANGE)
        for method in ("single", "complete", "average", "ward"):
            tree = mining.linkage_tree(X, method)
            if space == "hc":
                trees[method] = tree
            for K in cuts.values():
                rows.append(cluster_row(X, mining.cut_tree(tree, K), targets, space=space,
                                        method=f"hierarchical ({method})", K=K))
        for min_pts in (5, 10):
            labels, eps = mining.dbscan(X, min_pts)
            curves[space, min_pts] = (mining.k_distance(X, min_pts), eps)
            rows.append(cluster_row(X, labels, targets, space=space, method="DBSCAN", min_pts=min_pts, eps=eps))
        som, win = fit_som(X)
        rows.append(cluster_row(X, win[:, 0] * 20 + win[:, 1], targets, space=space, method="SOM 20x20"))
        if space == "hc":
            _plot_som(d, som, win)
    out = pd.DataFrame(rows)
    d.save(out, "wp4_clustering_metrics")
    _plot_cluster_selection(d, out)
    _plot_kdistance(d, curves)
    _plot_trees(d, trees)
    return out


def _plot_cluster_selection(d: Data, df: pd.DataFrame) -> None:
    km = df[df["method"] == "k-means"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6))
    for i, (space, g) in enumerate(km.groupby("space", sort=False)):
        c = f"C{i}"
        axes[0, 0].plot(g["K"], g["intra_var"] / (g["intra_var"] + g["inter_var"]), color=c, label=SPACES[space])
        axes[0, 1].plot(g["K"], g["stability_mean"], color=c, label=SPACES[space])
        axes[1, 0].plot(g["K"], g["davies_bouldin"], color=c, label=SPACES[space])
        axes[1, 1].plot(g["K"], g["nmi_crop"], color=c, label=f"{SPACES[space]}: crop")
        axes[1, 1].plot(g["K"], g["nmi_disease"], color=c, ls="--", label=f"{SPACES[space]}: disease")
    for ax, title, ylab in zip(axes.ravel(), ("(a) Elbow curve", "(b) Stability over 10 runs",
                                              "(c) Davies-Bouldin (lower is better)", "(d) NMI with crop and disease"),
                               ("intra-cluster / total variance", "mean Rand index", "Davies-Bouldin", "NMI")):
        ax.set(xlabel="number of clusters K", ylabel=ylab, title=title)
        ax.legend(fontsize=6)
    fig.tight_layout()
    d.savefig(fig, "fig42_cluster_selection")


def _plot_som(d: Data, som: MiniSom, win: np.ndarray) -> None:
    """U-matrix, main crop and share of diseased images of every node."""
    xx, yy = som.get_euclidean_coordinates()
    side = xx.shape[0]
    node = win[:, 0] * side + win[:, 1]
    crop, sick = d.crop[d.sub], ~d.healthy[d.sub]
    main = pd.Series(crop).groupby(node).agg(lambda s: s.mode()[0])
    share = pd.Series(sick).groupby(node).mean()
    size = pd.Series(1, index=node).groupby(level=0).sum()
    px, py = xx.ravel(), yy.ravel() * np.sqrt(3) / 2
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4))
    area = 15 + 55 * np.sqrt(size / size.max())
    grid = axes[0].scatter(px, py, c=som.distance_map().ravel(), cmap="bone_r", marker="h", s=85, linewidths=0)
    axes[1].scatter(px[main.index], py[main.index], c=[CROP_COLORS[c] for c in main], marker="h", s=area, linewidths=0)
    sick_map = axes[2].scatter(px[share.index], py[share.index], c=share, cmap="RdYlGn_r", vmin=0, vmax=1,
                               marker="h", s=area, linewidths=0)
    for ax, title in zip(axes, ("(a) U-matrix", "(b) Main crop of each node", "(c) Healthy or diseased")):
        ax.set(xticks=[], yticks=[], aspect="equal", title=title)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    bar = dict(orientation="horizontal", fraction=0.05, pad=0.03)
    fig.colorbar(grid, ax=axes[0], label="distance to the neighbours", **bar)
    fig.colorbar(sick_map, ax=axes[2], label="share of diseased images", **bar)
    handles = [plt.Line2D([], [], marker="h", ls="", color=CROP_COLORS[c], label=c.split("_")[0].strip(","))
               for c in CROPS if c in set(main)]
    fig.colorbar(sick_map, ax=axes[1], **bar).ax.set_visible(False)  # keeps the three panels aligned
    axes[1].legend(handles=handles, fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                   frameon=False, handletextpad=0.1, columnspacing=0.8)
    fig.tight_layout()
    d.savefig(fig, "fig45_som_map")


def _plot_kdistance(d: Data, curves: dict) -> None:
    spaces = list(dict.fromkeys(s for s, _ in curves))
    fig, axes = plt.subplots(1, len(spaces), figsize=(3.4 * len(spaces), 2.8), squeeze=False)
    for ax, space in zip(axes[0], spaces):
        for i, k in enumerate((5, 10)):
            curve, eps = curves[space, k]
            ax.plot(curve, color=f"C{i}", label=f"minPts = {k}, $\\varepsilon$ = {eps:.2f}")
            ax.axhline(eps, color=f"C{i}", lw=0.7, ls="--")
        ax.set(xlabel="images, sorted", ylabel="distance to the k-th neighbour", title=SPACES[space])
        ax.legend(fontsize=7)
    fig.tight_layout()
    d.savefig(fig, "fig48_kdistance")


def _plot_trees(d: Data, trees: dict) -> None:
    if not trees:
        return
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (method, tree) in zip(axes, trees.items()):
        dendrogram(tree, truncate_mode="lastp", p=len(CLASSES), no_labels=True, ax=ax, color_threshold=0,
                   above_threshold_color="#1f77b4")
        ax.set(title=f"{method} linkage", ylabel="distance" if method == "single" else "", xlabel="last 38 clusters")
        ax.grid(False)
    fig.tight_layout()
    d.savefig(fig, "fig47_linkages")


# --- T4.4 clustering within a crop ---------------------------------------------------------------

def disease_name(disease: str) -> str:
    """'Cercospora_leaf_spot Gray_leaf_spot' -> 'Gray leaf spot', 'Esca_(Black_Measles)' -> 'Esca'."""
    short = {"Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot",
             "Spider_mites Two-spotted_spider_mite": "Spider mites",
             "Tomato_Yellow_Leaf_Curl_Virus": "Yellow leaf curl virus", "Tomato_mosaic_virus": "Mosaic virus"}
    return short.get(disease, disease.split("_(")[0].replace("_", " ").strip())


def run_within_crop(d: Data) -> pd.DataFrame:
    Z = reduced("hc")
    rows, tables = [], []
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    for ax, crop in zip(axes.ravel(), WITHIN_CROPS):
        sub = d.sub[d.crop[d.sub] == crop]
        X, y = Z[sub].astype(float), d.disease[sub]
        K = len(np.unique(y))
        found = {"k-means": mining.kmeans_runs(X, K)["labels"],
                 "hierarchical (complete)": mining.cut_tree(mining.linkage_tree(X, "complete"), K)}
        for method, labels in found.items():
            rows.append({"crop": crop, "method": method, "K": K} | external_metrics(y, labels) | internal_metrics(X, labels))
            t = pd.crosstab(pd.Series(y, name="disease"), pd.Series(labels, name="cluster"))
            tables.append(t.stack().rename("n_images").reset_index().assign(crop=crop, method=method))
        M = contingency(y, found["k-means"])
        M = M[:, np.argsort(M.argmax(0))] / M.sum(1, keepdims=True)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(xticks=range(K), xticklabels=range(1, K + 1), yticks=range(K), xlabel="k-means cluster",
               yticklabels=[disease_name(s) for s in np.unique(y)],
               title=f"{crop.split('_')[0]}: NMI = {external_metrics(y, found['k-means'])['nmi']:.2f}")
        ax.tick_params(labelsize=7)
        ax.grid(False)
        for i, j in zip(*np.where(M >= 0.1)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6, color="white" if M[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=axes, label="share of the class", shrink=0.7)
    d.savefig(fig, "fig43_within_crop")
    out = pd.DataFrame(rows)
    d.save(out, "wp4_within_crop")
    d.save(pd.concat(tables)[["crop", "method", "disease", "cluster", "n_images"]], "wp4_within_crop_tables")
    return out


# --- T4.5 disease similarity tree ----------------------------------------------------------------

def mantel(D: np.ndarray, C: np.ndarray, n_perm: int = 999) -> tuple[float, float]:
    """Spearman correlation of two class x class matrices; p-value by permuting the classes.

    The 703 pairs share the same 38 classes, so the usual p-value would be too small.
    """
    iu = np.triu_indices(len(D), 1)
    rho = spearmanr(D[iu], C[iu])[0]
    rng = np.random.default_rng(SEED)
    perm = [rng.permutation(len(D)) for _ in range(n_perm)]
    null = np.array([spearmanr(D[iu], C[np.ix_(p, p)][iu])[0] for p in perm])
    return float(rho), float((1 + (np.abs(null) >= abs(rho)).sum()) / (n_perm + 1))


def run_similarity(d: Data) -> pd.DataFrame:
    Z = reduced("hc")[d.train]
    y = d.label[d.train]
    centroids = np.stack([Z[y == c].mean(0) for c in CLASSES])
    D = squareform(pdist(centroids, "cosine"))
    names = [plotting.short_label(c) for c in CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.4))
    for ax, method in zip(axes, ("average", "complete")):
        dendrogram(mining.linkage_tree(centroids, method, "cosine"), labels=names, orientation="right", ax=ax,
                   color_threshold=0, above_threshold_color="#444444", leaf_font_size=6.5)
        for t in ax.get_yticklabels():
            t.set_color(CROP_COLORS[CLASSES[names.index(t.get_text())].split("___")[0]])
        ax.set(xlabel="cosine distance", title=f"{method} linkage")
        ax.grid(False)
    fig.tight_layout()
    d.savefig(fig, "fig44_dendrogram")

    i, j = np.triu_indices(len(CLASSES), 1)
    out = pd.DataFrame({"class_a": np.array(CLASSES)[i], "class_b": np.array(CLASSES)[j], "cosine_distance": D[i, j]})
    path = d.out(config.RESULTS) / "wp5_confusion.csv"
    if path.exists():
        cm = pd.read_csv(path).set_index("true_label").loc[CLASSES, CLASSES].to_numpy()
        C = (cm + cm.T) / 2
        out["confusion_rate"] = C[i, j]
        rho, p = mantel(D, C)
        d.save(pd.DataFrame([{"spearman_rho": rho, "p_permutation": p, "n_pairs": len(out)}]), "wp4_similarity_spearman")
    else:
        print("wp5_confusion.csv (T5.11) is missing: no Spearman correlation yet")
    out = out.sort_values("cosine_distance")
    d.save(out, "wp4_similarity_vs_confusion")
    return out


# --- T4.6 class association rules ----------------------------------------------------------------

def rule_descriptors(X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({name: X[col] for name, col in DESCRIPTORS.items() if col in X})
    lbp = X[[c for c in X if c.startswith("tex_lbp8_")]].to_numpy(dtype=float)
    p = lbp / lbp.sum(axis=1, keepdims=True)
    out["lbp_entropy"] = -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)
    return out


def prune(rules: pd.DataFrame) -> pd.DataFrame:
    """Drop a rule when a shorter rule with part of its items is at least as confident."""
    keep = []
    for _, g in rules.groupby("consequent"):
        kept = []
        for r in g.sort_values(["n_items", "confidence"], ascending=[True, False]).itertuples():
            items = set(r.antecedent.split(" & "))
            if not any(s <= items and conf >= r.confidence for s, conf in kept):
                kept.append((items, r.confidence))
                keep.append(r.Index)
    return rules.loc[sorted(keep)]


def run_rules(d: Data) -> pd.DataFrame:
    """Tertiles and rules per crop, both from train rows; support, confidence and lift again on test."""
    desc = rule_descriptors(d.X)
    all_rules, tested, coverage, bins = [], [], [], []
    for crop in CROPS:
        tr, te = (rows[d.crop[rows] == crop] for rows in (d.train, d.test))
        classes = np.unique(d.disease[tr])
        if len(classes) < 2:
            continue  # one class: confidence 1 and lift 1 for every rule
        edges = mining.tertile_edges(desc.iloc[tr])
        bins.append(edges.rename_axis("descriptor").reset_index().assign(crop=crop))
        items = {s: mining.discretise(desc.iloc[r], edges) for s, r in (("train", tr), ("test", te))}

        def targets(rows):
            t = {f"class={crop}___{c}": d.disease[rows] == c for c in classes}
            t |= {"healthy=yes": d.healthy[rows], "healthy=no": ~d.healthy[rows]}
            return pd.DataFrame(t, index=rows)

        T = {"train": targets(tr), "test": targets(te)}
        rules = mining.class_rules(items["train"], T["train"])
        if rules.empty:
            continue
        rules = prune(rules).sort_values(["consequent", "lift", "support"], ascending=[True, False, False])
        rules.insert(0, "crop", crop)
        all_rules.append(rules)
        top = rules.groupby("consequent").head(3)
        tested.append(top.join(pd.DataFrame([mining.score_rule(r, items["test"], T["test"]) for r in top.itertuples()],
                                            index=top.index)))
        # coverage and accuracy of the reported rules only
        class_rules = top[top["consequent"].str.startswith("class=")]
        pred = mining.rule_classifier(class_rules, items["test"])
        truth = "class=" + crop + "___" + pd.Series(d.disease[te])
        hit = pred != ""
        coverage.append({"crop": crop, "n_classes": len(classes), "n_rules_mined": len(rules),
                         "classes_with_rules": class_rules["consequent"].nunique(), "coverage_test": hit.mean(),
                         "accuracy_covered_test": (pred == truth)[hit].mean() if hit.any() else np.nan,
                         "majority_class_test": truth.value_counts(normalize=True).iloc[0]})
    d.save(pd.concat(bins)[["crop", "descriptor", "q1", "q2"]], "wp4_rule_bins")
    d.save(pd.concat(all_rules), "wp4_rules")
    tested = pd.concat(tested)
    d.save(tested, "wp4_rules_test")
    d.save(pd.DataFrame(coverage), "wp4_rules_coverage")
    return tested


# --- T4.7 rules against known symptoms -----------------------------------------------------------

def run_symptoms(d: Data) -> pd.DataFrame:
    """Compare the items of the top 3 rules of a disease with the items expected from its symptoms.

    configs/known_symptoms.csv was filled in from extension fact sheets before the rules were mined.
    yes = expected items found, none contradicted; partly = some found, some contradicted;
    no = no expected item in the rules.
    """
    rules = pd.read_csv(d.out(config.RESULTS) / "wp4_rules_test.csv")
    known = pd.read_csv(config.CONFIGS / "known_symptoms.csv")
    rows = []
    for k in known.itertuples():
        mine = rules[rules["consequent"] == f"class={k._1}"]
        items = {i for a in mine["antecedent"] for i in a.split(" & ")}
        expected = set(k.expected_items.split(";"))
        found = expected & items
        names = {e.split("=")[0] for e in expected}
        against = {i for i in items if i.split("=")[0] in names and i.endswith(("=low", "=high")) and i not in expected}
        if mine.empty:
            verdict = "no rule"
        elif not found:
            verdict = "no"
        else:
            verdict = "partly" if against else "yes"
        rows.append({"class": k._1, "mined_pattern": " | ".join(mine["antecedent"]), "known_symptom": k.known_symptom,
                     "expected_items": k.expected_items, "found": ";".join(sorted(found)),
                     "contradicted": ";".join(sorted(against)), "agreement": verdict,
                     "source_name": k.source_name, "source_url": k.source_url})
    out = pd.DataFrame(rows)
    d.save(out, "wp4_rules_vs_symptoms")
    return out


# --- running time, for the complexity table (README §7.3) ----------------------------------------

def cpu_name() -> str:
    info = Path("/proc/cpuinfo")  # on Linux, platform.processor() only gives the architecture
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def run_timing(d: Data, n_runs: int = 3) -> pd.DataFrame:
    """Median time of n_runs runs of each method, with the data and the settings of T4.1 to T4.6.

    Run it alone: the other tasks use every core.
    """
    Xtr = d.X.iloc[d.train].to_numpy(dtype=np.float32)
    Xsub = StandardScaler().fit_transform(d.X.iloc[d.sub])
    Z = reduced("hc")[d.sub].astype(float)
    K = len(CLASSES)

    desc = rule_descriptors(d.X)
    baskets = []
    for crop in CROPS:
        rows = d.train[d.crop[d.train] == crop]
        classes = np.unique(d.disease[rows])
        if len(classes) > 1:
            items = mining.discretise(desc.iloc[rows], mining.tertile_edges(desc.iloc[rows]))
            baskets.append((items, pd.DataFrame({c: d.disease[rows] == c for c in classes}, index=rows)))
    n_baskets = sum(len(items) for items, _ in baskets)

    jobs = {
        "PCA": (Xtr.shape, "z-score, 90 % of the variance", lambda: hc_pca().fit(Xtr)),
        "Laplacian score": (Xsub.shape, "k = 5", lambda: mining.laplacian_score(Xsub)),
        "k-means": (Z.shape, f"K = {K}, 10 random starts",
                    lambda: KMeans(K, init="random", n_init=10, random_state=SEED).fit(Z)),
        "hierarchical clustering": (Z.shape, "complete linkage", lambda: mining.linkage_tree(Z, "complete")),
        "DBSCAN": (Z.shape, "minPts = 5, with the k-distance curve", lambda: mining.dbscan(Z, 5)),
        "SOM": (Z.shape, "20 x 20 neurons, 10 steps per image", lambda: fit_som(Z)),
        "Apriori": ((n_baskets, desc.shape[1]), f"{len(baskets)} crops, 3 levels per descriptor",
                    lambda: [mining.class_rules(*b) for b in baskets]),
    }
    hardware, out = cpu_name(), []
    for method, ((n, m), settings, job) in jobs.items():
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            job()
            times.append(time.perf_counter() - start)
        out.append({"method": method, "n_samples": n, "n_features": m, "settings": settings,
                    "median_time_s": float(np.median(times)), "n_runs": n_runs, "hardware": hardware})
    out = pd.DataFrame(out)
    d.save(out, "wp4_timing")
    return out


TASKS = {"selection": run_selection, "reduction": run_reduction, "clustering": run_clustering,
         "within_crop": run_within_crop, "similarity": run_similarity, "rules": run_rules, "symptoms": run_symptoms,
         "timing": run_timing}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=[*TASKS, "all"])
    task = parser.parse_args().task
    d = load()
    for name in TASKS if task == "all" else [task]:
        print(f"== {name}")
        TASKS[name](d)


if __name__ == "__main__":
    main()
