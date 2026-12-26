"""Anomalies and label noise (T1.8), from pixels and class labels only.

Three detectors look for clean images that do not agree with their class:
  - DBSCAN noise of each class, in the reduced handcrafted space of T4.2;
  - distance to the centroid of the class, in the same space: the top 1 % of each class;
  - kNN label disagreement in the VGG16 space: 8 or more of the 10 nearest images have another label.

  python -m src.wp1_anomalies detect    # results/wp1_outliers.csv and the review sheets data/wp1_outlier_review_*.png
  python -m src.wp1_anomalies review    # reads results/wp1_outlier_review.csv, writes wp1_label_noise.csv and fig14

Between the two steps, a person looks at the sheets and fills results/wp1_outlier_review.csv: the 100 first
candidates, and 200 random images. The candidates are not a random sample, so their rate is not the rate of the
dataset. The random images give that rate.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import src.config as config
from src.config import CLASSES, SEED
from src.io_utils import load_rgb, save_results
from src.mining import dbscan
from src.plotting import savefig, short_label
from src.wp4 import hc_pca

MIN_PTS = 5  # as T4.3
TOP_SHARE = 0.01
K, MIN_DISAGREEMENT = 10, 8
N_CANDIDATES, N_RANDOM = 100, 200
CATEGORIES = ("mislabelled", "not a single leaf", "lighting or blur", "rare symptom", "label ok")
FLAGS = ["dbscan_noise", "centroid_flag", "knn_flag"]


# --- detectors -----------------------------------------------------------------------------------

def dbscan_noise(X: np.ndarray, y: np.ndarray, min_pts: int = MIN_PTS) -> np.ndarray:
    """True for the points that DBSCAN leaves out of every cluster of their own class (eps: k-distance curve)."""
    noise = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        noise[rows] = dbscan(X[rows], min_pts)[0] == -1
    return noise


def centroid_distance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance to the centroid of the own class: the quantisation error of k-means with one centroid per class."""
    distance = np.empty(len(y))
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        distance[rows] = np.linalg.norm(X[rows] - X[rows].mean(0), axis=1)
    return distance


def top_share(distance: np.ndarray, y: np.ndarray, share: float = TOP_SHARE) -> np.ndarray:
    """True for the largest distances of every class: `share` of its images, one at least."""
    flags = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        flags[rows[np.argsort(distance[rows])[-max(1, round(share * len(rows))):]]] = True
    return flags


def knn_disagreement(X: np.ndarray, y: np.ndarray, k: int = K, block: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """How many of the k nearest images (cosine) have another label, and the most frequent other label (-1: none)."""
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    count, other = np.empty(len(y), dtype=int), np.full(len(y), -1)
    for start in range(0, len(y), block):
        rows = np.arange(start, min(start + block, len(y)))
        similarity = X[rows] @ X.T
        similarity[np.arange(len(rows)), rows] = -np.inf  # an image is not its own neighbour
        labels = y[np.argpartition(-similarity, k - 1, axis=1)[:, :k]]
        differs = labels != y[rows, None]
        count[rows] = differs.sum(1)
        for i in np.flatnonzero(differs.any(1)):
            other[rows[i]] = np.bincount(labels[i, differs[i]]).argmax()
    return count, other


def rank_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """The flagged images. First the number of detectors, then the neighbours, then the distance to the centroid."""
    df = df.assign(n_detectors=df[FLAGS].sum(axis=1))
    df = df[df["n_detectors"] > 0].sort_values(["n_detectors", "knn_disagreement", "centroid_ratio"],
                                               ascending=False, kind="stable")
    return df.assign(rank=np.arange(1, len(df) + 1)).reset_index(drop=True)


# --- review --------------------------------------------------------------------------------------

def random_sample(ids: np.ndarray, exclude: np.ndarray, n: int = N_RANDOM) -> np.ndarray:
    return np.sort(np.random.default_rng(SEED).choice(np.setdiff1d(ids, exclude), n, replace=False))


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95 % confidence interval of the proportion k / n."""
    low, high = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(low), float(high)


def label_noise(review: pd.DataFrame) -> pd.DataFrame:
    """Share of wrong labels in each sample of the review, with its Wilson interval."""
    unknown = set(review["category"]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown review categories: {sorted(map(str, unknown))}")
    rows = []
    for sample, part in review.groupby("sample"):
        counts = part["category"].value_counts()
        k, n = int(counts.get("mislabelled", 0)), len(part)
        low, high = wilson(k, n)
        rows.append({"sample": sample, "n_images": n, "n_mislabelled": k, "rate": k / n, "ci_low": low, "ci_high": high}
                    | {f"n_{c.replace(' ', '_')}": int(counts.get(c, 0)) for c in CATEGORIES[1:]})
    return pd.DataFrame(rows)


def compare_errors(ranked: pd.DataFrame, test_ids: np.ndarray, error_ids: np.ndarray, n_first: int = N_CANDIDATES
                   ) -> pd.DataFrame:
    """Share of misclassified images among the flagged images of the test split."""
    groups = {"all test images": test_ids, "no detector": np.setdiff1d(test_ids, ranked["image_id"])}
    groups |= {flag: ranked.loc[ranked[flag], "image_id"] for flag in FLAGS}
    groups[f"first {n_first}"] = ranked["image_id"][:n_first]
    rows = []
    for name, ids in groups.items():
        ids = np.intersect1d(ids, test_ids)
        errors = int(np.isin(ids, error_ids).sum())
        rows.append({"images": name, "n_test": len(ids), "n_errors": errors, "error_share": errors / max(1, len(ids))})
    return pd.DataFrame(rows)


# --- tasks ---------------------------------------------------------------------------------------

def _index() -> pd.DataFrame:
    """The clean images: row number, split, class and image file."""
    split = pd.read_csv(config.DATA / "split.csv")[["image_id", "split"]]
    meta = pd.read_csv(config.DATA / "metadata.csv", usecols=["image_id", "label", "color_path"])
    return split.merge(meta, on="image_id", validate="1:1").sort_values("image_id", ignore_index=True)


def _sheets(index: pd.DataFrame, items: pd.DataFrame, name: str, columns: int, rows: int) -> None:
    """Contact sheets: each image, a typical image of its class and, for a candidate, one of the neighbour class."""
    path = index.set_index("image_id")["color_path"]
    per_page = columns * rows
    for page in range(0, len(items), per_page):
        fig, axes = plt.subplots(rows, columns, figsize=(columns * 3.6, rows * 1.55))
        for ax in axes.flat:
            ax.axis("off")
        for ax, item in zip(axes.flat, items.iloc[page:page + per_page].itertuples()):
            ids = [item.image_id, item.typical_id] + ([item.typical_other_id] if item.typical_other_id >= 0 else [])
            ax.imshow(np.hstack([np.pad(load_rgb(path[i]), ((0, 0), (0, 12), (0, 0)), constant_values=255) for i in ids]))
            other = f"\nneighbours: {short_label(item.knn_label)[:42]}" if item.typical_other_id >= 0 else ""
            ax.set_title(f"{item.number}. {short_label(item.label)[:42]}{other}", fontsize=7, loc="left", pad=2)
        fig.tight_layout(pad=0.3)
        fig.savefig(config.DATA / f"wp1_outlier_review_{name}_{page // per_page + 1}.png", dpi=110)
        plt.close(fig)


def run_detect() -> pd.DataFrame:
    index = _index()
    ids, y = index["image_id"].to_numpy(), index["label"].map(config.CLASS_TO_ID).to_numpy()
    X = pd.read_parquet(config.FEATURES / "hc_leaf.parquet").to_numpy(dtype=np.float32)[ids]
    Z = hc_pca().fit(X[(index["split"] == "train").to_numpy()]).transform(X)
    vgg = np.load(config.FEATURES / "vgg16_color.npy")[ids].astype(np.float32)

    distance = centroid_distance(Z, y)
    count, other = knn_disagreement(vgg, y)
    conflicts = pd.read_csv(config.RESULTS / "wp1_duplicates.csv", usecols=["image_a_id", "image_b_id", "label_conflict"])
    conflicts = conflicts.loc[conflicts["label_conflict"], ["image_a_id", "image_b_id"]].to_numpy().ravel()
    table = index[["image_id", "label", "split"]].assign(
        dbscan_noise=dbscan_noise(Z, y), centroid_flag=top_share(distance, y), knn_flag=count >= MIN_DISAGREEMENT,
        centroid_ratio=distance / pd.Series(distance).groupby(y).transform("mean").to_numpy(),
        knn_disagreement=count, knn_label=[CLASSES[c] if c >= 0 else "" for c in other],
        hash_conflict=np.isin(ids, conflicts))
    ranked = rank_candidates(table)
    save_results(ranked, "wp1_outliers")
    summary = pd.DataFrame([{"detector": f, "n_flagged": int(table[f].sum()), "share": table[f].mean()} for f in FLAGS]
                           + [{"detector": f"{n} detectors", "n_flagged": int((ranked["n_detectors"] == n).sum()),
                               "share": (ranked["n_detectors"] == n).sum() / len(table)} for n in (1, 2, 3)]
                           + [{"detector": "hash conflict, all images", "n_flagged": int(table["hash_conflict"].sum()),
                               "share": table["hash_conflict"].mean()},
                              {"detector": f"hash conflict, first {N_CANDIDATES}",
                               "n_flagged": int(ranked["hash_conflict"][:N_CANDIDATES].sum()),
                               "share": ranked["hash_conflict"][:N_CANDIDATES].mean()}])
    save_results(summary, "wp1_outlier_detectors")

    typical = {c: ids[y == c][np.argmin(distance[y == c])] for c in np.unique(y)}
    typical = {CLASSES[c]: i for c, i in typical.items()} | {"": -1}
    first = ranked.head(N_CANDIDATES).assign(sample="candidates")
    chosen = random_sample(ids, first["image_id"].to_numpy())
    rest = table[table["image_id"].isin(chosen)].assign(sample="random")
    path = config.RESULTS / "wp1_outlier_review.csv"
    if not path.exists():  # never overwrite a finished review
        save_results(pd.concat([first, rest])[["sample", "image_id", "label", "knn_label"]]
                     .assign(category="", note="", reviewer=""), "wp1_outlier_review")
    for name, items, shape in (("candidates", first, (3, 7)), ("random", rest, (5, 8))):
        items = items.assign(number=np.arange(1, len(items) + 1), typical_id=items["label"].map(typical),
                             typical_other_id=items["knn_label"].map(typical) if name == "candidates" else -1)
        _sheets(index, items, name, *shape)
    return summary


def run_review() -> pd.DataFrame:
    review = pd.read_csv(config.RESULTS / "wp1_outlier_review.csv", keep_default_na=False)
    table = label_noise(review)
    save_results(table, "wp1_label_noise")
    index = _index()
    errors = pd.read_csv(config.RESULTS / "wp5_errors.csv")  # the errors of the linear SVM (T5.9)
    save_results(compare_errors(pd.read_csv(config.RESULTS / "wp1_outliers.csv"),
                                index.loc[index["split"] == "test", "image_id"].to_numpy(),
                                errors["image_id"].to_numpy()), "wp1_outliers_vs_errors")
    _plot(review)
    return table


def _plot(review: pd.DataFrame, per_category: int = 6) -> None:
    """fig14: the first candidates of each category, with their label."""
    path = _index().set_index("image_id")["color_path"]
    review = review[review["sample"] == "candidates"]
    shown = [c for c in CATEGORIES[:-1] if (review["category"] == c).any()]
    fig, axes = plt.subplots(len(shown), per_category, figsize=(7.2, 1.5 * len(shown)), squeeze=False)
    for line, category in zip(axes, shown):
        part = review[review["category"] == category]
        for ax in line:
            ax.axis("off")
        for ax, item in zip(line, part.itertuples()):
            ax.imshow(load_rgb(path[item.image_id]))
            crop, disease = short_label(item.label).split(": ")
            ax.set_title(f"{crop}\n{disease.split(' Two-')[0]}", fontsize=7, pad=2)
        line[0].text(-0.08, 0.5, f"{category}\n({len(part)} images)", transform=line[0].transAxes, rotation=90,
                     ha="right", va="center", fontsize=8)
    fig.tight_layout(pad=0.4)
    savefig(fig, "fig14_outliers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["detect", "review"])
    print({"detect": run_detect, "review": run_review}[parser.parse_args().task]().to_string(index=False))


if __name__ == "__main__":
    main()
