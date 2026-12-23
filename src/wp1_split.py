"""WP1 image groups, 80/20 split and PV-Sub (T1.4, T1.6), from VGG16 vectors and class labels only.

Photos of the same leaf must not sit on both sides of the split. Perceptual hashes miss them, because the
leaf is turned or moved between two photos. So the groups are clusters of VGG16 vectors: unit length,
PCA (DM2), then hierarchical clustering inside each class (DM3, average linkage, cosine distance), cut at
a threshold that a person chooses by eye. The leaf map of the dataset is never read (README §2.3, rule 0).

Inputs: data/metadata.csv and data/clean_index.csv (python -m src.wp1_audit), and
features/vgg16_color.npy (T3.5, notebook 05 on Colab), where row i is image i.

  python -m src.wp1_split review               # 50 pairs to judge by eye, and the effect of the threshold
  python -m src.wp1_split build --threshold T  # data/split.csv, data/subset_index.csv, results, figure
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

from src import config, plotting
from src.config import SEED
from src.io_utils import load_rgb, save_results
from src.mining import linkage_tree

N_COMPONENTS = 128
TEST_SHARE_RANGE = (0.15, 0.25)  # a class outside this range is reported
REVIEW_BINS = np.linspace(0, 1, 11)  # merge distances shown on the contact sheet
Trees = dict[str, tuple[np.ndarray, np.ndarray]]  # label -> (row positions, linkage matrix)


# --- groups (T1.4) -------------------------------------------------------------------------------

def embed(vgg: np.ndarray) -> np.ndarray:
    """Unit-length vectors, then PCA with every component scaled to unit variance."""
    n_components = min(N_COMPONENTS, vgg.shape[1], len(vgg) - 1)
    return PCA(n_components, whiten=True, random_state=SEED).fit_transform(normalize(vgg))


def class_trees(Z: np.ndarray, labels: np.ndarray) -> Trees:
    """One dendrogram per class (average linkage, cosine distance)."""
    trees = {}
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        trees[label] = rows, linkage_tree(Z[rows], "average", "cosine") if len(rows) > 1 else np.empty((0, 4))
    return trees


def cut_groups(trees: Trees, n_rows: int, threshold: float) -> np.ndarray:
    """Group number of every row: clusters whose merge distance is at most threshold, never across classes."""
    groups = np.empty(n_rows, dtype=np.int64)
    offset = 0
    for rows, tree in trees.values():
        clusters = fcluster(tree, threshold, criterion="distance") - 1 if len(tree) else np.zeros(1, dtype=int)
        groups[rows] = clusters + offset
        offset += clusters.max() + 1
    return groups


def threshold_table(trees: Trees, n_rows: int) -> pd.DataFrame:
    """How the groups change with the threshold."""
    records = []
    for threshold in np.arange(1, 20) / 20:
        sizes = np.bincount(cut_groups(trees, n_rows, threshold))
        records.append({
            "threshold": threshold,
            "groups": len(sizes),
            "share_images_in_multi_image_groups": sizes[sizes > 1].sum() / n_rows,
            "largest_group": sizes.max(),
        })
    return pd.DataFrame(records)


def review_pairs(trees: Trees, n_pairs: int = 50, seed: int = SEED) -> pd.DataFrame:
    """Random merges, spread over the distance bins; one image from each side of the merge.

    Every bin gives the same number of pairs. When a bin has too few merges, the fuller bins give more.
    """
    rng = np.random.default_rng(seed)
    merges = []
    for label, (rows, tree) in trees.items():
        member = list(rows)  # one random image of every node of the tree
        for left, right, distance, _ in tree:
            pair = member[int(left)], member[int(right)]
            merges.append((label, *pair, distance))
            member.append(pair[rng.integers(2)])
    merges = pd.DataFrame(merges, columns=["label", "row_a", "row_b", "merge_distance"])
    bins = pd.cut(merges["merge_distance"], REVIEW_BINS, include_lowest=True)
    parts = sorted((part for _, part in merges.groupby(bins, observed=True)), key=len)
    chosen, missing = [], n_pairs
    for done, part in enumerate(parts):
        chosen.append(part.sample(min(missing // (len(parts) - done), len(part)), random_state=rng))
        missing -= len(chosen[-1])
    return pd.concat(chosen).sort_values("merge_distance", ignore_index=True)


# --- split and PV-Sub (T1.6) ---------------------------------------------------------------------

def make_split(labels: np.ndarray, groups: np.ndarray, seed: int = SEED) -> np.ndarray:
    """'train' or 'test' for every row: 80/20, stratified by class, each group on one side."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, test = next(folds.split(labels, labels, groups))
    split = np.full(len(labels), "train", dtype=object)
    split[test] = "test"
    return split


def make_pv_sub(labels: np.ndarray, split: np.ndarray, per_class: int = 300, seed: int = SEED) -> np.ndarray:
    """Row positions of PV-Sub: at most per_class random train rows per class."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(labels):
        rows = np.flatnonzero((labels == label) & (split == "train"))
        chosen.append(rng.choice(rows, size=min(per_class, len(rows)), replace=False))
    return np.sort(np.concatenate(chosen))


def group_summary(labels: np.ndarray, groups: np.ndarray, split: np.ndarray, threshold: float) -> pd.DataFrame:
    """Groups and split sizes per class, with an __ALL__ row."""
    size = np.bincount(groups)[groups]
    frame = pd.DataFrame({"label": labels, "group": groups, "size": size, "multi": size > 1,
                          "train": split == "train", "test": split == "test"})
    records = []
    for label, part in [*frame.groupby("label"), ("__ALL__", frame)]:
        records.append({
            "label": label,
            "threshold": threshold,
            "images": len(part),
            "groups": part["group"].nunique(),
            "share_images_in_multi_image_groups": part["multi"].mean(),
            "largest_group": part["size"].max(),
            "train_images": part["train"].sum(),
            "test_images": part["test"].sum(),
            "test_share": part["test"].mean(),
        })
    return pd.DataFrame(records)


# --- figures -------------------------------------------------------------------------------------

def plot_groups(labels: np.ndarray, groups: np.ndarray) -> None:
    """Share of the images of each class by size of their group (one hue, darker = larger group)."""
    size = np.bincount(groups)[groups]
    bins = pd.cut(size, [0, 1, 2, 5, 10, np.inf], labels=["1 (alone)", "2", "3 to 5", "6 to 10", "more than 10"])
    share = pd.crosstab(labels, bins, normalize="index").reindex(columns=bins.categories, fill_value=0)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    left = np.zeros(len(share))
    for name, color in zip(share.columns, ("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")):
        ax.barh([plotting.short_label(label) for label in share.index], share[name], left=left, height=0.75,
                color=color, edgecolor="white", linewidth=0.8, label=name)
        left += share[name].to_numpy()
    ax.set(xlabel="share of the images of the class", xlim=(0, 1))
    ax.margins(y=0.01)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), title="Images in the group", loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False)
    fig.tight_layout()
    plotting.savefig(fig, "fig12_dup_groups")


def plot_review(pairs: pd.DataFrame, paths: np.ndarray, target: Path) -> None:
    """Contact sheet: five pairs per line, from the closest merges to the farthest."""
    columns = 5
    lines = int(np.ceil(len(pairs) / columns))
    fig, axes = plt.subplots(lines, 2 * columns, figsize=(2 * columns * 1.5, lines * 1.75), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for number, pair in pairs.iterrows():
        line, column = divmod(number, columns)
        for side, row in enumerate((pair["row_a"], pair["row_b"])):
            ax = axes[line, 2 * column + side]
            try:
                ax.imshow(load_rgb(paths[row], size=128))
            except OSError:
                ax.text(0.5, 0.5, "unreadable", ha="center", va="center")
        axes[line, 2 * column].set_title(f"#{number + 1}  distance {pair['merge_distance']:.2f}", loc="left")
    fig.tight_layout()
    fig.savefig(target, dpi=110)
    plt.close(fig)


# --- commands ------------------------------------------------------------------------------------

def load_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    """The clean index (image_id, label, color_path) and the VGG16 vectors of its rows."""
    for name in ("metadata.csv", "clean_index.csv"):
        if not (config.DATA / name).exists():
            raise FileNotFoundError(f"data/{name} not found: run python -m src.wp1_audit first")
    n_images = len(pd.read_csv(config.DATA / "metadata.csv", usecols=["image_id"]))
    clean = pd.read_csv(config.DATA / "clean_index.csv", usecols=["image_id", "label", "color_path"])

    path = config.FEATURES / "vgg16_color.npy"
    if not path.exists():
        raise FileNotFoundError("features/vgg16_color.npy not found: copy it from the team Drive, or run "
                                "notebooks/05_vgg16_features_colab.ipynb (T3.5)")
    vgg = np.load(path)
    if len(vgg) != n_images:
        raise ValueError(f"vgg16_color.npy has {len(vgg)} rows but the image index has {n_images}")
    index_path = config.FEATURES / "vgg16_color_index.npy"
    if index_path.exists() and not np.array_equal(np.load(index_path), np.arange(n_images)):
        raise ValueError("vgg16_color_index.npy is not 0, 1, 2, ...: the VGG16 file is not in the row order of the index")
    return clean, vgg[clean["image_id"]]


def run_review(n_pairs: int = 50) -> None:
    path = config.RESULTS / "wp1_group_review.csv"
    if path.exists() and pd.read_csv(path)["same_leaf"].notna().any():
        raise ValueError(f"{path.name} already holds judgments in the column same_leaf: rename it before a new review")
    clean, vgg = load_inputs()
    trees = class_trees(embed(vgg), clean["label"].to_numpy())
    pairs = review_pairs(trees, n_pairs)
    sheet = config.DATA / "wp1_group_review.png"
    plot_review(pairs, clean["color_path"].to_numpy(), sheet)
    ids = clean["image_id"].to_numpy()
    save_results(pd.DataFrame({
        "pair": pairs.index + 1, "label": pairs["label"], "image_a_id": ids[pairs["row_a"]],
        "image_b_id": ids[pairs["row_b"]], "merge_distance": pairs["merge_distance"], "same_leaf": "", "reviewer": "",
    }), "wp1_group_review")
    save_results(threshold_table(trees, len(clean)), "wp1_dup_groups_by_threshold")
    print(f"Open {sheet}, fill same_leaf (yes/no) in {path}, then choose the threshold: the largest distance "
          "below which most pairs show the same leaf. Next: python -m src.wp1_split build --threshold T")


def run_build(threshold: float) -> None:
    clean, vgg = load_inputs()
    labels, ids = clean["label"].to_numpy(), clean["image_id"].to_numpy()
    groups = cut_groups(class_trees(embed(vgg), labels), len(labels), threshold)
    split = make_split(labels, groups)
    sub = make_pv_sub(labels, split)
    summary = group_summary(labels, groups, split, threshold)

    pd.DataFrame({"image_id": ids, "split": split, "group_id": groups}).to_csv(config.DATA / "split.csv", index=False)
    pd.DataFrame({"image_id": ids[sub], "label": labels[sub]}).to_csv(config.DATA / "subset_index.csv", index=False)
    save_results(summary, "wp1_dup_groups")
    plot_groups(labels, groups)

    total = summary.iloc[-1]
    print(f"{total['images']} images, {total['groups']} groups (threshold {threshold}): {total['train_images']} train, "
          f"{total['test_images']} test, {len(sub)} in PV-Sub")
    low, high = TEST_SHARE_RANGE
    for _, row in summary[~summary["test_share"].between(low, high)].iterrows():
        print(f"WARNING {row['label']}: {row['test_share']:.0%} of the images are in the test split "
              f"(largest group: {row['largest_group']} of {row['images']} images). Try a lower threshold.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Image groups, 80/20 split and PV-Sub (T1.4, T1.6).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("review", help="contact sheet of pairs, to choose the threshold by eye")
    build = commands.add_parser("build", help="write data/split.csv and data/subset_index.csv")
    build.add_argument("--threshold", type=float, required=True, help="largest cosine merge distance inside a group")
    args = parser.parse_args(argv)
    try:
        run_review() if args.command == "review" else run_build(args.threshold)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
