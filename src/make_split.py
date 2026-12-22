"""T1.6: make the image-based train/test split and PV-Sub.

Run: python -m src.make_split

Inputs: the WP1 results in Git (wp1_quality, wp1_cleaning_exclusions, wp1_duplicates), so the images are
not needed. Only the class label and the image hashes are used: no leaf_id and no provided split list.

Outputs:
- data/split.csv: image_id, split, group_id. image_id is the row number of the image in every feature file.
- data/subset_index.csv: PV-Sub, at most 300 train images per class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.config import SEED

# Two images are near-duplicates when BOTH hashes differ by at most this many bits (out of 64).
# "Both" matters: with "at least one", 46 % of the pairs have two different classes; with "both", 8 %.
MAX_DISTANCE = 8
PER_CLASS = 300
# The other WP1 rules use the leaf map, which is not allowed. Exact copies are handled in exact_copies().
IMAGE_RULES = ("invalid_color_image", "missing_or_invalid_version_twin")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(config.RESULTS / f"{name}.csv", encoding="utf-8-sig", low_memory=False)


def load_index() -> pd.DataFrame:
    """One line per image, in the row order of the feature files: WP1 id and label."""
    index = read("wp1_quality")[["image_id", "color_path", "label"]]
    if not index["color_path"].is_monotonic_increasing:
        raise ValueError("wp1_quality.csv is not sorted by path: its rows do not match the feature files")
    labels = config.FEATURES / "class_labels.npy"
    if labels.exists() and not np.array_equal(np.load(labels), index["label"].to_numpy(dtype=str)):
        raise ValueError("wp1_quality.csv and features/class_labels.npy do not have the same rows")
    return index


def load_pairs(index: pd.DataFrame) -> pd.DataFrame:
    """The WP1 candidate pairs, with row numbers a < b in place of the WP1 ids."""
    row = pd.Series(np.arange(len(index)), index=index["image_id"])
    pairs = read("wp1_duplicates")
    ends = np.sort(np.c_[row[pairs["image_a_id"]], row[pairs["image_b_id"]]], axis=1)
    return pd.DataFrame({
        "a": ends[:, 0], "b": ends[:, 1],
        "exact": pairs["pair_type"] == "exact",
        "same_class": pairs["label_a"] == pairs["label_b"],
        "distance": pairs[["phash_hamming", "dhash_hamming"]].max(axis=1),
    })


def components(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Group number of each row: rows linked by a chain of pairs share one group."""
    graph = coo_matrix((np.ones(len(pairs)), (pairs["a"], pairs["b"])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def exact_copies(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Rows to remove: all copies but the first one, or every copy when the labels disagree."""
    exact = pairs[pairs["exact"]]
    group = components(n, exact)
    conflict = np.isin(group, group[exact.loc[~exact["same_class"], "a"]])
    return np.flatnonzero(pd.Series(group).duplicated().to_numpy() | conflict)


def make_split(label: np.ndarray, pairs: pd.DataFrame, removed: np.ndarray) -> pd.DataFrame:
    """80/20 split, stratified by class, with each near-duplicate group on one side."""
    n = len(label)
    near = pairs[pairs["same_class"] & (pairs["exact"] | (pairs["distance"] <= MAX_DISTANCE))]
    group = components(n, near)
    rows = np.setdiff1d(np.arange(n), removed)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    test = next(folds.split(rows, label[rows], group[rows]))[1]
    split = np.full(len(rows), "train")
    split[test] = "test"
    return pd.DataFrame({"image_id": rows, "split": split, "group_id": group[rows]})


def make_subset(label: np.ndarray, split: pd.DataFrame) -> pd.DataFrame:
    """PV-Sub: at most PER_CLASS train rows per class."""
    rng = np.random.default_rng(SEED)
    train = split.loc[split["split"] == "train", "image_id"].to_numpy()
    rows = []
    for c in np.unique(label):
        of_class = train[label[train] == c]
        rows.extend(rng.choice(of_class, size=min(PER_CLASS, len(of_class)), replace=False))
    rows = np.sort(rows)
    return pd.DataFrame({"image_id": rows, "label": label[rows]})


def main() -> None:
    index = load_index()
    label = index["label"].to_numpy(dtype=str)
    pairs = load_pairs(index)

    excluded = read("wp1_cleaning_exclusions")
    invalid = excluded.loc[excluded["removal_rule"].isin(IMAGE_RULES), "image_id"]
    invalid = np.flatnonzero(index["image_id"].isin(invalid))
    copies = np.setdiff1d(exact_copies(len(label), pairs), invalid)

    split = make_split(label, pairs, np.union1d(invalid, copies))
    subset = make_subset(label, split)
    config.DATA.mkdir(exist_ok=True)
    split.to_csv(config.DATA / "split.csv", index=False)
    subset.to_csv(config.DATA / "subset_index.csv", index=False)

    size = split["group_id"].value_counts()
    test = split["split"] == "test"
    share = test.groupby(label[split["image_id"]]).mean()
    print(f"removed: {len(invalid)} invalid images, {len(copies)} exact copies; {len(split)} of {len(label)} kept")
    print(f"near-duplicate groups: {(size > 1).sum()} with {size[size > 1].sum()} images, largest {size.max()}")
    print(f"train: {(~test).sum()}, test: {test.sum()}; test share per class {share.min():.3f} to {share.max():.3f}")
    print(f"PV-Sub: {len(subset)} images, {subset['label'].value_counts().min()} to "
          f"{subset['label'].value_counts().max()} per class")


if __name__ == "__main__":
    main()
