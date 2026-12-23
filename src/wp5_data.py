"""WP5 data access: labels, feature sets, split and PV-Sub, aligned by row number.

Row i of every feature file is image i of the image index (README §2.3, rule 5). A file whose row
count or index does not match is rejected, never truncated. Only pixels-derived features and the class
label are loaded (rule 0).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLASS_TO_ID, CLASSES, DATA, FEATURES, SEED


class FeatureAlignmentError(ValueError):
    """A feature file does not have one row per image of the index, in index order."""


@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray  # int64 row numbers
    test_idx: np.ndarray  # int64 row numbers
    groups: np.ndarray  # int64, one near-duplicate group per row; -1 for rows outside the split
    version: str  # "t1.6" or "provisional"


FAMILY_PREFIXES = {"color": "col_", "texture": "tex_", "shape": "shp_", "lesion": "les_"}
FEATURE_SETS = (
    "color", "texture", "shape", "lesion", "hc_leaf", "hc_full", "background", "border_pixels",
    "hog", "pixels64", "vgg16_color", "vgg16_gray", "vgg16_segmented",
)
_PARQUET = {"hc_leaf": "hc_leaf.parquet", "hc_full": "hc_full.parquet", "background": "background.parquet",
            "border_pixels": "background.parquet"}
BORDER_PIXELS_PREFIX = "bg_border_"  # the 8 border pixels alone, as in Noyan (2022)
_NPY_PREFIX = {  # generated column names: prefix and zero-padded width
    "hog": ("hog", 4), "pixels64": ("px", 5),
    "vgg16_color": ("vgg", 3), "vgg16_gray": ("vgg", 3), "vgg16_segmented": ("vgg", 3),
}


def load_labels(features_dir: Path = FEATURES) -> np.ndarray:
    """Integer class ids (alphabetical order of src.config.CLASSES) from class_labels.npy."""
    labels = np.load(Path(features_dir) / "class_labels.npy")
    unknown = sorted(set(labels) - set(CLASS_TO_ID))
    if unknown:
        raise ValueError(f"unknown class labels in class_labels.npy: {unknown[:5]}")
    return np.asarray([CLASS_TO_ID[label] for label in labels], dtype=np.int64)


def _check_rows(name: str, n_file: int, n_index: int) -> None:
    if n_file != n_index:
        raise FeatureAlignmentError(
            f"{name}: {n_file} rows, but the image index has {n_index} rows; "
            "row i must be image i (README §2.3, rule 5)"
        )


def load_features(name: str, features_dir: Path = FEATURES) -> tuple[np.ndarray, list[str]]:
    """Return (X as float32, column names) for one feature set of FEATURE_SETS."""
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {name!r}; expected one of {FEATURE_SETS}")
    features_dir = Path(features_dir)
    n_index = len(np.load(features_dir / "class_labels.npy"))

    if name in FAMILY_PREFIXES or name in _PARQUET:
        df = pd.read_parquet(features_dir / _PARQUET.get(name, "hc_leaf.parquet"))
        if name in FAMILY_PREFIXES:
            df = df[[c for c in df.columns if c.startswith(FAMILY_PREFIXES[name])]]
            if df.shape[1] == 0:
                raise ValueError(
                    f"feature family {name!r} has no {FAMILY_PREFIXES[name]}* column in hc_leaf.parquet"
                )
        if name == "border_pixels":
            df = df[[c for c in df.columns if c.startswith(BORDER_PIXELS_PREFIX)]]
        _check_rows(name, len(df), n_index)
        return df.to_numpy(dtype=np.float32), list(df.columns)

    X = np.load(features_dir / f"{name}.npy")
    _check_rows(name, len(X), n_index)
    index_path = features_dir / f"{name}_index.npy"
    if index_path.exists():
        index = np.load(index_path)
        if not np.array_equal(index, np.arange(n_index)):
            raise FeatureAlignmentError(f"{name}: {index_path.name} is not 0, 1, ..., {n_index - 1}")
    prefix, width = _NPY_PREFIX[name]
    return X.astype(np.float32), [f"{prefix}_{i:0{width}d}" for i in range(X.shape[1])]


def _provisional_split(y: np.ndarray) -> Split:
    warnings.warn(
        "data/split.csv (T1.6) is missing: using a PROVISIONAL stratified 80/20 split without "
        "near-duplicate groups. Its numbers must never be reported.",
        UserWarning,
        stacklevel=3,
    )
    rng = np.random.default_rng(SEED)
    train, test = [], []
    for label in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == label))
        n_test = int(round(0.2 * len(rows)))
        test.extend(rows[:n_test])
        train.extend(rows[n_test:])
    return Split(
        np.sort(np.asarray(train, dtype=np.int64)),
        np.sort(np.asarray(test, dtype=np.int64)),
        np.arange(len(y), dtype=np.int64),
        "provisional",
    )


def check_index(y: np.ndarray, data_dir: Path = DATA) -> None:
    """When data/metadata.csv (T1.1) exists, the WP3 labels must match its labels row by row.

    split.csv names images by their metadata row (rule 5), so a feature file in another order than T1.1
    would silently pair every split row with the wrong image.
    """
    path = Path(data_dir) / "metadata.csv"
    if not path.exists():
        return
    meta = pd.read_csv(path, usecols=["image_id", "label"])
    if len(meta) != len(y):
        raise FeatureAlignmentError(
            f"class_labels.npy has {len(y)} rows but data/metadata.csv has {len(meta)}: row i must be image i")
    if not np.array_equal(meta["image_id"].to_numpy(), np.arange(len(y))):
        raise FeatureAlignmentError("data/metadata.csv: image_id must be the row number 0, 1, 2, ...")
    ids = meta["label"].map(CLASS_TO_ID).to_numpy()
    bad = np.flatnonzero(ids != y)
    if len(bad):
        raise FeatureAlignmentError(
            f"class_labels.npy and data/metadata.csv disagree on {len(bad)} rows (first: row {bad[0]}): "
            "the WP3 features are not in the T1.1 order")


def load_split(y: np.ndarray, data_dir: Path = DATA, allow_provisional: bool = False) -> Split:
    """Read data/split.csv (columns image_id, split, group_id) or, on request, build a provisional split.

    Checks first that the labels follow the row order of data/metadata.csv, when that file exists.
    """
    check_index(y, data_dir)
    path = Path(data_dir) / "split.csv"
    if not path.exists():
        if allow_provisional:
            return _provisional_split(y)
        raise FileNotFoundError(f"{path} not found (T1.6); pass allow_provisional=True for a provisional split")

    df = pd.read_csv(path)
    missing = {"image_id", "split", "group_id"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
    if not df["split"].isin(["train", "test"]).all():
        raise ValueError(f"{path.name}: split must be 'train' or 'test'")
    if df["image_id"].min() < 0 or df["image_id"].max() >= len(y) or df["image_id"].duplicated().any():
        raise ValueError(f"{path.name}: image_id must be unique row numbers in [0, {len(y)})")
    sides = df.groupby("group_id")["split"].nunique()
    if (sides > 1).any():
        raise ValueError(f"{path.name}: {int((sides > 1).sum())} near-duplicate group(s) on both sides of the split")

    groups = np.full(len(y), -1, dtype=np.int64)
    groups[df["image_id"].to_numpy()] = df["group_id"].to_numpy()
    train = np.sort(df.loc[df["split"] == "train", "image_id"].to_numpy(dtype=np.int64))
    test = np.sort(df.loc[df["split"] == "test", "image_id"].to_numpy(dtype=np.int64))
    return Split(train, test, groups, "t1.6")


def load_pv_sub(split: Split, y: np.ndarray, data_dir: Path = DATA, per_class: int = 300) -> np.ndarray:
    """PV-Sub row numbers: data/subset_index.csv, or at most per_class train rows per class (seed 42)."""
    path = Path(data_dir) / "subset_index.csv"
    if path.exists():
        sub = np.sort(pd.read_csv(path)["image_id"].to_numpy(dtype=np.int64))
        if not set(sub) <= set(split.train_idx):
            raise ValueError(f"{path.name}: PV-Sub must contain train rows only")
        return sub
    rng = np.random.default_rng(SEED)
    rows = []
    train_labels = y[split.train_idx]
    for label in np.unique(train_labels):
        class_rows = split.train_idx[train_labels == label]
        rows.extend(rng.choice(class_rows, size=min(per_class, len(class_rows)), replace=False))
    return np.sort(np.asarray(rows, dtype=np.int64))


def is_healthy(y: np.ndarray) -> np.ndarray:
    """True for the 12 healthy classes (label ends with '___healthy')."""
    healthy = np.asarray([c.endswith("___healthy") for c in CLASSES])
    return healthy[np.asarray(y)]
