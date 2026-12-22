"""Build Minh's WP3 preprocessing and feature outputs.

Example:
  py -m src.build_features --limit 100
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import (
    DATA,
    FEATURES,
    PV_ROOT,
    RESULTS,
    SEED,
)
from src.io_utils import save_results
from src.features import (
    COLOR_COLUMN_NAMES,
    LESION_COLUMN_NAMES,
    SHAPE_COLUMN_NAMES,
    TEXTURE_COLUMN_NAMES,
    background_features,
    fit_color_codebook,
    handcrafted_features,
    hog_feature,
    lab_kmeans_mask,
    mask_metrics,
    otsu_exg_mask,
    preprocess_rgb,
    reference_mask,
)


def pv_image_paths(limit: int | None = None) -> list[tuple[int, Path]]:
    root = PV_ROOT / "raw" / "color"
    paths = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    rows = [(row_number, path) for row_number, path in enumerate(paths)]
    if limit is not None:
        rows = rows[:limit]
    return rows


def train_image_paths(limit: int | None = None) -> list[tuple[int, Path]]:
    all_rows = pv_image_paths()
    split_csv = DATA / "split.csv"  # T1.6; image_id = row number
    if split_csv.exists():
        split = pd.read_csv(split_csv)
        train = set(split.loc[split["split"] == "train", "image_id"])
        return [row for row in all_rows if row[0] in train][:limit]
    root = PV_ROOT / "raw" / "color"
    by_class: dict[str, list[tuple[int, Path]]] = {}
    for row_number, path in all_rows:
        label = path.relative_to(root).parts[0]
        by_class.setdefault(label, []).append((row_number, path))

    rng = np.random.default_rng(SEED)
    rows = []
    for label in sorted(by_class):
        class_rows = by_class[label]
        positions = rng.permutation(len(class_rows))
        train_count = max(1, int(np.floor(0.8 * len(class_rows))))
        rows.extend(class_rows[position] for position in positions[:train_count])
    rows.sort(key=lambda item: item[0])
    if limit is not None:
        rows = rows[:limit]
    return rows


def extract_one(row_number: int, path: Path, codebook: np.ndarray | None) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (256, 256):
        raise ValueError(f"expected 256 x 256 RGB image, got {rgb.shape[:2]}: {path}")
    relative = path.relative_to(PV_ROOT / "raw" / "color")
    class_label = relative.parts[0]
    full, leaf = handcrafted_features(rgb, codebook=codebook)
    hog = hog_feature(rgb)
    background = background_features(rgb)
    pixels64 = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1).astype(np.uint8)
    return row_number, class_label, full, leaf, hog, background, pixels64


def leaf_pixels(path: Path, count: int) -> np.ndarray:
    """At most count Lab pixels, evenly spaced over the leaf mask of one image."""
    rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = lab_kmeans_mask(rgb).astype(bool)  # a uint8 mask would index rows 0 and 1 instead of masking
    pixels = preprocess_rgb(rgb)["lab"][mask].astype(np.float32)
    if len(pixels) == 0:
        return np.empty((0, 3), dtype=np.float32)
    return pixels[np.linspace(0, len(pixels) - 1, min(count, len(pixels)), dtype=int)]


def sample_leaf_pixels(budget: int = 200_000, per_class: int = 20, n_jobs: int = -1) -> np.ndarray:
    """Leaf pixels from train images of all classes, the same number of images per class (T3.3)."""
    by_class: dict[str, list[Path]] = {}
    for _, path in train_image_paths():
        by_class.setdefault(path.parent.name, []).append(path)
    rng = np.random.default_rng(SEED)
    chosen = []
    for label in sorted(by_class):
        paths = by_class[label]
        for i in rng.choice(len(paths), size=min(per_class, len(paths)), replace=False):
            chosen.append(paths[i])
    count = budget // len(chosen)
    samples = Parallel(n_jobs=n_jobs)(delayed(leaf_pixels)(path, count) for path in chosen)
    return np.concatenate(samples)


def segmentation_metrics(rows: list[tuple[int, Path]], sample_size: int = 500) -> pd.DataFrame:
    records = []
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(rows), size=min(sample_size, len(rows)), replace=False)
    for row_number, color_path in (rows[i] for i in sorted(sample)):
        try:
            relative = color_path.relative_to(PV_ROOT / "raw" / "color")
        except ValueError:
            continue
        segmented_path = PV_ROOT / "raw" / "segmented" / relative.parent / f"{relative.stem}_final_masked.jpg"
        if not segmented_path.exists():
            continue
        color_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        segmented_bgr = cv2.imread(str(segmented_path), cv2.IMREAD_COLOR)
        if color_bgr is None or segmented_bgr is None:
            continue
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        segmented_rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
        truth = reference_mask(segmented_rgb)
        kmeans = lab_kmeans_mask(color_rgb)
        exg = otsu_exg_mask(color_rgb)
        k_iou, k_dice = mask_metrics(kmeans, truth)
        e_iou, e_dice = mask_metrics(exg, truth)
        records.append({
            "row_number": row_number,
            "kmeans_iou": k_iou,
            "kmeans_dice": k_dice,
            "exg_otsu_iou": e_iou,
            "exg_otsu_dice": e_dice,
        })
    return pd.DataFrame(records)


def build_features(limit: int | None = None, n_jobs: int = -1) -> dict[str, Path]:
    FEATURES.mkdir(parents=True, exist_ok=True)
    rows = pv_image_paths(limit)
    if not rows:
        raise FileNotFoundError(
            f"No PlantVillage color images found under {PV_ROOT / 'raw' / 'color'}. "
            "Run python -m src.download_data first."
        )

    codebook, _ = fit_color_codebook(sample_leaf_pixels(n_jobs=n_jobs), k=8)
    np.save(FEATURES / "color_codebook.npy", codebook)

    extracted = Parallel(n_jobs=n_jobs, prefer="processes", batch_size=16)(
        delayed(extract_one)(row_number, path, codebook) for row_number, path in rows
    )
    row_numbers = [r[0] for r in extracted]
    class_labels = [r[1] for r in extracted]
    hc_full = np.stack([r[2] for r in extracted])
    hc_leaf = np.stack([r[3] for r in extracted])
    hog = np.stack([r[4] for r in extracted]).astype(np.float16)
    background = np.stack([r[5] for r in extracted])
    pixels64 = np.stack([r[6] for r in extracted]).astype(np.uint8)

    finite_full = np.isfinite(hc_full).all(axis=0)
    finite_leaf = np.isfinite(hc_leaf).all(axis=0)
    variance_full = hc_full.var(axis=0) > 1e-12
    variance_leaf = hc_leaf.var(axis=0) > 1e-12
    hc_full = hc_full[:, finite_full & variance_full]
    hc_leaf = hc_leaf[:, finite_leaf & variance_leaf]

    full_columns = COLOR_COLUMN_NAMES + TEXTURE_COLUMN_NAMES
    leaf_columns = (
        COLOR_COLUMN_NAMES
        + TEXTURE_COLUMN_NAMES
        + SHAPE_COLUMN_NAMES
        + LESION_COLUMN_NAMES
    )
    full_keep = np.flatnonzero(finite_full & variance_full)
    leaf_keep = np.flatnonzero(finite_leaf & variance_leaf)
    pd.DataFrame(hc_full, columns=[full_columns[i] for i in full_keep]).to_parquet(
        FEATURES / "hc_full.parquet", index=False
    )
    pd.DataFrame(hc_leaf, columns=[leaf_columns[i] for i in leaf_keep]).to_parquet(
        FEATURES / "hc_leaf.parquet", index=False
    )
    pd.DataFrame(
        background,
        columns=[f"bg_border_{i:02d}" for i in range(24)]
        + [f"bg_frame_{i:02d}" for i in range(12)],
    ).to_parquet(FEATURES / "background.parquet", index=False)
    np.save(FEATURES / "hog.npy", hog)
    np.save(FEATURES / "hog_index.npy", np.asarray(row_numbers, dtype=np.int64))
    np.save(FEATURES / "pixels64.npy", pixels64)
    np.save(FEATURES / "class_labels.npy", np.asarray(class_labels, dtype=np.str_))

    segmentation = segmentation_metrics(rows)
    if not segmentation.empty:
        save_results(segmentation, "wp3_segmentation")

    rng = np.random.default_rng(SEED)
    sample_count = min(1000, len(rows))
    sample_positions = rng.choice(len(rows), size=sample_count, replace=False)
    sample = [rows[i] for i in sample_positions]
    timing_rows = []
    for family in ("handcrafted", "full_pixels64"):
        start = time.perf_counter()
        per_image_times = []
        for _, path in sample:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            family_start = time.perf_counter()
            if family == "handcrafted":
                handcrafted_features(rgb, codebook=codebook)
            else:
                cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1)
            per_image_times.append(time.perf_counter() - family_start)
            if len(per_image_times) == 0:
                continue
        timing_rows.append({
            "feature_family": family,
            "median_seconds_per_image": float(np.median(per_image_times)) if per_image_times else np.nan,
            "hardware": platform.processor() or platform.platform(),
            "sample_size": len(per_image_times),
        })
    memory_rows = [
        {"feature_family": "hc_full", "array_bytes": hc_full.nbytes, "disk_bytes": (FEATURES / "hc_full.parquet").stat().st_size},
        {"feature_family": "hc_leaf", "array_bytes": hc_leaf.nbytes, "disk_bytes": (FEATURES / "hc_leaf.parquet").stat().st_size},
        {"feature_family": "hog", "array_bytes": hog.nbytes, "disk_bytes": (FEATURES / "hog.npy").stat().st_size},
        {"feature_family": "pixels64", "array_bytes": pixels64.nbytes, "disk_bytes": (FEATURES / "pixels64.npy").stat().st_size},
        {"feature_family": "background", "array_bytes": background.nbytes, "disk_bytes": (FEATURES / "background.parquet").stat().st_size},
    ]
    timing_rows.extend(memory_rows)
    save_results(pd.DataFrame(timing_rows), "wp3_timing")

    border_share = []
    for _, path in sample:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = lab_kmeans_mask(rgb)
        border = np.zeros(mask.shape, dtype=bool)
        border[:10, :] = True
        border[-10:, :] = True
        border[:, :10] = True
        border[:, -10:] = True
        border_share.append(float((border & mask.astype(bool)).sum() / max(mask.sum(), 1)))
    save_results(pd.DataFrame([{
        "median_leaf_share_in_border": float(np.median(border_share)) if border_share else np.nan,
        "mean_leaf_share_in_border": float(np.mean(border_share)) if border_share else np.nan,
        "sample_size": len(border_share),
    }]), "wp3_border_share")

    return {
        "hc_full": FEATURES / "hc_full.parquet",
        "hc_leaf": FEATURES / "hc_leaf.parquet",
        "background": FEATURES / "background.parquet",
        "hog": FEATURES / "hog.npy",
        "pixels64": FEATURES / "pixels64.npy",
        "class_labels": FEATURES / "class_labels.npy",
        "border_share": RESULTS / "wp3_border_share.csv",
        "timing": RESULTS / "wp3_timing.csv",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    for name, path in build_features(args.limit, args.n_jobs).items():
        print(name, path)


if __name__ == "__main__":
    main()
