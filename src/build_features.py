"""Build Minh's WP3 preprocessing and feature outputs.

Example:
  py -m src.build_features --split train --limit 100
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

from src.config import (FEATURES, METADATA_CSV, RAW, RESULTS, SEED,
                        CLEAN_INDEX_CSV, PV_ROOT)
from src.io_utils import abspath, save_results
from src.features import (background_features, handcrafted_features, hog_feature,
                          lab_kmeans_mask, otsu_exg_mask, reference_mask)


def pv_image_paths(split: str, limit: int | None = None) -> list[tuple[str, Path]]:
    root = PV_ROOT / "raw" / "color"
    rows = []
    for image_path in sorted(root.rglob("*")):
        if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            rows.append((image_path.as_posix(), image_path))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def extract_one(image_id: str, path: Path) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    full, leaf = handcrafted_features(rgb)
    hog = hog_feature(rgb)
    mask = lab_kmeans_mask(rgb)
    background = background_features(rgb)
    return image_id, full, leaf, hog, background


def build_features(limit: int | None = None, n_jobs: int = -1) -> dict[str, Path]:
    FEATURES.mkdir(parents=True, exist_ok=True)
    rows = pv_image_paths("train", limit)
    if not rows:
        raise FileNotFoundError(
            f"No PlantVillage color images found under {PV_ROOT / 'raw' / 'color'}. "
            "Run python -m src.download_data first."
        )

    extracted = Parallel(n_jobs=n_jobs, prefer="processes", batch_size=16)(
        delayed(extract_one)(image_id, path) for image_id, path in rows
    )
    ids = [r[0] for r in extracted]
    hc_full = np.stack([r[1] for r in extracted])
    hc_leaf = np.stack([r[2] for r in extracted])
    hog = np.stack([r[3] for r in extracted]).astype(np.float16)
    background = np.stack([r[4] for r in extracted])

    finite_full = np.isfinite(hc_full).all(axis=0)
    finite_leaf = np.isfinite(hc_leaf).all(axis=0)
    variance_full = hc_full.var(axis=0) > 1e-12
    variance_leaf = hc_leaf.var(axis=0) > 1e-12
    hc_full = hc_full[:, finite_full & variance_full]
    hc_leaf = hc_leaf[:, finite_leaf & variance_leaf]

    pd.DataFrame(hc_full, index=pd.Index(ids, name="image_id")).to_parquet(FEATURES / "hc_full.parquet")
    pd.DataFrame(hc_leaf, index=pd.Index(ids, name="image_id")).to_parquet(FEATURES / "hc_leaf.parquet")
    pd.DataFrame(background, index=pd.Index(ids, name="image_id")).to_parquet(FEATURES / "background.parquet")
    np.save(FEATURES / "hog.npy", hog)
    np.save(FEATURES / "hog_index.npy", np.asarray(ids, dtype=np.str_))

    start = time.perf_counter()
    sample = rows[:min(1000, len(rows))]
    for _, path in sample:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            handcrafted_features(rgb)
    elapsed = (time.perf_counter() - start) / len(sample)
    save_results(pd.DataFrame([{
        "feature_family": "handcrafted",
        "seconds_per_image": elapsed,
        "hardware": platform.processor() or platform.platform(),
        "sample_size": len(sample),
    }]), "wp3_timing")

    return {
        "hc_full": FEATURES / "hc_full.parquet",
        "hc_leaf": FEATURES / "hc_leaf.parquet",
        "background": FEATURES / "background.parquet",
        "hog": FEATURES / "hog.npy",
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
