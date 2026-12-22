"""A small real feature set for an end-to-end WP5 trial before the full WP3 extraction.

Draws N images per class (seed 42) and runs Minh's extraction code (src.build_features.extract_one)
without a colour codebook, so the lesion and codebook columns are constant and dropped. The files use
Minh's names and formats; row i of each file is image i of this small sample. For trials only: these
features are never used for reported numbers.

Usage: python -m src.wp5_smoke --per-class 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import src.build_features as build_features
from src.config import FEATURES, SEED
from src.features import COLOR_COLUMN_NAMES, LESION_COLUMN_NAMES, SHAPE_COLUMN_NAMES, TEXTURE_COLUMN_NAMES


def _keep_informative(values: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Drop non-finite and constant columns, as build_features does."""
    keep = np.isfinite(values).all(axis=0) & (values.var(axis=0) > 1e-12)
    return pd.DataFrame(values[:, keep], columns=[n for n, k in zip(names, keep) if k])


def build_smoke(per_class: int = 30, out_dir: Path = FEATURES / "smoke", n_jobs: int = -1) -> Path:
    rows = build_features.pv_image_paths()
    root = build_features.PV_ROOT / "raw" / "color"
    labels = np.asarray([path.relative_to(root).parts[0] for _, path in rows])
    rng = np.random.default_rng(SEED)
    picked = []
    for label in sorted(set(labels)):
        positions = np.flatnonzero(labels == label)
        picked.extend(sorted(rng.choice(positions, size=min(per_class, len(positions)), replace=False)))
    sample = [rows[i][1] for i in picked]

    extracted = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(build_features.extract_one)(i, path, None) for i, path in enumerate(sample)
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "class_labels.npy", np.asarray([r[1] for r in extracted], dtype=np.str_))
    full = np.stack([r[2] for r in extracted])
    leaf = np.stack([r[3] for r in extracted])
    _keep_informative(full, COLOR_COLUMN_NAMES + TEXTURE_COLUMN_NAMES).to_parquet(out_dir / "hc_full.parquet", index=False)
    _keep_informative(leaf, COLOR_COLUMN_NAMES + TEXTURE_COLUMN_NAMES + SHAPE_COLUMN_NAMES + LESION_COLUMN_NAMES
                      ).to_parquet(out_dir / "hc_leaf.parquet", index=False)
    background_names = [f"bg_border_{i:02d}" for i in range(24)] + [f"bg_frame_{i:02d}" for i in range(12)]
    pd.DataFrame(np.stack([r[5] for r in extracted]), columns=background_names).to_parquet(
        out_dir / "background.parquet", index=False)
    np.save(out_dir / "hog.npy", np.stack([r[4] for r in extracted]).astype(np.float16))
    np.save(out_dir / "pixels64.npy", np.stack([r[6] for r in extracted]).astype(np.uint8))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=FEATURES / "smoke")
    args = parser.parse_args()
    print(build_smoke(args.per_class, args.out_dir))


if __name__ == "__main__":
    main()
