"""Build Minh's WP3 feature files (T3.3 codebook, T3.4 features, T3.8 background features).

The extraction runs in blocks saved under features/blocks/, so that an interrupted run continues where it
stopped and the memory stays small. The results and figures of WP3 come from src.wp3_report.

Example:
  python -m src.build_features --n-jobs 6             # PlantVillage
  python -m src.build_features --source plantdoc      # PlantDoc, with the codebook and columns of PlantVillage
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import src.features
from src.config import (
    DATA,
    FEATURES,
    PV_ROOT,
    ROOT,
    SEED,
)
from src.features import (
    COLOR_COLUMN_NAMES,
    LESION_COLUMN_NAMES,
    LIGHTNESS_FULL,
    LIGHTNESS_LEAF,
    SHAPE_COLUMN_NAMES,
    TEXTURE_COLUMN_NAMES,
    background_features,
    feature_vectors,
    fit_color_codebook,
    hog_feature,
    lab_kmeans_mask,
    lightness_features,
    preprocess_rgb,
)

FULL_COLUMNS = COLOR_COLUMN_NAMES + TEXTURE_COLUMN_NAMES
LEAF_COLUMNS = FULL_COLUMNS + SHAPE_COLUMN_NAMES + LESION_COLUMN_NAMES
BACKGROUND_COLUMNS = [f"bg_border_{i:02d}" for i in range(24)] + [f"bg_frame_{i:02d}" for i in range(12)]
LIGHTNESS_COLUMNS = [f"full_{c}" for c in LIGHTNESS_FULL] + [f"leaf_{c}" for c in LIGHTNESS_LEAF]
ARRAYS = ("hc_full", "hc_leaf", "hog", "background", "pixels64", "no_clahe")
BLOCK_SIZE = 960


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


def read_rgb256(path: Path, fit: bool = False) -> np.ndarray:
    """A 256 x 256 RGB image. fit=True (PlantDoc, many sizes): shorter side to 256, then the central square."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if fit:
        h, w = rgb.shape[:2]
        scale = 256 / min(h, w)
        size = (max(256, round(w * scale)), max(256, round(h * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        top, left = (size[1] - 256) // 2, (size[0] - 256) // 2
        rgb = rgb[top:top + 256, left:left + 256]
    if rgb.shape[:2] != (256, 256):
        raise ValueError(f"expected 256 x 256 RGB image, got {rgb.shape[:2]}: {path}")
    return rgb


def extract_one(row_number: int, path: Path, codebook: np.ndarray | None, fit: bool = False) -> tuple:
    """Row number, folder name, then the arrays of ARRAYS for one image."""
    rgb = read_rgb256(path, fit)
    representations = preprocess_rgb(rgb)
    mask = lab_kmeans_mask(representations["rgb"])
    full, leaf = feature_vectors(representations, mask, codebook)
    no_clahe = lightness_features(preprocess_rgb(rgb, clahe=False)["lab"], mask, codebook)
    pixels64 = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1).astype(np.uint8)
    return (row_number, path.parent.name, full, leaf, hog_feature(rgb).astype(np.float16), background_features(rgb),
            pixels64, no_clahe)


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


def _extract_block(rows: list[tuple[int, Path]], codebook: np.ndarray, fit: bool, target: Path,
                   signature: str) -> None:
    """Extract a few images in one process and write them to target (complete or absent, never partial)."""
    cv2.setNumThreads(1)
    extracted = [extract_one(row_number, path, codebook, fit) for row_number, path in rows]
    temporary = target.with_suffix(".tmp.npz")
    np.savez(temporary, signature=signature, row=[r[0] for r in extracted], label=np.asarray([r[1] for r in extracted]),
             **{name: np.stack([r[i] for r in extracted]) for i, name in enumerate(ARRAYS, start=2)})
    temporary.replace(target)


def _is_done(target: Path, signature: str) -> bool:
    if not target.exists():
        return False
    with np.load(target) as block:
        return str(block["signature"]) == signature


def extract_all(rows: list[tuple[int, Path]], codebook: np.ndarray, folder: Path, fit: bool = False,
                n_jobs: int = -1, block_size: int = BLOCK_SIZE) -> list[Path]:
    """Extract every row in blocks. Blocks of an interrupted run are used again if code and codebook are the same."""
    folder.mkdir(parents=True, exist_ok=True)
    code = Path(src.features.__file__).read_bytes() + Path(__file__).read_bytes()
    signature = hashlib.md5(code + np.asarray(codebook).tobytes() + str(len(rows)).encode()).hexdigest()
    starts = range(0, len(rows), block_size)
    targets = [folder / f"block_{start:06d}.npz" for start in starts]
    todo = [(start, target) for start, target in zip(starts, targets) if not _is_done(target, signature)]
    Parallel(n_jobs=n_jobs, batch_size=1, verbose=5)(
        delayed(_extract_block)(rows[start:start + block_size], codebook, fit, target, signature)
        for start, target in todo
    )
    return targets


def _keep(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values).all(axis=0) & (values.var(axis=0, dtype=np.float64) > 1e-12)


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
    folder = FEATURES / "blocks"
    blocks = extract_all(rows, codebook, folder, n_jobs=n_jobs)

    small = {name: [] for name in ("row", "label", "hc_full", "hc_leaf", "background", "no_clahe")}
    big = {}  # hog and pixels64 go to disk block by block
    done = 0
    for path in blocks:
        with np.load(path) as block:
            for name in small:
                small[name].append(block[name])
            for name in ("hog", "pixels64"):
                values = block[name]
                if name not in big:
                    big[name] = np.lib.format.open_memmap(FEATURES / f"{name}.npy", mode="w+", dtype=values.dtype,
                                                          shape=(len(rows), values.shape[1]))
                big[name][done:done + len(values)] = values
            done += len(values)
    for array in big.values():
        array.flush()
    del big
    small = {name: np.concatenate(parts) for name, parts in small.items()}
    if not np.array_equal(small["row"], np.arange(len(rows))):
        raise RuntimeError("the blocks do not hold every image once, in order")

    for name, columns in (("hc_full", FULL_COLUMNS), ("hc_leaf", LEAF_COLUMNS)):
        keep = _keep(small[name])
        pd.DataFrame(small[name][:, keep], columns=[c for c, k in zip(columns, keep) if k]).to_parquet(
            FEATURES / f"{name}.parquet", index=False)
    pd.DataFrame(small["background"], columns=BACKGROUND_COLUMNS).to_parquet(FEATURES / "background.parquet", index=False)
    pd.DataFrame(small["no_clahe"], columns=LIGHTNESS_COLUMNS).to_parquet(FEATURES / "no_clahe.parquet", index=False)
    np.save(FEATURES / "hog_index.npy", small["row"].astype(np.int64))
    np.save(FEATURES / "class_labels.npy", small["label"].astype(np.str_))
    shutil.rmtree(folder)
    names = ("hc_full.parquet", "hc_leaf.parquet", "background.parquet", "no_clahe.parquet", "hog.npy", "pixels64.npy",
             "class_labels.npy", "color_codebook.npy")
    return {Path(name).stem: FEATURES / name for name in names}


def build_plantdoc_features(n_jobs: int = -1) -> dict[str, Path]:
    """The same handcrafted features for PlantDoc: row i is image i of data/plantdoc_metadata.csv (T3.9, T2.7)."""
    index = pd.read_csv(DATA / "plantdoc_metadata.csv", usecols=["image_id", "path"])
    if not np.array_equal(index["image_id"], np.arange(len(index))):
        raise ValueError("plantdoc_metadata.csv: image_id must be the row number 0, 1, 2, ...")
    rows = [(i, ROOT / path) for i, path in enumerate(index["path"])]
    codebook = np.load(FEATURES / "color_codebook.npy")
    folder = FEATURES / "blocks_plantdoc"
    blocks = extract_all(rows, codebook, folder, fit=True, n_jobs=n_jobs, block_size=120)
    out = {}
    for name, columns in (("hc_full", FULL_COLUMNS), ("hc_leaf", LEAF_COLUMNS)):
        values = np.concatenate([np.load(path)[name] for path in blocks])
        kept = pd.read_parquet(FEATURES / f"{name}.parquet").columns  # same columns as PlantVillage
        out[name] = FEATURES / f"{name}_plantdoc.parquet"
        pd.DataFrame(values, columns=columns)[list(kept)].to_parquet(out[name], index=False)
    shutil.rmtree(folder)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["plantvillage", "plantdoc"], default="plantvillage")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    outputs = (build_plantdoc_features(args.n_jobs) if args.source == "plantdoc"
               else build_features(args.limit, args.n_jobs))
    for name, path in outputs.items():
        print(name, path)


if __name__ == "__main__":
    # Worker processes cannot find the functions of __main__: run the copy that they can import.
    from src.build_features import main as importable_main

    importable_main()
