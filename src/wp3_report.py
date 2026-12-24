"""WP3 results and figures from the finished feature files (README T3.1 to T3.3, T3.6, T3.8).

  python -m src.wp3_report clahe          # T3.1 random forest on PV-Sub with and without CLAHE
  python -m src.wp3_report segmentation   # T3.2 IoU and Dice of the masks on 500 images (fig32)
  python -m src.wp3_report lesions        # T3.3 codebook and lesion examples (fig33), sheet for the check by eye
  python -m src.wp3_report timing         # T3.6 time per image and memory; run it on a quiet machine
  python -m src.wp3_report border         # T3.8 share of leaf pixels in the background regions
  python -m src.wp3_report preprocessing  # T3.1 before/after figure (fig31)
"""
from __future__ import annotations

import argparse
import platform
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import cross_val_score

import src.plotting as plotting
from src.build_features import LIGHTNESS_COLUMNS, read_rgb256, sample_leaf_pixels
from src.config import CLASSES, DATA, FEATURES, ROOT, SEED
from src.features import (
    LIGHTNESS_LEAF,
    assign_codebook,
    background_features,
    centroid_color_names,
    color_features,
    fit_color_codebook,
    hog_feature,
    lab_kmeans_mask,
    lesion_features,
    lesion_mask,
    mask_metrics,
    otsu_exg_mask,
    preprocess_rgb,
    reference_mask,
    shape_features,
    texture_features,
)
from src.io_utils import save_results
from src.wp5_data import load_labels, load_pv_sub, load_split
from src.wp5_eval import make_cv, paired_ci
from src.wp5_models import make_pipeline

LESION_NAMES = ("yellow", "brown")


def clean_rows() -> np.ndarray:
    """Row numbers of the clean images (T1.6)."""
    return np.sort(pd.read_csv(DATA / "split.csv", usecols=["image_id"])["image_id"].to_numpy())


def image_paths(column: str = "color_path") -> list:
    return [ROOT / path for path in pd.read_csv(DATA / "metadata.csv", usecols=[column])[column]]


def sample_clean(size: int, seed: int = SEED) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(clean_rows(), size=size, replace=False))


# --- T3.1 ---------------------------------------------------------------------------------------

def without_clahe(leaf: pd.DataFrame, lightness: pd.DataFrame) -> pd.DataFrame:
    """hc_leaf with the four lightness features calculated without CLAHE: CLAHE changes no other feature."""
    leaf = leaf.copy()
    for name in LIGHTNESS_LEAF:
        if name in leaf:
            leaf[name] = lightness[f"leaf_{name}"].to_numpy()
    return leaf


def run_clahe(seeds: tuple[int, ...] = (42, 43, 44)) -> pd.DataFrame:
    """T3.1: random forest on PV-Sub with and without CLAHE, on the same grouped folds."""
    y = load_labels()
    split = load_split(y)
    rows = load_pv_sub(split, y)
    leaf = pd.read_parquet(FEATURES / "hc_leaf.parquet")
    plain = without_clahe(leaf, pd.read_parquet(FEATURES / "no_clahe.parquet", columns=LIGHTNESS_COLUMNS))
    scores = {}
    for name, table in (("with CLAHE", leaf), ("without CLAHE", plain)):
        X = table.to_numpy(dtype=np.float32)[rows]
        scores[name] = np.concatenate([
            cross_val_score(make_pipeline("forest").set_params(clf__n_estimators=300, clf__random_state=seed), X, y[rows],
                            groups=split.groups[rows], cv=make_cv(seed=seed), scoring="f1_macro", n_jobs=1)
            for seed in seeds])
    gap, low, high = paired_ci(scores["with CLAHE"], scores["without CLAHE"])
    table = pd.DataFrame([{"variant": name, "model": "forest", "n_images": len(rows), "n_folds": len(values),
                           "cv_mean": values.mean(), "cv_std": values.std()} for name, values in scores.items()])
    table["gap_with_minus_without"], table["ci_low"], table["ci_high"] = gap, low, high
    save_results(table, "wp3_preprocessing_ablation")
    return table


def plot_preprocessing(rows: tuple[int, ...] | None = None) -> None:
    """fig31: L* before and after CLAHE, and the a*b* channels that the masks use."""
    paths, y = image_paths(), load_labels()
    if rows is None:
        wanted = ("Apple___Apple_scab", "Tomato___Early_blight")
        rows = tuple(int(np.flatnonzero(y == CLASSES.index(name))[40]) for name in wanted)
    fig, axes = plt.subplots(len(rows), 5, figsize=(7.2, 1.55 * len(rows)), squeeze=False)
    for i, row in enumerate(rows):
        rgb = read_rgb256(paths[row])
        before, after = preprocess_rgb(rgb, clahe=False)["lab"], preprocess_rgb(rgb)["lab"]
        panels = [("RGB image", rgb, None), ("L*", before[..., 0], (0, 255)), ("L* after CLAHE", after[..., 0], (0, 255)),
                  ("a*", before[..., 1], (90, 166)), ("b*", before[..., 2], (90, 200))]
        for ax, (title, image, limits) in zip(axes[i], panels):
            ax.imshow(image, **({} if limits is None else {"cmap": "gray", "vmin": limits[0], "vmax": limits[1]}))
            ax.set_axis_off()
            if i == 0:
                ax.set_title(title, fontsize=9)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    plotting.savefig(fig, "fig31_preprocessing")


# --- T3.2 ---------------------------------------------------------------------------------------

def _mask_scores(row: int, color_path, segmented_path) -> dict:
    rgb = read_rgb256(color_path)
    truth = reference_mask(read_rgb256(segmented_path))
    k_iou, k_dice = mask_metrics(lab_kmeans_mask(rgb), truth)
    e_iou, e_dice = mask_metrics(otsu_exg_mask(rgb), truth)
    return {"image_id": row, "kmeans_iou": k_iou, "kmeans_dice": k_dice, "exg_otsu_iou": e_iou, "exg_otsu_dice": e_dice}


def run_segmentation(n_images: int = 500, n_jobs: int = -1) -> pd.DataFrame:
    """T3.2: our masks against the segmented version, on random clean images."""
    color, segmented = image_paths(), image_paths("segmented_path")
    rows = sample_clean(n_images)
    table = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(_mask_scores)(int(r), color[r], segmented[r]) for r in rows))
    labels = load_labels()
    table.insert(1, "label", [CLASSES[i] for i in labels[rows]])
    save_results(table, "wp3_segmentation")
    summary = []
    for method, name in (("kmeans", "k-means, k = 2"), ("exg_otsu", "ExG + Otsu")):
        iou, dice = table[f"{method}_iou"], table[f"{method}_dice"]
        summary.append({"method": name, "n_images": len(table), "iou_mean": iou.mean(), "iou_median": iou.median(),
                        "dice_mean": dice.mean(), "dice_median": dice.median(), "share_iou_below_0.5": (iou < 0.5).mean()})
    summary = pd.DataFrame(summary)
    save_results(summary, "wp3_segmentation_summary")
    _plot_segmentation(table, color, segmented)
    return summary


def _plot_segmentation(table: pd.DataFrame, color: list, segmented: list) -> None:
    """fig32: a good, a median and a poor k-means mask, and the IoU of both methods."""
    ordered = table.sort_values("kmeans_iou").reset_index(drop=True)
    picks = [("poor (5th percentile)", 0.05), ("median", 0.5), ("good (95th percentile)", 0.95)]
    fig = plt.figure(figsize=(7.2, 4.1))
    grid = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 1.9], wspace=0.08, hspace=0.2)
    for i, (name, q) in enumerate(picks):
        row = ordered.iloc[int(q * (len(ordered) - 1))]
        rgb = read_rgb256(color[int(row.image_id)])
        panels = [("image", rgb), ("reference", reference_mask(read_rgb256(segmented[int(row.image_id)]))),
                  ("k-means", lab_kmeans_mask(rgb)), ("ExG + Otsu", otsu_exg_mask(rgb))]
        for j, (title, image) in enumerate(panels):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(image, cmap=None if j == 0 else "gray")
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(name, fontsize=6.5)
            if j in (2, 3):
                iou = row.kmeans_iou if j == 2 else row.exg_otsu_iou
                ax.set_xlabel(f"IoU {iou:.2f}", fontsize=7, labelpad=2)
    ax = fig.add_subplot(grid[:, 4])
    bins = np.linspace(0, 1, 26)
    for column, label, style in (("kmeans_iou", "k-means", {"color": "#1f77b4", "alpha": 0.75}),
                                 ("exg_otsu_iou", "ExG + Otsu", {"color": "#d95f02", "histtype": "step", "linewidth": 1.6})):
        ax.hist(table[column], bins=bins, label=label, **style)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set(xlabel="IoU with the reference mask", ylabel="images")
    ax.legend(frameon=False, loc="upper left")
    plotting.savefig(fig, "fig32_segmentation")


# --- T3.3 ---------------------------------------------------------------------------------------

def _lesions(rgb: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = lab_kmeans_mask(rgb)
    ids = [i for i, name in enumerate(centroid_color_names(codebook)) if name in LESION_NAMES]
    return mask.astype(bool), lesion_mask(preprocess_rgb(rgb)["lab"], mask, codebook, ids)


def _overlay(rgb: np.ndarray, mask: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    """The leaf in its own colors on a pale background, with the lesion pixels in magenta."""
    out = np.where(mask[..., None], rgb, 235).astype(np.uint8)
    out[lesion] = (230, 0, 180)
    return out


def codebook_table(codebook: np.ndarray, pixels: np.ndarray) -> pd.DataFrame:
    assignments = assign_codebook(pixels[None].astype(np.uint8), codebook)[0]
    share = np.bincount(assignments, minlength=len(codebook)) / len(pixels)
    return pd.DataFrame({"centroid": np.arange(len(codebook)), "a": codebook[:, 0] - 128, "b": codebook[:, 1] - 128,
                         "color": centroid_color_names(codebook), "share_of_leaf_pixels": share})


def run_lesions(n_jobs: int = -1, per_class: int = 5) -> pd.DataFrame:
    """T3.3: codebook table, examples of lesion masks (fig33), and a sheet with 5 images per class for the check by eye."""
    codebook = np.load(FEATURES / "color_codebook.npy")
    pixels = sample_leaf_pixels(n_jobs=n_jobs)
    if not np.array_equal(fit_color_codebook(pixels, k=len(codebook))[0], codebook):
        raise RuntimeError("features/color_codebook.npy does not come from the current split: run src.build_features again")
    table = codebook_table(codebook, pixels)
    save_results(table, "wp3_codebook")

    paths, y = image_paths(), load_labels()
    clean = clean_rows()
    rng = np.random.default_rng(SEED)
    picks = {c: rng.choice(clean[y[clean] == c], size=per_class, replace=False) for c in range(len(CLASSES))}
    _plot_lesions(table, codebook, paths, y)
    fig, axes = plt.subplots(len(CLASSES), 2 * per_class, figsize=(2 * per_class * 0.95, len(CLASSES) * 1.05))
    for c, line in enumerate(axes):
        for k, row in enumerate(picks[c]):
            rgb = read_rgb256(paths[row])
            line[2 * k].imshow(rgb)
            line[2 * k + 1].imshow(_overlay(rgb, *_lesions(rgb, codebook)))
        for ax in line:
            ax.set_axis_off()
        line[0].set_title(f"{plotting.short_label(CLASSES[c])}  (ids {', '.join(map(str, picks[c]))})", fontsize=6, loc="left")
    fig.subplots_adjust(wspace=0.03, hspace=0.18)
    fig.savefig(DATA / "wp3_lesion_review.png", dpi=110)
    plt.close(fig)
    return table


# Images of the review sheet shown in fig33. In the last one, the lesion at the edge of the leaf is outside the mask.
LESION_EXAMPLES = (688, 7908, 25627, 35314, 53996, 39315)


def _plot_lesions(table: pd.DataFrame, codebook: np.ndarray, paths: list, labels: np.ndarray) -> None:
    """fig33: (a) the 8 centroids in the a*b* plane, (b) images and their lesion pixels."""
    fig = plt.figure(figsize=(7.2, 2.3))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1, 2.6], wspace=0.06)
    ax = fig.add_subplot(left)
    lab = np.stack([np.full(len(codebook), 150), codebook[:, 0], codebook[:, 1]], axis=1).round().astype(np.uint8)
    colors = cv2.cvtColor(lab[None], cv2.COLOR_LAB2RGB)[0] / 255
    ax.scatter(table["a"], table["b"], s=25 + 420 * table["share_of_leaf_pixels"], c=colors, edgecolor="black", linewidth=0.7)
    for row in table[table["color"].isin(LESION_NAMES)].itertuples():
        ax.annotate(f"{row.color}\n{row.share_of_leaf_pixels:.0%}", (row.a, row.b), fontsize=6.5, xytext=(0, -20),
                    textcoords="offset points", ha="center")
    ax.annotate("6 green centroids", (-19, 39), fontsize=6.5, ha="center")
    ax.margins(0.2)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("a* (green to red)", fontsize=7.5)
    ax.set_ylabel("b* (blue to yellow)", fontsize=7.5, labelpad=1)
    ax.set_title("(a) Color codebook", fontsize=8.5)
    grid = right.subgridspec(2, len(LESION_EXAMPLES), wspace=0.05, hspace=0.05)
    for j, image_id in enumerate(LESION_EXAMPLES):
        rgb = read_rgb256(paths[image_id])
        for i, image in enumerate((rgb, _overlay(rgb, *_lesions(rgb, codebook)))):
            cell = fig.add_subplot(grid[i, j])
            cell.imshow(image)
            cell.set_axis_off()
            if i == 0:
                cell.set_title(plotting.short_label(CLASSES[labels[image_id]]).replace(": ", ":\n"), fontsize=6)
    plotting.savefig(fig, "fig33_lesions")


# --- T3.6 ---------------------------------------------------------------------------------------

def _seconds(function, *args, **kwargs) -> tuple[float, object]:
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return time.perf_counter() - start, result


def run_timing(n_images: int = 1000, vgg_images: int = 200) -> pd.DataFrame:
    """T3.6: median time per image of each family (one process, one thread), and the memory of each feature file.

    "handcrafted" is the leaf-only vector of the classifiers: color spaces, mask, color, texture, shape, lesion.
    The reading of the file is not included. VGG16 on the GPU is timed apart: add its row vgg16_cuda after this run.
    """
    cv2.setNumThreads(1)
    codebook = np.load(FEATURES / "color_codebook.npy")
    paths = image_paths()
    steps: dict[str, list[float]] = {}
    for row in np.random.default_rng(SEED).permutation(sample_clean(n_images)):
        rgb = read_rgb256(paths[row])
        times = {}
        times["color_spaces"], r = _seconds(preprocess_rgb, rgb)
        times["leaf_mask"], mask = _seconds(lab_kmeans_mask, rgb)
        times["color"], _ = _seconds(color_features, r["rgb"], r["hsv"], r["lab"], mask=mask, codebook=codebook)
        times["texture"], _ = _seconds(texture_features, r["gray"], mask=mask)
        times["shape"], _ = _seconds(shape_features, mask)
        times["lesion"], _ = _seconds(lesion_features, r["lab"], mask, codebook)
        times["handcrafted"] = sum(times.values())
        times["hog"], _ = _seconds(hog_feature, rgb)
        times["background"], _ = _seconds(background_features, rgb)
        times["pixels64"], _ = _seconds(cv2.resize, rgb, (64, 64), interpolation=cv2.INTER_AREA)
        for name, value in times.items():
            steps.setdefault(name, []).append(value)
    cpu = platform.processor() or platform.machine()
    records = [{"feature_family": name, "median_seconds_per_image": float(np.median(values)), "hardware": f"{cpu}, 1 thread",
                "sample_size": len(values)} for name, values in steps.items()]
    records += _time_vgg16(paths, vgg_images, cpu)
    files = {"hc_leaf": "hc_leaf.parquet", "hc_full": "hc_full.parquet", "hog": "hog.npy", "background": "background.parquet",
             "pixels64": "pixels64.npy", "vgg16_color": "vgg16_color.npy"}
    for name, file in files.items():
        path = FEATURES / file
        array = pd.read_parquet(path).to_numpy() if path.suffix == ".parquet" else np.load(path, mmap_mode="r")
        records.append({"feature_family": f"{name} (file)", "array_bytes": array.nbytes, "disk_bytes": path.stat().st_size})
    table = pd.DataFrame(records)
    save_results(table, "wp3_timing")
    return table


def _time_vgg16(paths: list, n_images: int, cpu: str) -> list[dict]:
    import torch

    from src.vgg16_features import VGG16Extractor

    extractor = VGG16Extractor()
    values = []
    for row in sample_clean(n_images):
        rgb = read_rgb256(paths[row])
        values.append(_seconds(extractor.extract, rgb)[0])
    device = torch.cuda.get_device_name() if extractor.device.type == "cuda" else f"{cpu}, {torch.get_num_threads()} threads"
    return [{"feature_family": f"vgg16_{extractor.device.type}", "median_seconds_per_image": float(np.median(values)),
             "hardware": device, "sample_size": len(values)}]


# --- T3.8 ---------------------------------------------------------------------------------------

def _border_shares(path) -> tuple[float, float]:
    mask = lab_kmeans_mask(read_rgb256(path)).astype(bool)
    h, w = mask.shape
    points = [mask[y, x] for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (0, w // 2), (h // 2, 0),
                                      (h - 1, w // 2), (h // 2, w - 1))]
    frame = np.ones_like(mask)
    frame[10:-10, 10:-10] = False
    return float(np.mean(points)), float(mask[frame].mean())


def run_border(n_images: int = 1000, n_jobs: int = -1) -> pd.DataFrame:
    """T3.8: how much leaf the background features still see, according to our masks."""
    paths = image_paths()
    shares = np.asarray(Parallel(n_jobs=n_jobs)(delayed(_border_shares)(paths[r]) for r in sample_clean(n_images)))
    table = pd.DataFrame([{"region": region, "mean_share_of_leaf_pixels": values.mean(),
                           "share_of_images_without_leaf": (values == 0).mean(), "sample_size": len(values)}
                          for region, values in zip(("8 border pixels", "10-pixel frame"), shares.T)])
    save_results(table, "wp3_border_share")
    return table


TASKS = {"clahe": run_clahe, "segmentation": run_segmentation, "lesions": run_lesions, "timing": run_timing,
         "border": run_border, "preprocessing": plot_preprocessing}


def main() -> None:
    parser = argparse.ArgumentParser(description="WP3 results and figures.")
    parser.add_argument("task", choices=[*TASKS, "all"])
    args = parser.parse_args()
    for name in (list(TASKS) if args.task == "all" else [args.task]):
        table = TASKS[name]()
        print(f"--- {name}")
        if table is not None:
            print(table.to_string(index=False))


if __name__ == "__main__":
    # Worker processes cannot find the functions of __main__: run the copy that they can import.
    from src.wp3_report import main as importable_main

    importable_main()
