"""Shared image preprocessing and feature extraction for WP3."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from skimage import filters, morphology
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import label, perimeter, regionprops
from skimage.util import img_as_ubyte

from src.config import SEED


COLOR_COLUMN_NAMES = (
    [f"col_{channel}_{stat}" for channel in ("rgb", "hsv", "lab") for stat in ("mean", "std", "skew")]
)
COLOR_COLUMN_NAMES = (
    ["col_rgb_mean_r", "col_rgb_mean_g", "col_rgb_mean_b",
     "col_rgb_std_r", "col_rgb_std_g", "col_rgb_std_b",
     "col_rgb_skew_r", "col_rgb_skew_g", "col_rgb_skew_b",
     "col_hsv_mean_h", "col_hsv_mean_s", "col_hsv_mean_v",
     "col_hsv_std_h", "col_hsv_std_s", "col_hsv_std_v",
     "col_hsv_skew_h", "col_hsv_skew_s", "col_hsv_skew_v",
     "col_lab_mean_l", "col_lab_mean_a", "col_lab_mean_b",
     "col_lab_std_l", "col_lab_std_a", "col_lab_std_b",
     "col_lab_skew_l", "col_lab_skew_a", "col_lab_skew_b"]
    + [f"col_hue_hist_{i:02d}" for i in range(16)]
    + [f"col_saturation_hist_{i:02d}" for i in range(8)]
    + ["col_exg_mean", "col_exg_std"]
    + [f"col_codebook_hist_{i:02d}" for i in range(8)]
)

TEXTURE_COLUMN_NAMES = (
    [f"tex_glcm_{prop}_{i:02d}" for prop in (
        "contrast", "dissimilarity", "homogeneity", "energy", "correlation", "asm"
    ) for i in range(2)]
    + [f"tex_lbp8_{i:02d}" for i in range(10)]
    + [f"tex_lbp16_{i:02d}" for i in range(18)]
)

SHAPE_COLUMN_NAMES = [
    "shp_area", "shp_perimeter", "shp_circularity", "shp_eccentricity",
    "shp_solidity", "shp_aspect_ratio",
    *[f"shp_hu_moment_{i:02d}" for i in range(7)],
]

LESION_COLUMN_NAMES = [
    "les_area_ratio", "les_blob_count", "les_mean_blob_area", "les_max_blob_area",
    "les_mean_lab_l", "les_mean_lab_a", "les_mean_lab_b",
    "les_yellow_ratio", "les_brown_ratio",
]


def preprocess_rgb(rgb: np.ndarray, median: bool = False, clahe: bool = True) -> dict[str, np.ndarray]:
    """Create the colour, grayscale and contrast-enhanced representations."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")

    work = cv2.cvtColor(img_as_ubyte(rgb), cv2.COLOR_RGB2BGR)
    if median:
        work = cv2.medianBlur(work, 3)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    enhanced_lab = lab.copy()
    if clahe:
        enhanced_lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            lab[..., 0]
        )
    return {
        "rgb": cv2.cvtColor(work, cv2.COLOR_BGR2RGB),
        "hsv": hsv,
        "lab": enhanced_lab,
        "gray": gray,
    }


def lab_kmeans_mask(rgb: np.ndarray, k: int = 2) -> np.ndarray:
    """Segment a leaf from Lab pixel colours with k-means (k=2)."""
    cv2.setRNGSeed(SEED)
    lab = cv2.cvtColor(img_as_ubyte(rgb), cv2.COLOR_RGB2LAB)
    pixels = lab[..., 1:].reshape(-1, 2).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, labels, centroids = cv2.kmeans(
        pixels,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS,
    )
    label_image = labels.reshape(lab.shape[:2])

    exg = excess_green(rgb)
    exg_mean = exg.mean(axis=0)
    exg_mean = exg_mean if exg_mean.ndim else np.array([exg_mean])
    return lab_kmeans_select_leaf(label_image, centroids, exg)


def lab_kmeans_select_leaf(label_image: np.ndarray, centroids: np.ndarray, exg: np.ndarray) -> np.ndarray:
    """Choose the k-means component that overlaps the highest-ExG pixels."""
    exg_flat = exg.ravel()
    scores = []
    for component in range(centroids.shape[0]):
        component_pixels = exg_flat[label_image.ravel() == component]
        scores.append(float(component_pixels.mean()) if component_pixels.size else -np.inf)
    return (label_image == int(np.argmax(scores))).astype(np.uint8)


def excess_green(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    total = rgb.sum(axis=2) + 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    r, g, b = r / total, g / total, b / total
    return 2.0 * g - r - b


def otsu_exg_mask(rgb: np.ndarray) -> np.ndarray:
    exg = excess_green(rgb)
    scaled = ((exg - exg.min()) / (exg.max() - exg.min() + 1e-6) * 255).astype(np.uint8)
    threshold = filters.threshold_otsu(scaled)
    mask = scaled >= threshold
    return morphology.remove_small_objects(mask, min_size=64)


def reference_mask(rgb: np.ndarray) -> np.ndarray:
    """PlantVillage reference mask: non-black pixels followed by morphology."""
    mask = np.asarray(rgb).mean(axis=2) > 5
    mask = morphology.binary_opening(mask, morphology.disk(3))
    return morphology.binary_closing(mask, morphology.disk(3))


def mask_metrics(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    iou = intersection / union if union else 1.0
    dice = 2 * intersection / (pred.sum() + truth.sum()) if (pred.sum() + truth.sum()) else 1.0
    return float(iou), float(dice)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    mask = morphology.remove_small_objects(np.asarray(mask, dtype=bool), min_size=64)
    return morphology.binary_closing(mask, morphology.disk(2))


def fit_color_codebook(pixels: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    cv2.setRNGSeed(SEED)
    pixels = np.asarray(pixels, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
    _, labels, centroids = cv2.kmeans(
        pixels,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS,
    )
    return centroids.astype(np.float32), labels.ravel()


def lesion_mask(lab: np.ndarray, mask: np.ndarray, codebook: np.ndarray, lesion_ids: Iterable[int]) -> np.ndarray:
    lab_pixels = lab[..., :].reshape(-1, 3).astype(np.float32)
    distances = np.linalg.norm(lab_pixels[:, None, :] - codebook[None, :, :], axis=2)
    assignments = distances.argmin(axis=1).reshape(lab.shape[:2])
    lesion_ids = set(lesion_ids)
    return np.asarray(mask, dtype=bool) & np.isin(assignments, list(lesion_ids))


def centroid_color_names(codebook: np.ndarray) -> list[str]:
    labels = []
    for centroid in codebook.round().astype(np.uint8).reshape(-1, 1, 1, 3):
        rgb = cv2.cvtColor(centroid, cv2.COLOR_LAB2RGB).reshape(3).astype(np.int16)
        hsv = cv2.cvtColor(np.uint8([[rgb.clip(0, 255)]]), cv2.COLOR_RGB2HSV).reshape(3)
        hue, saturation, value = map(float, hsv)
        if saturation < 35:
            labels.append("other")
        elif 20 <= hue <= 42 and value >= 90:
            labels.append("yellow")
        elif hue <= 25 or (hue >= 170 and saturation >= 40):
            labels.append("brown")
        elif hue >= 35:
            labels.append("green")
        else:
            labels.append("other")
    return labels


def codebook_histogram(
    lab: np.ndarray,
    mask: np.ndarray | None,
    codebook: np.ndarray,
) -> np.ndarray:
    mask_bool = np.ones(lab.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    pixels = lab[mask_bool].astype(np.float32).reshape(-1, 3)
    if pixels.shape[0] == 0:
        return np.zeros(len(codebook), dtype=np.float32)
    distances = np.linalg.norm(pixels[:, None, :] - codebook[None, :, :], axis=2)
    assignments = distances.argmin(axis=1)
    hist = np.bincount(assignments, minlength=len(codebook)).astype(np.float32)
    return hist / hist.sum()


def lesion_features(
    lab: np.ndarray,
    mask: np.ndarray,
    codebook: np.ndarray,
) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    lab_pixels = lab.reshape(-1, 3).astype(np.float32)
    distances = np.linalg.norm(lab_pixels[:, None, :] - codebook[None, :, :], axis=2)
    assignments = distances.argmin(axis=1).reshape(lab.shape[:2])

    names = centroid_color_names(codebook)
    yellow_ids = [i for i, name in enumerate(names) if name == "yellow"]
    brown_ids = [i for i, name in enumerate(names) if name == "brown"]
    lesion = mask_bool & (
        np.isin(assignments, yellow_ids + brown_ids)
        if yellow_ids + brown_ids
        else np.zeros(lab.shape[:2], dtype=bool)
    )

    blobs = label(lesion, connectivity=2)
    props = regionprops(blobs)
    lesion_count = len(props)
    areas = np.asarray([prop.area for prop in props], dtype=np.float32)
    mean_blob_area = float(areas.mean()) if areas.size else 0.0
    max_blob_area = float(areas.max()) if areas.size else 0.0

    leaf_area = max(int(mask_bool.sum()), 1)
    lesion_area_ratio = float(lesion.sum() / leaf_area)
    yellow_ratio = float(np.isin(assignments, yellow_ids)[mask_bool].sum() / leaf_area)
    brown_ratio = float(np.isin(assignments, brown_ids)[mask_bool].sum() / leaf_area)

    lesion_lab = lab[lesion]
    if lesion_lab.size:
        lesion_lab_mean = lesion_lab.reshape(-1, 3).mean(axis=0)
    else:
        lesion_lab_mean = np.zeros(3, dtype=np.float32)

    return np.asarray([
        lesion_area_ratio,
        lesion_count,
        mean_blob_area,
        max_blob_area,
        *lesion_lab_mean,
        yellow_ratio,
        brown_ratio,
    ], dtype=np.float32)


def shape_features(mask: np.ndarray) -> np.ndarray:
    mask = clean_mask(mask)
    props = regionprops(label(mask, connectivity=2))
    if not props:
        return np.zeros(13, dtype=np.float32)
    prop = max(props, key=lambda p: p.area)
    component = np.asarray(prop.image, dtype=np.uint8)
    component_mask = np.zeros(mask.shape, dtype=np.uint8)
    min_row, min_col, max_row, max_col = prop.bbox
    component_mask[min_row:max_row, min_col:max_col] = component
    area = float(prop.area)
    perim = float(perimeter(component_mask))
    circularity = 4 * np.pi * area / (perim * perim + 1e-6)
    eccentricity = float(prop.eccentricity)
    solidity = float(prop.solidity)
    aspect_ratio = float(prop.major_axis_length / (prop.minor_axis_length + 1e-6))
    hu = cv2.HuMoments(cv2.moments(component_mask)).ravel()
    hu = np.log10(np.abs(hu) + 1e-12) * np.sign(hu)
    return np.asarray([area, perim, circularity, eccentricity, solidity, aspect_ratio, *hu], dtype=np.float32)


def handcrafted_features(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    codebook: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return full-image and leaf-only handcrafted feature vectors."""
    representations = preprocess_rgb(rgb)
    rgb_u = representations["rgb"]
    hsv = representations["hsv"]
    lab = representations["lab"]
    gray = representations["gray"]
    leaf_mask = lab_kmeans_mask(rgb_u) if mask is None else clean_mask(mask)

    full = np.concatenate([
        color_features(rgb_u, hsv, lab, codebook=codebook),
        texture_features(gray),
    ])
    leaf = np.concatenate([
        color_features(rgb_u, hsv, lab, mask=leaf_mask, codebook=codebook),
        texture_features(gray, mask=leaf_mask),
        shape_features(leaf_mask),
        lesion_features(lab, leaf_mask, codebook) if codebook is not None else np.zeros(9, dtype=np.float32),
    ])
    return full.astype(np.float32), leaf.astype(np.float32)


def color_features(
    rgb: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    mask: np.ndarray | None = None,
    codebook: np.ndarray | None = None,
) -> np.ndarray:
    out = []
    for image in (rgb, hsv, lab):
        pixels_image = image if mask is None else image[np.asarray(mask, dtype=bool)]
        pixels = pixels_image.reshape(-1, pixels_image.shape[-1]).astype(np.float32) if mask is not None else pixels_image.reshape(-1, pixels_image.shape[-1]).astype(np.float32)
        if pixels.shape[0] == 0:
            pixels = np.zeros((1, 3), dtype=np.float32)
        mean = pixels.mean(axis=0)
        std = pixels.std(axis=0)
        centered = pixels - mean
        skew = (centered**3).mean(axis=0) / (std**3 + 1e-6)
        out.extend([mean, std, skew])
    out = [np.asarray(v).ravel() for v in out]

    if mask is None:
        hue_pixels = hsv[..., 0].ravel()
        sat_pixels = hsv[..., 1].ravel()
        exg = excess_green(rgb)
    else:
        mask_bool = np.asarray(mask, dtype=bool)
        hue_pixels = hsv[..., 0][mask_bool].ravel()
        sat_pixels = hsv[..., 1][mask_bool].ravel()
        exg = excess_green(rgb)[mask_bool]
    hue_hist = np.histogram(hue_pixels, bins=16, range=(0, 179), density=True)[0]
    sat_hist = np.histogram(sat_pixels, bins=8, range=(0, 255), density=True)[0]
    exg_stats = np.asarray([exg.mean(), exg.std()], dtype=np.float32)
    codebook_hist = codebook_histogram(lab, mask, codebook) if codebook is not None else np.zeros(8, dtype=np.float32)
    return np.concatenate([*out, hue_hist, sat_hist, exg_stats, codebook_hist]).astype(np.float32)


def texture_features(gray: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    gray_values = gray if mask is None else gray.copy()
    if mask is not None:
        gray_values = np.where(np.asarray(mask, dtype=bool), gray_values, 0)
    gray32 = (gray_values.astype(np.float32) / 256 * 32).clip(0, 31).astype(np.uint8)

    glcm = graycomatrix(gray32, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    glcm_values = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        values = graycoprops(glcm, prop)
        glcm_values.extend(values.mean(axis=1).ravel())

    lbp8 = local_binary_pattern(gray_values, P=8, R=1, method="uniform")
    lbp16 = local_binary_pattern(gray_values, P=16, R=2, method="uniform")
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        lbp8 = lbp8[mask_bool]
        lbp16 = lbp16[mask_bool]
    else:
        lbp8 = lbp8.ravel()
        lbp16 = lbp16.ravel()
    hist8 = np.histogram(lbp8, bins=10, range=(0, 10), density=True)[0]
    hist16 = np.histogram(lbp16, bins=18, range=(0, 18), density=True)[0]
    return np.asarray([*glcm_values, *hist8, *hist16], dtype=np.float32)


def hog_feature(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_as_ubyte(rgb), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)


def background_features(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    points = np.asarray([
        rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1],
        rgb[0, w // 2], rgb[h // 2, 0], rgb[h - 1, w // 2], rgb[h // 2, w - 1],
    ], dtype=np.float32)
    border = np.zeros((h, w), dtype=bool)
    border[:10, :] = True
    border[-10:, :] = True
    border[:, :10] = True
    border[:, -10:] = True
    pixels = rgb[border].astype(np.float32)
    hsv = cv2.cvtColor(img_as_ubyte(rgb), cv2.COLOR_RGB2HSV)[border].astype(np.float32)
    frame_stats = np.concatenate([pixels.mean(axis=0), pixels.std(axis=0),
                                  hsv.mean(axis=0), hsv.std(axis=0)])
    return np.concatenate([points.ravel(), frame_stats]).astype(np.float32)
