"""WP1 data audit: image index, integrity, duplicates, quality and cleaning (T1.1 to T1.3, T1.5 to T1.7).

Run with ``python -m src.wp1_audit`` after downloading the datasets. Only the pixels and the class label
(the folder name) are used (README §2.3, rule 0): file names serve to open and pair the files, and the leaf
map and the split lists that come with the dataset are never read. ``image_id`` is the row number (rule 5),
in the same order as the WP3 feature files. Near-duplicate pairs and quality outliers are review
candidates, not automatic label corrections. The groups and the split are built by src/wp1_split.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import imagehash as _imagehash
except ImportError:
    _imagehash = None

from src.config import (
    CLASSES,
    DATA,
    FIGURES,
    PD_ROOT,
    PV_ROOT,
    RESULTS,
    ROOT,
    SEED,
)
from src.io_utils import pmap

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_SIZE = (256, 256)
PUBLISHED_COUNTS = (
    ("project_huggingface", 54305, "Hugging Face dataset card, as cited in README §2.1"),
    ("original_paper", 54306, "Hughes & Salathé (2015), as cited in README §2.1"),
    ("tensorflow_datasets", 54303, "TensorFlow Datasets plant_village, as cited in README §2.1"),
)
METADATA_COLUMNS = (
    "image_id", "color_path", "grayscale_path", "segmented_path", "label", "crop", "disease", "is_healthy",
    "grayscale_match_status", "grayscale_match_method", "grayscale_match_candidates",
    "segmented_match_status", "segmented_match_method", "segmented_match_candidates",
    "width", "height", "channels", "color_mode", "file_size",
)
INTEGRITY_COLUMNS = (
    "image_id", "color_readable", "color_dimensions_ok", "color_rgb", "color_mode",
    "grayscale_match_status", "grayscale_exists", "grayscale_readable", "grayscale_dimensions_ok",
    "segmented_match_status", "segmented_exists", "segmented_readable", "segmented_dimensions_ok", "issues",
)
DUPLICATE_COLUMNS = (
    "image_a_id", "image_b_id", "label_a", "label_b", "pair_type", "phash_hamming", "dhash_hamming",
    "label_conflict",
)
QUALITY_COLUMNS = (
    "image_id", "label", "brightness", "rms_contrast", "sharpness_laplacian_variance", "mean_saturation",
    "leaf_pixel_share", "outlier_metrics", "is_quality_outlier",
)
PLANTDOC_COLUMNS = (
    "image_id", "path", "original_path", "source_commit", "split", "plantdoc_class", "candidate_target_label",
    "plantvillage_label", "mapping_status", "is_shared_class", "width", "height", "channels",
    "color_mode", "file_size",
)
CLEAN_INDEX_COLUMNS = METADATA_COLUMNS + ("cleaning_status",)
DUPLICATE_REVIEW_COLUMNS = DUPLICATE_COLUMNS + (
    "image_a_path", "image_b_path", "review_status", "reviewer", "review_notes",
    "phash_threshold_used", "dhash_threshold_used",
)
QUALITY_REVIEW_COLUMNS = QUALITY_COLUMNS + ("color_path", "review_status", "review_category", "review_notes")
CLEANING_EXCLUSION_COLUMNS = ("image_id", "label", "removal_rule", "duplicate_kept_image_id")
COUNT_COMPARISON_COLUMNS = (
    "reference", "published_count", "observed_color_files", "difference_observed_minus_published", "source",
    "interpretation",
)
PLANTDOC_INTEGRITY_COLUMNS = ("image_id", "path", "readable", "dimensions", "channels", "issues")
PAIRING_REVIEW_COLUMNS = (
    "image_id", "color_path", "label", "version", "match_status", "match_method",
    "version_path", "candidate_paths",
)
UUID_PREFIX = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}___", re.IGNORECASE)
def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def _display_path(path: Path) -> str:
    """Store portable repository-relative paths, retaining absolute temp paths in tests."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _version_stem_key(relative: str, version: str) -> Tuple[str, str]:
    path = PurePosixPath(relative)
    stem = path.stem
    if version == "segmented" and stem.endswith("_final_masked"):
        stem = stem[:-len("_final_masked")]
    return path.parent.as_posix(), stem


def _without_uuid(key: Tuple[str, str]) -> Tuple[str, str]:
    return key[0], UUID_PREFIX.sub("", key[1], count=1)


def _version_path_indexes(relatives: Sequence[str], version: str) -> Tuple[dict, dict]:
    exact = defaultdict(list)
    without_uuid = defaultdict(list)
    for relative in sorted(relatives):
        key = _version_stem_key(relative, version)
        exact[key].append(relative)
        without_uuid[_without_uuid(key)].append(relative)
    return exact, without_uuid


def _match_version(relative: str, color_indexes: Tuple[dict, dict], version_indexes: Tuple[dict, dict]) -> Tuple[Optional[str], str, str, List[str]]:
    key = _version_stem_key(relative, "color")
    exact = version_indexes[0].get(key, [])
    if exact:
        if len(exact) == 1 and len(color_indexes[0].get(key, [])) == 1:
            return exact[0], "matched", "exact_stem", []
        return None, "ambiguous", "", exact

    key = _without_uuid(key)
    candidates = version_indexes[1].get(key, [])
    if not candidates:
        return None, "missing", "", []
    if len(candidates) == 1 and len(color_indexes[1].get(key, [])) == 1:
        return candidates[0], "matched", "unique_without_uuid", []
    return None, "ambiguous", "", candidates


def _image_details(path: Path) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[str], Optional[str]]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            channels = len(image.getbands())
            image.verify()
        return width, height, channels, mode, None
    except Exception as exc:  # Pillow raises several decoder-specific exception types.
        return None, None, None, None, f"{type(exc).__name__}: {exc}"


def build_plantvillage_metadata(pv_root: Path, n_jobs: int = 1) -> List[dict]:
    """T1.1: one row per color image, sorted by relative path; image_id is the row number."""
    raw_root = Path(pv_root) / "raw"
    color_root = raw_root / "color"
    if not color_root.is_dir():
        raise FileNotFoundError(f"PlantVillage color images not found: {color_root}")

    relatives = {
        version: sorted(
            path.relative_to(raw_root / version).as_posix()
            for path in (raw_root / version).rglob("*")
            if _is_image(path)
        )
        for version in ("color", "grayscale", "segmented")
    }
    indexes = {version: _version_path_indexes(paths, version) for version, paths in relatives.items()}
    color_paths = [color_root / relative for relative in relatives["color"]]
    details = pmap(_image_details, color_paths, n_jobs=n_jobs)

    records = []
    for image_id, (relative, color_path) in enumerate(zip(relatives["color"], color_paths)):
        label = PurePosixPath(relative).parts[0]
        crop, disease = label.split("___", 1) if "___" in label else (label, "unknown")
        version_fields = {}
        for version in ("grayscale", "segmented"):
            version_root = raw_root / version
            matched, status, method, candidates = _match_version(relative, indexes["color"], indexes[version])
            version_fields[f"{version}_path"] = _display_path(version_root / matched) if matched else ""
            version_fields[f"{version}_match_status"] = status
            version_fields[f"{version}_match_method"] = method
            version_fields[f"{version}_match_candidates"] = (
                json.dumps([_display_path(version_root / candidate) for candidate in candidates], ensure_ascii=False)
                if candidates else ""
            )
        width, height, channels, color_mode, _ = details[image_id]
        records.append({
            "image_id": image_id,
            "color_path": _display_path(color_path),
            **version_fields,
            "label": label,
            "crop": crop,
            "disease": disease,
            "is_healthy": disease.lower() == "healthy",
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": color_mode,
            "file_size": color_path.stat().st_size,
        })
    return records


def _integrity_row(row: dict) -> dict:
    issues = []
    width, height, _, mode, error = _image_details(_resolve_path(row["color_path"]))
    color_readable = error is None
    color_size_ok = color_readable and (width, height) == EXPECTED_SIZE
    color_rgb = color_readable and mode == "RGB"
    if not color_readable:
        issues.append("unreadable_color")
    elif not color_size_ok:
        issues.append("wrong_color_dimensions")
    if color_readable and not color_rgb:
        issues.append("non_rgb_color")

    version_info = {}
    for version in ("grayscale", "segmented"):
        path_value = row[f"{version}_path"]
        path = _resolve_path(path_value) if path_value else None
        exists = path is not None and path.is_file()
        size, readable = None, False
        if exists:
            version_width, version_height, _, _, version_error = _image_details(path)
            size, readable = (version_width, version_height), version_error is None
        size_ok = readable and size == EXPECTED_SIZE
        if row[f"{version}_match_status"] == "ambiguous":
            issues.append(f"ambiguous_{version}")
        elif not exists:
            issues.append(f"missing_{version}")
        elif not readable:
            issues.append(f"unreadable_{version}")
        elif not size_ok:
            issues.append(f"wrong_{version}_dimensions")
        version_info.update({
            f"{version}_match_status": row[f"{version}_match_status"],
            f"{version}_exists": exists,
            f"{version}_readable": readable,
            f"{version}_dimensions_ok": size_ok,
        })
    return {
        "image_id": row["image_id"],
        "color_readable": color_readable,
        "color_dimensions_ok": color_size_ok,
        "color_rgb": color_rgb,
        "color_mode": mode or "",
        **version_info,
        "issues": ";".join(issues),
    }


def check_plantvillage_integrity(metadata: Sequence[dict], n_jobs: int = 1) -> List[dict]:
    """T1.2: decoding, size, color mode and grayscale/segmented twins of every image."""
    return pmap(_integrity_row, metadata, n_jobs=n_jobs)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _dct_matrix(size: int) -> np.ndarray:
    points = np.arange(size, dtype=np.float64)
    frequencies = np.arange(size, dtype=np.float64)[:, None]
    return 2 * np.cos(np.pi * (2 * points + 1) * frequencies / (2 * size))


def _fallback_phash(image: Image.Image, hash_size: int = 8) -> int:
    pixels = np.asarray(image.convert("L").resize((hash_size * 4, hash_size * 4), Image.Resampling.LANCZOS), dtype=np.float64)
    matrix = _dct_matrix(pixels.shape[0])
    low = np.einsum(
        "ai,ij,bj->ab",
        matrix[:hash_size], pixels, matrix[:hash_size], optimize=False,
    )
    median = float(np.median(low))
    bits = low > median
    return int("".join("1" if bit else "0" for bit in bits.flat), 2)


def _fallback_dhash(image: Image.Image, hash_size: int = 8) -> int:
    pixels = np.asarray(image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS), dtype=np.uint8)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return int("".join("1" if bit else "0" for bit in bits.flat), 2)


def _image_hashes(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        image.load()
        if _imagehash is None:
            return _fallback_phash(image), _fallback_dhash(image)
        return int(str(_imagehash.phash(image)), 16), int(str(_imagehash.dhash(image)), 16)


def _file_hashes(path_value: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """MD5 of the file and (pHash, dHash) of the pixels; None when the file cannot be read."""
    path = _resolve_path(path_value)
    if not path.is_file():
        return None, None
    try:
        return _md5(path), _image_hashes(path)
    except Exception:  # Pillow raises several decoder-specific exception types.
        return _md5(path), None


def _close_pairs(hashes: np.ndarray, radius: int, block: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """All pairs left < right with a Hamming distance <= radius on at least one column of 64-bit hashes."""
    lefts, rights = [], []
    for start in range(0, len(hashes), block):
        close = np.zeros((min(block, len(hashes) - start), len(hashes) - start), dtype=bool)
        for column in hashes.T:
            close |= np.bitwise_count(column[start:start + block, None] ^ column[None, start:]) <= radius
        left, right = np.nonzero(close)
        upper = left < right
        lefts.append(left[upper] + start)
        rights.append(right[upper] + start)
    if not lefts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(lefts), np.concatenate(rights)


def _pair_row(left: dict, right: dict, pair_type: str, phash_distance: Optional[int], dhash_distance: Optional[int]) -> dict:
    return {
        "image_a_id": left["image_id"],
        "image_b_id": right["image_id"],
        "label_a": left["label"],
        "label_b": right["label"],
        "pair_type": pair_type,
        "phash_hamming": phash_distance,
        "dhash_hamming": dhash_distance,
        "label_conflict": left["label"] != right["label"],
    }


def find_duplicate_pairs(
    metadata: Sequence[dict], phash_threshold: int = 8, dhash_threshold: int = 8,
    review_margin: int = 4, review_size: int = 50, seed: int = SEED, n_jobs: int = 1,
) -> Tuple[List[dict], List[dict]]:
    """T1.3: exact copies (MD5) and perceptual candidates, plus a random sample of pairs for a human check.

    The sample also covers pairs up to review_margin above the thresholds, sorted from the closest pair.
    """
    if not 0 <= phash_threshold <= 64 or not 0 <= dhash_threshold <= 64:
        raise ValueError("64-bit hash thresholds must be between 0 and 64")
    if review_margin < 0:
        raise ValueError("review_margin must be non-negative")
    records = list(metadata)
    file_hashes = pmap(_file_hashes, [row["color_path"] for row in records], n_jobs=n_jobs)

    md5_groups = defaultdict(list)
    for index, (md5, _) in enumerate(file_hashes):
        if md5 is not None:
            md5_groups[md5].append(index)
    exact = {pair for group in md5_groups.values() for pair in combinations(group, 2)}

    rows = np.asarray([index for index, (_, hashes) in enumerate(file_hashes) if hashes is not None], dtype=np.int64)
    hashes = np.asarray([file_hashes[index][1] for index in rows], dtype=np.uint64).reshape(-1, 2)
    left, right = _close_pairs(hashes, max(phash_threshold, dhash_threshold) + review_margin)
    phash, dhash = np.bitwise_count(hashes[left] ^ hashes[right]).astype(int).T
    left, right = rows[left], rows[right]

    duplicates = {
        pair: _pair_row(records[pair[0]], records[pair[1]], "exact",
                        *((0, 0) if file_hashes[pair[0]][1] is not None else (None, None)))
        for pair in exact
    }
    for i in np.flatnonzero((phash <= phash_threshold) | (dhash <= dhash_threshold)):
        pair = (int(left[i]), int(right[i]))
        if pair not in exact:
            duplicates[pair] = _pair_row(
                records[pair[0]], records[pair[1]], "perceptual_candidate", int(phash[i]), int(dhash[i]))

    near = (phash <= phash_threshold + review_margin) | (dhash <= dhash_threshold + review_margin)
    candidates = [i for i in np.flatnonzero(near) if (int(left[i]), int(right[i])) not in exact]
    chosen = np.random.default_rng(seed).choice(
        len(candidates), size=min(review_size, len(candidates)), replace=False) if candidates else []
    review = []
    for i in sorted((candidates[k] for k in chosen), key=lambda i: (min(phash[i], dhash[i]), left[i], right[i])):
        a, b = records[left[i]], records[right[i]]
        review.append({
            **_pair_row(a, b, "perceptual_candidate", int(phash[i]), int(dhash[i])),
            "image_a_path": a["color_path"],
            "image_b_path": b["color_path"],
            "review_status": "pending_manual_review",
            "reviewer": "",
            "review_notes": "",
            "phash_threshold_used": phash_threshold,
            "dhash_threshold_used": dhash_threshold,
        })
    return [duplicates[pair] for pair in sorted(duplicates)], review


def _quality_values(row: dict) -> Optional[dict]:
    path = _resolve_path(row["color_path"])
    try:
        with Image.open(path) as image:
            image.load()
            gray = np.asarray(image.convert("L"), dtype=np.float64)
            hsv = np.asarray(image.convert("HSV"), dtype=np.float64)
        padded = np.pad(gray, 1, mode="edge")
        laplace = (
            -4 * gray
            + padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
        )
        saturation = hsv[..., 1] / 255.0
        leaf_share = float("nan")
        segmented_path = _resolve_path(row["segmented_path"]) if row.get("segmented_path") else None
        if segmented_path and segmented_path.is_file():
            with Image.open(segmented_path) as segmented:
                pixels = np.asarray(segmented.convert("RGB"), dtype=np.uint8)
            leaf_share = float(np.any(pixels != 0, axis=2).mean())
        return {
            "image_id": row["image_id"],
            "color_path": row["color_path"],
            "label": row["label"],
            "brightness": float(gray.mean()),
            "rms_contrast": float(gray.std()),
            "sharpness_laplacian_variance": float(laplace.var()),
            "mean_saturation": float(saturation.mean()),
            "leaf_pixel_share": leaf_share,
        }
    except Exception:
        return None


QUALITY_METRICS = (
    "brightness", "rms_contrast", "sharpness_laplacian_variance",
    "mean_saturation", "leaf_pixel_share",
)


def profile_image_quality(
    metadata: Sequence[dict], seed: int = SEED, review_size: int = 30, n_jobs: int = 1,
) -> Tuple[List[dict], List[dict], dict]:
    rows = [values for values in pmap(_quality_values, metadata, n_jobs=n_jobs) if values is not None]
    limits = {}
    for metric in QUALITY_METRICS:
        values = np.asarray([row[metric] for row in rows if math.isfinite(row[metric])], dtype=float)
        limits[metric] = (
            float(np.percentile(values, 1)), float(np.percentile(values, 99))
        ) if values.size else (float("nan"), float("nan"))
    flagged = []
    for row in rows:
        flags = []
        for metric, (lower, upper) in limits.items():
            value = row[metric]
            if math.isfinite(value) and (value < lower or value > upper):
                flags.append(metric)
        row["outlier_metrics"] = ";".join(flags)
        row["is_quality_outlier"] = bool(flags)
        if flags:
            flagged.append(row)

    rng = np.random.default_rng(seed)
    sample_count = min(review_size, len(flagged))
    positions = sorted(rng.choice(len(flagged), size=sample_count, replace=False).tolist()) if sample_count else []
    review = []
    for position in positions:
        row = dict(flagged[position])
        row.update({"review_status": "pending_manual_review", "review_category": "", "review_notes": ""})
        review.append(row)
    return rows, review, limits


def build_clean_index(metadata: Sequence[dict], integrity: Sequence[dict], duplicate_pairs: Sequence[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
    """Apply deterministic, auditable rules; perceptual candidates are never auto-dropped."""
    integrity_by_id = {row["image_id"]: row for row in integrity}
    remove_reason = {}
    duplicate_kept = {}
    for row in metadata:
        status = integrity_by_id[row["image_id"]]
        issues = set(filter(None, status["issues"].split(";")))
        if issues & {"unreadable_color", "wrong_color_dimensions", "non_rgb_color"}:
            remove_reason[row["image_id"]] = "invalid_color_image"
        elif any(issue in issues for issue in (
            "missing_grayscale", "ambiguous_grayscale", "unreadable_grayscale", "wrong_grayscale_dimensions",
            "missing_segmented", "ambiguous_segmented", "unreadable_segmented", "wrong_segmented_dimensions",
        )):
            remove_reason[row["image_id"]] = "missing_or_invalid_version_twin"

    exact_neighbors = defaultdict(set)
    for pair in duplicate_pairs:
        if pair["pair_type"] == "exact":
            left, right = pair["image_a_id"], pair["image_b_id"]
            exact_neighbors[left].add(right)
            exact_neighbors[right].add(left)

    by_id = {row["image_id"]: row for row in metadata}
    visited = set()
    exact_components = []
    for image_id in exact_neighbors:
        if image_id in visited:
            continue
        stack = [image_id]
        component = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(exact_neighbors[current] - component)
        visited.update(component)
        exact_components.append(sorted(component))

    for component in exact_components:
        labels = {by_id[image_id]["label"] for image_id in component}
        if len(labels) > 1:
            for image_id in component:
                remove_reason.setdefault(image_id, "exact_duplicate_label_conflict")
            continue
        eligible = [image_id for image_id in component if image_id not in remove_reason]
        if not eligible:
            continue
        keep_id = min(eligible)
        for image_id in component:
            if image_id != keep_id and image_id not in remove_reason:
                remove_reason[image_id] = "exact_duplicate_copy"
                duplicate_kept[image_id] = keep_id

    clean = []
    exclusions = []
    for row in metadata:
        reason = remove_reason.get(row["image_id"])
        if reason:
            exclusions.append({
                "image_id": row["image_id"],
                "label": row["label"],
                "removal_rule": reason,
                "duplicate_kept_image_id": duplicate_kept.get(row["image_id"], ""),
            })
        else:
            clean.append({**row, "cleaning_status": "kept"})

    rule_counts = defaultdict(int)
    for row in exclusions:
        rule_counts[row["removal_rule"]] += 1
    ordered_rules = (
        "invalid_color_image", "missing_or_invalid_version_twin",
        "exact_duplicate_label_conflict", "exact_duplicate_copy",
    )
    log = [{"rule": rule, "images_removed": rule_counts[rule]} for rule in ordered_rules]
    log.append({"rule": "perceptual_candidates_not_automatically_removed", "images_removed": 0})
    return clean, exclusions, log


def _plantdoc_mapping(mapping_path: Path) -> Dict[str, dict]:
    with Path(mapping_path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    result = {}
    for row in rows:
        source_class = row.get("plantdoc_class", "").strip()
        if not source_class:
            continue
        if source_class in result:
            raise ValueError(f"duplicate PlantDoc class mapping: {source_class}")
        candidate = row.get("candidate_target_label", "").strip()
        if candidate and candidate not in CLASSES:
            raise ValueError(f"unknown PlantVillage class in mapping: {candidate}")
        result[source_class] = row
    return result


def build_plantdoc_metadata(pd_root: Path, mapping_path: Path) -> Tuple[List[dict], List[dict]]:
    pd_root = Path(pd_root)
    if not pd_root.is_dir():
        raise FileNotFoundError(f"PlantDoc directory not found: {pd_root}")
    mappings = _plantdoc_mapping(mapping_path)
    original_names = {}
    commit_path = pd_root / "COMMIT"
    source_commit = commit_path.read_text(encoding="utf-8").strip() if commit_path.is_file() else ""
    original_names_path = pd_root / "original_names.csv"
    if original_names_path.is_file():
        with original_names_path.open(encoding="utf-8-sig", newline="") as source:
            original_names = {row["path"]: row.get("original_path", "") for row in csv.DictReader(source)}

    records, integrity = [], []
    images = sorted(
        (path for split in ("train", "test") for path in (pd_root / split).rglob("*") if _is_image(path)),
        key=lambda path: path.relative_to(pd_root).as_posix(),
    )
    for image_id, path in enumerate(images):
        relative = path.relative_to(pd_root).as_posix()
        split, plantdoc_class = PurePosixPath(relative).parts[:2]
        mapping = mappings.get(plantdoc_class, {})
        status = mapping.get("mapping_status", "unmapped_pending_greg").strip()
        candidate = mapping.get("candidate_target_label", "").strip()
        approved = status.lower() in {"approved", "greg_approved"}
        mapped_label = candidate if approved else ""
        width, height, channels, mode, error = _image_details(path)
        records.append({
            "image_id": image_id,
            "path": _display_path(path),
            "original_path": original_names.get(relative, ""),
            "source_commit": source_commit,
            "split": split,
            "plantdoc_class": plantdoc_class,
            "candidate_target_label": candidate,
            "plantvillage_label": mapped_label,
            "mapping_status": status,
            "is_shared_class": bool(mapped_label),
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": mode or "",
            "file_size": path.stat().st_size,
        })
        issues = []
        if error:
            issues.append("unreadable")
        elif mode in {"1", "L", "I", "F"}:
            issues.append("non_color_image")
        integrity.append({
            "image_id": image_id,
            "path": _display_path(path),
            "readable": error is None,
            "dimensions": f"{width}x{height}" if width is not None else "",
            "channels": channels,
            "issues": ";".join(issues),
        })
    return records, integrity


def _cell(value):
    """CSV value in the format of results/README.md: 6 significant digits, empty cell when missing."""
    if isinstance(value, float):
        return f"{value:.6g}" if math.isfinite(value) else ""
    return value


def _write_csv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([_cell(row.get(key, "")) for key in columns] for row in rows)


def _pairing_review(metadata: Sequence[dict], pv_root: Path) -> List[dict]:
    versions = ("grayscale", "segmented")
    paired = {version: set() for version in versions}
    ambiguous = {version: set() for version in versions}
    review = []
    for row in metadata:
        for version in versions:
            path = row[f"{version}_path"]
            status = row[f"{version}_match_status"]
            method = row[f"{version}_match_method"]
            candidates = row[f"{version}_match_candidates"]
            if path:
                paired[version].add(path)
            if candidates:
                ambiguous[version].update(json.loads(candidates))
            if status != "matched" or method != "exact_stem":
                review.append({
                    "image_id": row["image_id"], "color_path": row["color_path"], "label": row["label"],
                    "version": version, "match_status": status, "match_method": method,
                    "version_path": path, "candidate_paths": candidates,
                })

    for version in versions:
        version_root = Path(pv_root) / "raw" / version
        for path in sorted(path for path in version_root.rglob("*") if _is_image(path)):
            display_path = _display_path(path)
            if display_path not in paired[version]:
                review.append({
                    "image_id": "", "color_path": "", "label": path.relative_to(version_root).parts[0],
                    "version": version,
                    "match_status": "ambiguous_candidate" if display_path in ambiguous[version] else "unpaired_version_file",
                    "match_method": "", "version_path": display_path, "candidate_paths": "",
                })
    return review


def _count_comparison(metadata: Sequence[dict]) -> List[dict]:
    return [{
        "reference": name,
        "published_count": published,
        "observed_color_files": len(metadata),
        "difference_observed_minus_published": len(metadata) - published,
        "source": source,
        "interpretation": "Count difference recorded; cause must be checked against the exact source/version, not inferred from counts alone.",
    } for name, published, source in PUBLISHED_COUNTS]


def _write_figures(
    metadata: Sequence[dict], duplicate_pairs: Sequence[dict], quality: Sequence[dict], figures_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    candidates = [row for row in duplicate_pairs if row["pair_type"] == "perceptual_candidate"][:8]
    if not candidates:
        candidates = [row for row in duplicate_pairs if row["pair_type"] == "exact"][:8]
    if candidates:
        fig, axes = plt.subplots(len(candidates), 2, figsize=(7, max(2, 2 * len(candidates))))
        if len(candidates) == 1:
            axes = np.asarray([axes])
        for axis_row, pair in zip(axes, candidates):
            for axis, key in zip(axis_row, ("image_a_id", "image_b_id")):
                try:
                    with Image.open(_resolve_path(metadata[pair[key]]["color_path"])) as image:
                        axis.imshow(image.convert("RGB"))
                except Exception:
                    axis.text(0.5, 0.5, "unreadable", ha="center", va="center")
                axis.axis("off")
            axis_row[0].set_title(f"{pair['label_a']} | p={pair['phash_hamming']}, d={pair['dhash_hamming']}")
        fig.tight_layout()
        fig.savefig(figures_dir / "fig11_duplicates.png", dpi=150)
        plt.close(fig)
    else:
        fig, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "No exact duplicates or perceptual candidates found", ha="center", va="center")
        axis.axis("off")
        fig.savefig(figures_dir / "fig11_duplicates.png", dpi=150)
        plt.close(fig)

    if quality:
        fig, axes = plt.subplots(1, len(QUALITY_METRICS), figsize=(16, 3.5))
        for axis, metric in zip(axes, QUALITY_METRICS):
            values = [row[metric] for row in quality if math.isfinite(row[metric])]
            if values:
                axis.hist(values, bins=30)
            axis.set_title(metric.replace("_", "\n"), fontsize=8)
            axis.tick_params(axis="both", labelsize=7)
        fig.suptitle("PlantVillage image quality; 1st/99th percentile cases flagged for review")
        fig.tight_layout()
        fig.savefig(figures_dir / "fig13_quality.png", dpi=150)
        plt.close(fig)
    else:
        fig, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "No readable color images available for quality profiling", ha="center", va="center")
        axis.axis("off")
        fig.savefig(figures_dir / "fig13_quality.png", dpi=150)
        plt.close(fig)


def run_audit(
    pv_root: Path = PV_ROOT, pd_root: Path = PD_ROOT,
    mapping_path: Path = ROOT / "configs" / "plantdoc_mapping.csv",
    data_dir: Path = DATA, results_dir: Path = RESULTS, figures_dir: Path = FIGURES,
    phash_threshold: int = 8, dhash_threshold: int = 8,
    calibration_size: int = 50, quality_review_size: int = 30,
    seed: int = SEED, n_jobs: int = 1,
) -> Dict[str, Path]:
    metadata = build_plantvillage_metadata(pv_root, n_jobs)
    integrity = check_plantvillage_integrity(metadata, n_jobs)
    duplicate_pairs, review_sample = find_duplicate_pairs(
        metadata, phash_threshold, dhash_threshold, review_size=calibration_size, seed=seed, n_jobs=n_jobs,
    )
    quality, quality_review, quality_limits = profile_image_quality(metadata, seed, quality_review_size, n_jobs)
    clean_index, exclusions, cleaning_log = build_clean_index(metadata, integrity, duplicate_pairs)
    limits = [{"metric": metric, "percentile_01": low, "percentile_99": high}
              for metric, (low, high) in quality_limits.items()]
    outputs = {
        "metadata": (data_dir / "metadata.csv", metadata, METADATA_COLUMNS),
        "clean_index": (data_dir / "clean_index.csv", clean_index, CLEAN_INDEX_COLUMNS),
        "integrity": (results_dir / "wp1_integrity.csv", integrity, INTEGRITY_COLUMNS),
        "pairing_review": (results_dir / "wp1_pairing_review.csv", _pairing_review(metadata, pv_root), PAIRING_REVIEW_COLUMNS),
        "duplicates": (results_dir / "wp1_duplicates.csv", duplicate_pairs, DUPLICATE_COLUMNS),
        "duplicate_review": (results_dir / "wp1_duplicate_review_sample.csv", review_sample, DUPLICATE_REVIEW_COLUMNS),
        "quality": (results_dir / "wp1_quality.csv", quality, QUALITY_COLUMNS),
        "quality_limits": (results_dir / "wp1_quality_limits.csv", limits, ("metric", "percentile_01", "percentile_99")),
        "quality_review": (results_dir / "wp1_quality_review.csv", quality_review, QUALITY_REVIEW_COLUMNS),
        "cleaning_log": (results_dir / "wp1_cleaning_log.csv", cleaning_log, ("rule", "images_removed")),
        "cleaning_exclusions": (results_dir / "wp1_cleaning_exclusions.csv", exclusions, CLEANING_EXCLUSION_COLUMNS),
        "count_comparison": (results_dir / "wp1_count_comparison.csv", _count_comparison(metadata), COUNT_COMPARISON_COLUMNS),
    }
    if Path(pd_root).is_dir():
        plantdoc, plantdoc_integrity = build_plantdoc_metadata(pd_root, mapping_path)
        outputs["plantdoc_metadata"] = (data_dir / "plantdoc_metadata.csv", plantdoc, PLANTDOC_COLUMNS)
        outputs["plantdoc_integrity"] = (
            results_dir / "wp1_plantdoc_integrity.csv", plantdoc_integrity, PLANTDOC_INTEGRITY_COLUMNS)
    else:
        print(f"PlantDoc not found; skipped T1.7: {pd_root}")
    for path, rows, columns in outputs.values():
        _write_csv(path, rows, columns)
    _write_figures(metadata, duplicate_pairs, quality, figures_dir)

    print(
        f"PlantVillage inventory: {len(metadata)}; clean: {len(clean_index)}; perceptual candidates: "
        f"{sum(row['pair_type'] == 'perceptual_candidate' for row in duplicate_pairs)}; "
        f"pairs to review: {len(review_sample)}; quality reviews: {len(quality_review)}"
    )
    print("The hash thresholds are provisional. Next step: python -m src.wp1_split (T1.4, T1.6).")
    return {name: path for name, (path, _, _) in outputs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create WP1 PlantVillage and PlantDoc audit outputs.")
    parser.add_argument("--phash-threshold", type=int, default=8, help="provisional 64-bit pHash Hamming threshold")
    parser.add_argument("--dhash-threshold", type=int, default=8, help="provisional 64-bit dHash Hamming threshold")
    parser.add_argument("--calibration-size", type=int, default=50, help="candidate pairs to prepare for manual review")
    parser.add_argument("--quality-review-size", type=int, default=30, help="quality outliers to prepare for manual review")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel processes that read the images")
    args = parser.parse_args()
    if args.calibration_size < 0 or args.quality_review_size < 0:
        parser.error("review sizes must be non-negative")
    for name, path in run_audit(
        phash_threshold=args.phash_threshold,
        dhash_threshold=args.dhash_threshold,
        calibration_size=args.calibration_size,
        quality_review_size=args.quality_review_size,
        seed=args.seed,
        n_jobs=args.n_jobs,
    ).items():
        print(name, path)


if __name__ == "__main__":
    # Worker processes cannot find the functions of __main__: run the copy that they can import.
    from src.wp1_audit import main as importable_main

    importable_main()
