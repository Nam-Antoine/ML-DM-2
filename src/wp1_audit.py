"""Build the WP1 data audit from the official PlantVillage manifests.

Run with ``python -m src.wp1_audit`` after downloading the datasets. Near-duplicate
results and quality outliers are review candidates, not automatic label corrections.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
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
    PV_HF,
    PV_ROOT,
    RESULTS,
    ROOT,
    SEED,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_SIZE = (256, 256)
PUBLISHED_COUNTS = (
    ("project_huggingface", 54305, "Hugging Face split lists; README §2.1"),
    ("original_paper", 54306, "Hughes & Salathé (2015), as cited in README §2.1"),
    ("tensorflow_datasets", 54303, "TensorFlow Datasets plant_village, as cited in README §2.1"),
)
METADATA_COLUMNS = (
    "image_id", "color_path", "grayscale_path", "segmented_path", "label", "crop", "disease",
    "is_healthy", "leaf_id", "leaf_id_source", "leaf_id_candidates", "leaf_split_conflict", "split", "color_split",
    "grayscale_split", "segmented_split", "split_manifest_mismatch", "grayscale_match_status",
    "grayscale_match_method", "grayscale_match_candidates", "segmented_match_status",
    "segmented_match_method", "segmented_match_candidates", "width", "height", "channels",
    "color_mode", "file_size",
)
INTEGRITY_COLUMNS = (
    "image_id", "color_readable", "color_dimensions_ok", "color_rgb", "color_mode",
    "grayscale_match_status", "grayscale_exists", "grayscale_readable", "grayscale_dimensions_ok",
    "segmented_match_status", "segmented_exists", "segmented_readable", "segmented_dimensions_ok",
    "color_split", "grayscale_split", "segmented_split", "split_manifest_mismatch",
    "leaf_split_conflict", "issues",
)
DUPLICATE_COLUMNS = (
    "image_a_id", "image_b_id", "image_a_path", "image_b_path", "label_a", "label_b",
    "split_a", "split_b", "leaf_id_a", "leaf_id_b", "pair_type", "phash_hamming",
    "dhash_hamming", "pair_groups", "same_class_same_leaf", "same_class_different_leaf",
    "label_conflict", "train_test_leakage", "shared_official_leaf",
)
LEAF_GROUP_COLUMNS = (
    "label", "leaf_id", "leaf_id_source", "leaf_id_sources", "image_count", "train_count", "test_count",
    "split_values", "is_multi_image_leaf", "leaf_split_conflict",
)
LEAF_SUMMARY_COLUMNS = (
    "label", "official_leaf_groups", "official_images", "multi_image_leaf_groups",
    "images_in_multi_image_leaf_groups", "share_images_in_multi_image_leaf_groups",
    "filename_fallback_images", "near_duplicate_candidate_pairs", "near_pairs_sharing_official_leaf",
    "share_near_pairs_sharing_official_leaf",
)
QUALITY_COLUMNS = (
    "image_id", "color_path", "label", "split", "brightness", "rms_contrast",
    "sharpness_laplacian_variance", "mean_saturation", "leaf_pixel_share", "outlier_metrics",
    "is_quality_outlier",
)
PLANTDOC_COLUMNS = (
    "image_id", "path", "original_path", "source_commit", "split", "plantdoc_class", "candidate_target_label",
    "plantvillage_label", "mapping_status", "is_shared_class", "width", "height", "channels",
    "color_mode", "file_size",
)
CLEAN_INDEX_COLUMNS = METADATA_COLUMNS + ("cleaning_status",)
SUBSET_COLUMNS = CLEAN_INDEX_COLUMNS + ("subset_seed", "subset_max_per_class")
DUPLICATE_REVIEW_COLUMNS = DUPLICATE_COLUMNS + (
    "review_status", "reviewer", "review_notes", "phash_threshold_used", "dhash_threshold_used",
)
QUALITY_REVIEW_COLUMNS = QUALITY_COLUMNS + ("review_status", "review_category", "review_notes")
CLEANING_EXCLUSION_COLUMNS = (
    "image_id", "label", "split", "removal_rule", "duplicate_kept_image_id",
)
COUNT_COMPARISON_COLUMNS = (
    "reference", "published_count", "inventory_rows_including_missing_manifest_paths",
    "observed_color_files", "official_manifest_count", "official_train_manifest_count",
    "official_test_manifest_count", "unlisted_color_files", "missing_official_color_files",
    "difference_observed_minus_published", "difference_manifest_minus_published", "source",
    "interpretation",
)
PLANTDOC_INTEGRITY_COLUMNS = ("image_id", "path", "readable", "dimensions", "channels", "issues")
PAIRING_REVIEW_COLUMNS = (
    "image_id", "color_path", "label", "version", "match_status", "match_method",
    "version_path", "candidate_paths",
)
SPLIT_ISSUE_COLUMNS = (
    "image_id", "color_path", "label", "leaf_id", "leaf_id_source", "leaf_id_candidates", "split", "color_split",
    "grayscale_split", "segmented_split", "split_manifest_mismatch", "leaf_split_conflict", "issues",
)
UUID_PREFIX = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}___", re.IGNORECASE)
COPY_SUFFIX = re.compile(r"(?:\s+copy(?:\s*\d+)?|(?<=[0-9_])copy(?:\s*\d+)?)$", re.IGNORECASE)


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


def _manifest_relative_path(value: str, version: str) -> str:
    path = PurePosixPath(value.strip().replace("\\", "/"))
    if len(path.parts) < 4 or path.parts[:2] != ("raw", version):
        raise ValueError(f"unexpected {version} path in split manifest: {value!r}")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe path in split manifest: {value!r}")
    return PurePosixPath(*path.parts[2:]).as_posix()


def _read_split_manifest(hf_root: Path) -> Tuple[Dict[str, str], Dict[str, Dict[str, set]]]:
    """Read all six official split lists and return color assignments and version sets."""
    version_splits: Dict[str, Dict[str, set]] = {}
    for version in ("color", "grayscale", "segmented"):
        version_splits[version] = {}
        for split in ("train", "test"):
            path = hf_root / "splits" / f"{version}_{split}.txt"
            if not path.is_file():
                raise FileNotFoundError(f"missing official split list: {path}")
            with path.open(encoding="utf-8") as source:
                values = {
                    _manifest_relative_path(line, version)
                    for line in source
                    if line.strip()
                }
            version_splits[version][split] = values

    color_split: Dict[str, str] = {}
    for split, paths in version_splits["color"].items():
        for relative in paths:
            if relative in color_split:
                raise ValueError(f"color image occurs in multiple official splits: {relative}")
            color_split[relative] = split
    return color_split, version_splits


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


def _version_split(relative: Optional[str], splits: Dict[str, set]) -> str:
    if relative is None:
        return "unavailable"
    memberships = [split for split in ("train", "test") if relative in splits[split]]
    if len(memberships) == 1:
        return memberships[0]
    return "ambiguous" if memberships else "unlisted"


def _leaf_identifier(filename: str, class_name: str, leaf_map: dict) -> Tuple[str, str, List[str]]:
    """Compare exact and copy-normalized leaf-map entries without guessing conflicts."""
    image_identifier = os.path.splitext(filename.replace("_final_masked", ""))[0]
    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]
    direct_key = image_identifier.lower().strip()
    base_key = COPY_SUFFIX.sub("", direct_key).strip()
    direct_suggestions = {str(value) for value in leaf_map.get(direct_key, [])}
    base_suggestions = {str(value) for value in leaf_map.get(base_key, [])} if base_key != direct_key else set()
    direct_matches = {value for value in direct_suggestions if value.split(":::", 1)[0] == class_name}
    base_matches = {value for value in base_suggestions if value.split(":::", 1)[0] == class_name}
    matches = direct_matches | base_matches
    candidates = sorted(direct_suggestions | base_suggestions)
    if len(matches) > 1:
        return f"fallback_{base_key}", "leaf_map_ambiguous", candidates
    if direct_suggestions and not direct_matches:
        return f"fallback_{base_key}", "leaf_map_class_mismatch", candidates
    if matches:
        source = "official_leaf_map" if direct_matches else "leaf_map_copy_fallback"
        return matches.pop(), source, []
    if candidates:
        return f"fallback_{base_key}", "leaf_map_class_mismatch", candidates
    return f"fallback_{base_key}", "filename_fallback", []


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


def build_plantvillage_metadata(pv_root: Path, hf_root: Path) -> List[dict]:
    """Inventory each color image and attach the official split and leaf metadata."""
    pv_root = Path(pv_root)
    raw_root = pv_root / "raw"
    color_root = raw_root / "color"
    if not color_root.is_dir():
        raise FileNotFoundError(f"PlantVillage color images not found: {color_root}")

    color_splits, version_splits = _read_split_manifest(Path(hf_root))
    leaf_map_path = Path(hf_root) / "leaf_grouping" / "leaf-map.json"
    if not leaf_map_path.is_file():
        raise FileNotFoundError(f"missing official leaf map: {leaf_map_path}")
    with leaf_map_path.open(encoding="utf-8") as source:
        leaf_map = json.load(source)

    actual_paths = {
        path.relative_to(color_root).as_posix(): path
        for path in color_root.rglob("*")
        if _is_image(path)
    }
    all_relatives = sorted(set(actual_paths) | set(color_splits))
    color_indexes = _version_path_indexes(all_relatives, "color")
    version_indexes = {}
    for version in ("grayscale", "segmented"):
        version_root = raw_root / version
        relatives = [
            path.relative_to(version_root).as_posix()
            for path in version_root.rglob("*")
            if _is_image(path)
        ]
        version_indexes[version] = _version_path_indexes(relatives, version)

    records = []
    for relative in all_relatives:
        color_path = actual_paths.get(relative, color_root / Path(relative))
        relative_parts = PurePosixPath(relative).parts
        if not relative_parts:
            continue
        label = relative_parts[0]
        if "___" in label:
            crop, disease = label.split("___", 1)
        else:
            crop, disease = label, "unknown"
        leaf_id, leaf_source, leaf_candidates = _leaf_identifier(color_path.name, label, leaf_map)
        width, height, channels, color_mode, _ = _image_details(color_path)
        image_id = hashlib.sha256(f"plantvillage\0{relative}".encode("utf-8")).hexdigest()[:20]
        color_split = color_splits.get(relative, "unlisted")
        version_fields = {}
        for version in ("grayscale", "segmented"):
            version_root = raw_root / version
            matched, status, method, candidates = _match_version(relative, color_indexes, version_indexes[version])
            version_fields[f"{version}_path"] = _display_path(version_root / matched) if matched else ""
            version_fields[f"{version}_match_status"] = status
            version_fields[f"{version}_match_method"] = method
            version_fields[f"{version}_match_candidates"] = (
                json.dumps([_display_path(version_root / candidate) for candidate in candidates], ensure_ascii=False)
                if candidates else ""
            )
            version_fields[f"{version}_split"] = _version_split(matched, version_splits[version])
        split_manifest_mismatch = color_split in {"train", "test"} and any(
            version_fields[f"{version}_split"] in {"train", "test"}
            and version_fields[f"{version}_split"] != color_split
            for version in ("grayscale", "segmented")
        )
        records.append({
            "image_id": image_id,
            "color_path": _display_path(color_path),
            **version_fields,
            "label": label,
            "crop": crop,
            "disease": disease,
            "is_healthy": disease.lower() == "healthy",
            "leaf_id": leaf_id,
            "leaf_id_source": leaf_source,
            "leaf_id_candidates": json.dumps(leaf_candidates, ensure_ascii=False) if leaf_candidates else "",
            "split": color_split,
            "color_split": color_split,
            "split_manifest_mismatch": split_manifest_mismatch,
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": color_mode,
            "file_size": color_path.stat().st_size if color_path.is_file() else None,
        })

    leaf_splits = defaultdict(set)
    for row in records:
        if row["split"] in {"train", "test"}:
            leaf_splits[row["leaf_id"]].add(row["split"])
    for row in records:
        row["leaf_split_conflict"] = leaf_splits[row["leaf_id"]] == {"train", "test"}
    return records


def check_plantvillage_integrity(metadata: Sequence[dict]) -> List[dict]:
    results = []
    for row in metadata:
        issues = []
        color_path = _resolve_path(row["color_path"])
        width, height, channels, mode, error = _image_details(color_path)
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
            path_value = row.get(f"{version}_path", "")
            match_status = row.get(f"{version}_match_status", "matched" if path_value else "missing")
            path = _resolve_path(path_value) if path_value else None
            exists = path is not None and path.is_file()
            version_width, version_height, _, _, version_error = _image_details(path) if exists else (None, None, None, None, "missing")
            readable = exists and version_error is None
            size_ok = readable and (version_width, version_height) == EXPECTED_SIZE
            if match_status == "ambiguous":
                issues.append(f"ambiguous_{version}")
            elif not exists:
                issues.append(f"missing_{version}")
            elif not readable:
                issues.append(f"unreadable_{version}")
            elif not size_ok:
                issues.append(f"wrong_{version}_dimensions")
            version_info[version] = (match_status, exists, readable, size_ok)
            version_split = row.get(f"{version}_split")
            if version_split in {"unlisted", "ambiguous"}:
                issues.append(f"{version_split}_{version}_split")

        if row.get("split") == "unlisted":
            issues.append("not_in_official_split")
        if row.get("split_manifest_mismatch"):
            issues.append("version_split_manifest_mismatch")
        if row.get("leaf_id_source") in {"leaf_map_class_mismatch", "leaf_map_ambiguous"}:
            issues.append(row["leaf_id_source"])
        if row.get("leaf_split_conflict"):
            issues.append(
                "official_leaf_group_train_test_leakage" if row.get("leaf_id_source") == "official_leaf_map"
                else "potential_leaf_group_train_test_leakage"
            )
        results.append({
            "image_id": row["image_id"],
            "color_readable": color_readable,
            "color_dimensions_ok": color_size_ok,
            "color_rgb": color_rgb,
            "color_mode": mode or "",
            "grayscale_match_status": version_info["grayscale"][0],
            "grayscale_exists": version_info["grayscale"][1],
            "grayscale_readable": version_info["grayscale"][2],
            "grayscale_dimensions_ok": version_info["grayscale"][3],
            "segmented_match_status": version_info["segmented"][0],
            "segmented_exists": version_info["segmented"][1],
            "segmented_readable": version_info["segmented"][2],
            "segmented_dimensions_ok": version_info["segmented"][3],
            "color_split": row.get("color_split", row.get("split", "")),
            "grayscale_split": row.get("grayscale_split", ""),
            "segmented_split": row.get("segmented_split", ""),
            "split_manifest_mismatch": bool(row.get("split_manifest_mismatch")),
            "leaf_split_conflict": bool(row.get("leaf_split_conflict")),
            "issues": ";".join(issues),
        })
    return results


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hamming(left: int, right: int) -> int:
    return bin(left ^ right).count("1")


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


class _BKTree:
    """Small Hamming-distance index to avoid comparing all image pairs quadratically."""

    def __init__(self) -> None:
        self.root = None

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = [value, [index], {}]
            return
        node = self.root
        while True:
            distance = _hamming(value, node[0])
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [index], {}]
                return
            node = node[2][distance]

    def query(self, value: int, radius: int) -> List[int]:
        if self.root is None:
            return []
        matches = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = _hamming(value, node[0])
            if distance <= radius:
                matches.extend(node[1])
            lower, upper = distance - radius, distance + radius
            pending.extend(child for edge, child in node[2].items() if lower <= edge <= upper)
        return matches


def _pair_row(left: dict, right: dict, pair_type: str, phash_distance: Optional[int], dhash_distance: Optional[int]) -> dict:
    same_class = left["label"] == right["label"]
    official_leaves = (
        left.get("leaf_id_source") == "official_leaf_map"
        and right.get("leaf_id_source") == "official_leaf_map"
    )
    same_leaf = same_class and official_leaves and left.get("leaf_id") == right.get("leaf_id")
    different_leaf = same_class and official_leaves and left.get("leaf_id") != right.get("leaf_id")
    groups = []
    if not same_class:
        groups.append("different_class_label_conflict")
    elif same_leaf:
        groups.append("same_class_same_leaf")
    elif different_leaf:
        groups.append("same_class_different_leaf")
    else:
        groups.append("same_class_leaf_unverified")
    split_leakage = {left.get("split"), right.get("split")} == {"train", "test"}
    if split_leakage:
        groups.append("different_split_train_test_leakage")
    return {
        "image_a_id": left["image_id"],
        "image_b_id": right["image_id"],
        "image_a_path": left["color_path"],
        "image_b_path": right["color_path"],
        "label_a": left["label"],
        "label_b": right["label"],
        "split_a": left.get("split", ""),
        "split_b": right.get("split", ""),
        "leaf_id_a": left.get("leaf_id", ""),
        "leaf_id_b": right.get("leaf_id", ""),
        "pair_type": pair_type,
        "phash_hamming": phash_distance,
        "dhash_hamming": dhash_distance,
        "pair_groups": ";".join(groups),
        "same_class_same_leaf": same_leaf,
        "same_class_different_leaf": different_leaf,
        "label_conflict": not same_class,
        "train_test_leakage": split_leakage,
        "shared_official_leaf": same_leaf,
    }


def find_duplicate_pairs(
    metadata: Sequence[dict], phash_threshold: int = 8, dhash_threshold: int = 8,
    review_margin: int = 4,
) -> Tuple[List[dict], List[dict]]:
    """Return exact/perceptual candidates plus boundary pairs for human threshold calibration."""
    if not 0 <= phash_threshold <= 64 or not 0 <= dhash_threshold <= 64:
        raise ValueError("64-bit hash thresholds must be between 0 and 64")
    if review_margin < 0:
        raise ValueError("review_margin must be non-negative")
    records = list(metadata)
    md5_groups = defaultdict(list)
    hashes = {}
    for index, row in enumerate(records):
        path = _resolve_path(row["color_path"])
        if not path.is_file():
            continue
        md5_groups[_md5(path)].append(index)
        try:
            hashes[index] = _image_hashes(path)
        except Exception:
            continue

    pair_distances = {}
    for group in md5_groups.values():
        for left, right in combinations(group, 2):
            p_dist, d_dist = (None, None)
            if left in hashes and right in hashes:
                p_dist = _hamming(hashes[left][0], hashes[right][0])
                d_dist = _hamming(hashes[left][1], hashes[right][1])
            pair_distances[(min(left, right), max(left, right))] = (p_dist, d_dist, True)

    query_radius = max(phash_threshold, dhash_threshold) + review_margin
    for hash_position in (0, 1):
        tree = _BKTree()
        for index in sorted(hashes):
            value = hashes[index][hash_position]
            for other in tree.query(value, query_radius):
                key = (min(index, other), max(index, other))
                p_dist = _hamming(hashes[index][0], hashes[other][0])
                d_dist = _hamming(hashes[index][1], hashes[other][1])
                exact = pair_distances.get(key, (None, None, False))[2]
                pair_distances[key] = (p_dist, d_dist, exact)
            tree.add(value, index)

    duplicate_rows = []
    review_rows = []
    for (left, right), (p_dist, d_dist, exact) in sorted(pair_distances.items()):
        if not exact and (p_dist is None or d_dist is None):
            continue
        pair = _pair_row(
            records[left], records[right],
            "exact" if exact else "perceptual_candidate",
            p_dist, d_dist,
        )
        if exact or (p_dist <= phash_threshold or d_dist <= dhash_threshold):
            duplicate_rows.append(pair)
        if not exact and p_dist is not None and d_dist is not None:
            if p_dist <= phash_threshold + review_margin or d_dist <= dhash_threshold + review_margin:
                review_rows.append(pair)
    review_rows.sort(key=lambda row: (
        min(row["phash_hamming"], row["dhash_hamming"]),
        row["image_a_id"], row["image_b_id"],
    ))
    return duplicate_rows, review_rows


def make_leaf_group_rows(metadata: Sequence[dict]) -> List[dict]:
    groups = defaultdict(list)
    for row in metadata:
        groups[(row["label"], row["leaf_id"])].append(row)
    results = []
    for (label, leaf_id), images in sorted(groups.items()):
        splits = sorted({row.get("split", "") for row in images})
        sources = sorted({row.get("leaf_id_source", "") for row in images})
        results.append({
            "label": label,
            "leaf_id": leaf_id,
            "leaf_id_source": sources[0] if len(sources) == 1 else "mixed_sources",
            "leaf_id_sources": ";".join(sources),
            "image_count": len(images),
            "train_count": sum(row.get("split") == "train" for row in images),
            "test_count": sum(row.get("split") == "test" for row in images),
            "split_values": ";".join(splits),
            "is_multi_image_leaf": len(images) > 1,
            "leaf_split_conflict": any(row.get("leaf_split_conflict", False) for row in images),
        })
    return results


def make_leaf_summary(leaf_groups: Sequence[dict], duplicate_pairs: Sequence[dict]) -> List[dict]:
    near_pairs = [row for row in duplicate_pairs if row["pair_type"] == "perceptual_candidate"]
    labels = sorted({row["label"] for row in leaf_groups})
    summary = []
    for label in labels + ["__ALL__"]:
        groups = [row for row in leaf_groups if label == "__ALL__" or row["label"] == label]
        official = [row for row in groups if row["leaf_id_source"] == "official_leaf_map"]
        class_pairs = [
            row for row in near_pairs
            if label == "__ALL__" or (row["label_a"] == label and row["label_b"] == label)
        ]
        official_images = sum(row["image_count"] for row in official)
        multi_image_count = sum(row["image_count"] for row in official if row["is_multi_image_leaf"])
        shared_leaf_pairs = sum(row["shared_official_leaf"] for row in class_pairs)
        summary.append({
            "label": label,
            "official_leaf_groups": len(official),
            "official_images": official_images,
            "multi_image_leaf_groups": sum(row["is_multi_image_leaf"] for row in official),
            "images_in_multi_image_leaf_groups": multi_image_count,
            "share_images_in_multi_image_leaf_groups": multi_image_count / official_images if official_images else float("nan"),
            "filename_fallback_images": sum(row["image_count"] for row in groups if row["leaf_id_source"] != "official_leaf_map"),
            "near_duplicate_candidate_pairs": len(class_pairs),
            "near_pairs_sharing_official_leaf": shared_leaf_pairs,
            "share_near_pairs_sharing_official_leaf": shared_leaf_pairs / len(class_pairs) if class_pairs else float("nan"),
        })
    return summary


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
            "split": row.get("split", ""),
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


def profile_image_quality(metadata: Sequence[dict], seed: int = SEED, review_size: int = 30) -> Tuple[List[dict], List[dict], dict]:
    rows = [values for row in metadata if (values := _quality_values(row)) is not None]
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
        if row.get("split") == "unlisted":
            remove_reason[row["image_id"]] = "not_in_official_split"
        elif issues & {"unreadable_color", "wrong_color_dimensions", "non_rgb_color"}:
            remove_reason[row["image_id"]] = "invalid_color_image"
        elif any(issue in issues for issue in (
            "missing_grayscale", "ambiguous_grayscale", "unreadable_grayscale", "wrong_grayscale_dimensions",
            "missing_segmented", "ambiguous_segmented", "unreadable_segmented", "wrong_segmented_dimensions",
        )):
            remove_reason[row["image_id"]] = "missing_or_invalid_version_twin"
        elif issues & {"unlisted_grayscale_split", "ambiguous_grayscale_split", "unlisted_segmented_split", "ambiguous_segmented_split"}:
            remove_reason[row["image_id"]] = "missing_or_ambiguous_version_split"
        elif row.get("leaf_id_source") == "leaf_map_ambiguous":
            remove_reason[row["image_id"]] = "ambiguous_leaf_identity"
        elif row.get("leaf_split_conflict"):
            remove_reason[row["image_id"]] = "leaf_group_train_test_leakage"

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
        eligible.sort(key=lambda image_id: (
            by_id[image_id].get("split") != "train", image_id,
        ))
        keep_id = eligible[0]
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
                "split": row.get("split", ""),
                "removal_rule": reason,
                "duplicate_kept_image_id": duplicate_kept.get(row["image_id"], ""),
            })
        else:
            clean.append({**row, "cleaning_status": "kept"})

    rule_counts = defaultdict(int)
    for row in exclusions:
        rule_counts[row["removal_rule"]] += 1
    ordered_rules = (
        "not_in_official_split", "invalid_color_image", "missing_or_invalid_version_twin",
        "missing_or_ambiguous_version_split", "ambiguous_leaf_identity", "leaf_group_train_test_leakage",
        "exact_duplicate_label_conflict", "exact_duplicate_copy",
    )
    log = [{"rule": rule, "images_removed": rule_counts[rule]} for rule in ordered_rules]
    log.append({"rule": "perceptual_candidates_not_automatically_removed", "images_removed": 0})
    return clean, exclusions, log


def make_training_subset(clean_index: Sequence[dict], max_per_class: int = 300, seed: int = SEED) -> List[dict]:
    if max_per_class < 1:
        raise ValueError("max_per_class must be positive")
    grouped = defaultdict(list)
    for row in clean_index:
        if row.get("split") == "train":
            grouped[row["label"]].append(row)
    rng = np.random.default_rng(seed)
    subset = []
    for label in sorted(grouped):
        rows = sorted(grouped[label], key=lambda row: row["image_id"])
        count = min(max_per_class, len(rows))
        selected = sorted(rng.choice(len(rows), size=count, replace=False).tolist())
        subset.extend({**rows[index], "subset_seed": seed, "subset_max_per_class": max_per_class} for index in selected)
    return subset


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
    for split in ("train", "test"):
        split_root = pd_root / split
        if not split_root.is_dir():
            continue
        for path in sorted((path for path in split_root.rglob("*") if _is_image(path)), key=lambda item: item.as_posix().lower()):
            relative = path.relative_to(pd_root).as_posix()
            parts = path.relative_to(split_root).parts
            plantdoc_class = parts[0] if parts else "unknown"
            mapping = mappings.get(plantdoc_class, {})
            status = mapping.get("mapping_status", "unmapped_pending_greg").strip()
            candidate = mapping.get("candidate_target_label", "").strip()
            approved = status.lower() in {"approved", "greg_approved"}
            mapped_label = candidate if approved else ""
            width, height, channels, mode, error = _image_details(path)
            image_id = hashlib.sha256(f"plantdoc\0{relative}".encode("utf-8")).hexdigest()[:20]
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


def _write_csv(path: Path, rows: Sequence[dict], columns: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row if not key.startswith("_")))
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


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


def _split_issues(metadata: Sequence[dict]) -> List[dict]:
    results = []
    for row in metadata:
        issues = []
        for version in ("color", "grayscale", "segmented"):
            split = row[f"{version}_split"]
            if split not in {"train", "test"}:
                issues.append(f"{version}_split_{split}")
        if row["split_manifest_mismatch"]:
            issues.append("version_split_manifest_mismatch")
        if row["leaf_id_source"] in {"leaf_map_class_mismatch", "leaf_map_ambiguous"}:
            issues.append(row["leaf_id_source"])
        if row["leaf_split_conflict"]:
            issues.append(
                "official_leaf_group_train_test_leakage" if row["leaf_id_source"] == "official_leaf_map"
                else "potential_leaf_group_train_test_leakage"
            )
        if issues:
            results.append({**{column: row[column] for column in SPLIT_ISSUE_COLUMNS if column != "issues"},
                            "issues": ";".join(issues)})
    return results


def _count_comparison(metadata: Sequence[dict]) -> List[dict]:
    manifest_counts = defaultdict(int)
    observed_counts = defaultdict(int)
    for row in metadata:
        split = row.get("split", "unlisted")
        manifest_counts[split] += 1
        if row.get("file_size") is not None:
            observed_counts[split] += 1
    observed_total = sum(observed_counts.values())
    manifest_total = manifest_counts["train"] + manifest_counts["test"]
    output = []
    for name, published, source in PUBLISHED_COUNTS:
        output.append({
            "reference": name,
            "published_count": published,
            "inventory_rows_including_missing_manifest_paths": len(metadata),
            "observed_color_files": observed_total,
            "official_manifest_count": manifest_total,
            "official_train_manifest_count": manifest_counts["train"],
            "official_test_manifest_count": manifest_counts["test"],
            "unlisted_color_files": observed_counts["unlisted"],
            "missing_official_color_files": manifest_total - observed_counts["train"] - observed_counts["test"],
            "difference_observed_minus_published": observed_total - published,
            "difference_manifest_minus_published": manifest_total - published,
            "source": source,
            "interpretation": "Count difference recorded; cause must be checked against the exact source/version, not inferred from counts alone.",
        })
    return output


def _write_figures(
    duplicate_pairs: Sequence[dict], leaf_groups: Sequence[dict], quality: Sequence[dict],
    figures_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    figures_dir.mkdir(parents=True, exist_ok=True)
    candidates = [row for row in duplicate_pairs if row["pair_type"] == "perceptual_candidate"][:8]
    if not candidates:
        candidates = [row for row in duplicate_pairs if row["pair_type"] == "exact"][:8]
    if candidates:
        fig, axes = plt.subplots(len(candidates), 2, figsize=(7, max(2, 2 * len(candidates))))
        if len(candidates) == 1:
            axes = np.asarray([axes])
        for axis_row, pair in zip(axes, candidates):
            for axis, key in zip(axis_row, ("image_a_path", "image_b_path")):
                try:
                    with Image.open(_resolve_path(pair[key])) as image:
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

    if leaf_groups:
        labels = sorted({row["label"] for row in leaf_groups})
        sizes = sorted({row["image_count"] for row in leaf_groups})
        label_positions = {label: index for index, label in enumerate(labels)}
        size_positions = {size: index for index, size in enumerate(sizes)}
        matrices = [np.zeros((len(labels), len(sizes)), dtype=int) for _ in range(2)]
        for row in leaf_groups:
            panel = 0 if row["leaf_id_source"] == "official_leaf_map" else 1
            matrices[panel][label_positions[row["label"]], size_positions[row["image_count"]]] += 1
        maximum = max(2, *(int(matrix.max()) for matrix in matrices))
        norm = LogNorm(vmin=1, vmax=maximum)
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(13, max(5, 0.3 * len(labels) + 2)))
        ticks = np.unique(np.linspace(0, len(sizes) - 1, min(12, len(sizes)), dtype=int))
        for axis, matrix, title in zip(axes, matrices, ("Official leaf-map IDs", "Fallback IDs (unverified)")):
            heatmap = axis.imshow(np.ma.masked_equal(matrix, 0), aspect="auto", interpolation="nearest", norm=norm)
            axis.set_xticks(ticks, [str(sizes[index]) for index in ticks])
            axis.set_yticks(np.arange(len(labels)), labels)
            axis.set_xlabel("Images per leaf")
            axis.set_title(title)
            axis.tick_params(axis="both", labelsize=7)
        fig.suptitle("Number of leaf IDs by class and images per leaf")
        fig.subplots_adjust(left=0.34, right=0.88, bottom=0.1, top=0.92, wspace=0.1)
        fig.colorbar(heatmap, ax=axes, label="Number of leaf IDs", shrink=0.8)
        fig.savefig(figures_dir / "fig12_leaf_groups.png", dpi=150)
        plt.close(fig)
    else:
        fig, axis = plt.subplots(figsize=(6, 3))
        axis.text(0.5, 0.5, "No leaf groups found", ha="center", va="center")
        axis.axis("off")
        fig.savefig(figures_dir / "fig12_leaf_groups.png", dpi=150)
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
    pv_root: Path = PV_ROOT, hf_root: Path = PV_HF, pd_root: Path = PD_ROOT,
    mapping_path: Path = ROOT / "configs" / "plantdoc_mapping.csv",
    data_dir: Path = DATA, results_dir: Path = RESULTS, figures_dir: Path = FIGURES,
    phash_threshold: int = 8, dhash_threshold: int = 8,
    calibration_size: int = 50, quality_review_size: int = 30,
    seed: int = SEED, max_per_class: int = 300,
) -> Dict[str, Path]:
    metadata = build_plantvillage_metadata(pv_root, hf_root)
    integrity = check_plantvillage_integrity(metadata)
    duplicate_pairs, calibration_candidates = find_duplicate_pairs(
        metadata, phash_threshold, dhash_threshold,
    )
    leaf_groups = make_leaf_group_rows(metadata)
    leaf_summary = make_leaf_summary(leaf_groups, duplicate_pairs)
    quality, quality_review, quality_limits = profile_image_quality(metadata, seed, quality_review_size)
    clean_index, exclusions, cleaning_log = build_clean_index(metadata, integrity, duplicate_pairs)
    subset = make_training_subset(clean_index, max_per_class, seed)
    paths = {
        "metadata": data_dir / "metadata.csv",
        "integrity": results_dir / "wp1_integrity.csv",
        "pairing_review": results_dir / "wp1_pairing_review.csv",
        "split_issues": results_dir / "wp1_split_issues.csv",
        "duplicates": results_dir / "wp1_duplicates.csv",
        "duplicate_review": results_dir / "wp1_duplicate_review_sample.csv",
        "leaf_groups": results_dir / "wp1_leaf_groups.csv",
        "leaf_summary": results_dir / "wp1_leaf_summary.csv",
        "quality": results_dir / "wp1_quality.csv",
        "quality_limits": results_dir / "wp1_quality_limits.csv",
        "quality_review": results_dir / "wp1_quality_review.csv",
        "clean_index": data_dir / "clean_index.csv",
        "subset_index": data_dir / "subset_index.csv",
        "cleaning_log": results_dir / "wp1_cleaning_log.csv",
        "cleaning_exclusions": results_dir / "wp1_cleaning_exclusions.csv",
        "count_comparison": results_dir / "wp1_count_comparison.csv",
    }
    _write_csv(paths["metadata"], metadata, METADATA_COLUMNS)
    _write_csv(paths["integrity"], integrity, INTEGRITY_COLUMNS)
    _write_csv(paths["pairing_review"], _pairing_review(metadata, pv_root), PAIRING_REVIEW_COLUMNS)
    _write_csv(paths["split_issues"], _split_issues(metadata), SPLIT_ISSUE_COLUMNS)
    _write_csv(paths["duplicates"], duplicate_pairs, DUPLICATE_COLUMNS)

    rng = np.random.default_rng(seed)
    sample_count = min(calibration_size, len(calibration_candidates))
    selected_positions = sorted(rng.choice(len(calibration_candidates), size=sample_count, replace=False).tolist()) if sample_count else []
    review_sample = []
    for position in selected_positions:
        row = dict(calibration_candidates[position])
        row.update({
            "review_status": "pending_manual_review",
            "reviewer": "",
            "review_notes": "",
            "phash_threshold_used": phash_threshold,
            "dhash_threshold_used": dhash_threshold,
        })
        review_sample.append(row)
    _write_csv(paths["duplicate_review"], review_sample, DUPLICATE_REVIEW_COLUMNS)
    _write_csv(paths["leaf_groups"], leaf_groups, LEAF_GROUP_COLUMNS)
    _write_csv(paths["leaf_summary"], leaf_summary, LEAF_SUMMARY_COLUMNS)
    _write_csv(paths["quality"], quality, QUALITY_COLUMNS)
    _write_csv(paths["quality_review"], quality_review, QUALITY_REVIEW_COLUMNS)
    _write_csv(paths["quality_limits"], [
        {"metric": metric, "percentile_01": limits[0], "percentile_99": limits[1]}
        for metric, limits in quality_limits.items()
    ], ("metric", "percentile_01", "percentile_99"))
    _write_csv(paths["clean_index"], clean_index, CLEAN_INDEX_COLUMNS)
    _write_csv(paths["subset_index"], subset, SUBSET_COLUMNS)
    _write_csv(paths["cleaning_log"], cleaning_log, ("rule", "images_removed"))
    _write_csv(paths["cleaning_exclusions"], exclusions, CLEANING_EXCLUSION_COLUMNS)
    _write_csv(paths["count_comparison"], _count_comparison(metadata), COUNT_COMPARISON_COLUMNS)

    _write_figures(duplicate_pairs, leaf_groups, quality, figures_dir)

    if Path(pd_root).is_dir():
        plantdoc, plantdoc_integrity = build_plantdoc_metadata(pd_root, mapping_path)
        _write_csv(data_dir / "plantdoc_metadata.csv", plantdoc, PLANTDOC_COLUMNS)
        _write_csv(results_dir / "wp1_plantdoc_integrity.csv", plantdoc_integrity, PLANTDOC_INTEGRITY_COLUMNS)
        paths["plantdoc_metadata"] = data_dir / "plantdoc_metadata.csv"
        paths["plantdoc_integrity"] = results_dir / "wp1_plantdoc_integrity.csv"
    else:
        print(f"PlantDoc not found; skipped T1.7: {pd_root}")
    print(
        f"PlantVillage inventory: {len(metadata)}; clean: {len(clean_index)}; "
        f"PV-Sub: {len(subset)}; perceptual candidates: "
        f"{sum(row['pair_type'] == 'perceptual_candidate' for row in duplicate_pairs)}; "
        f"manual threshold pairs: {len(review_sample)}; quality reviews: {len(quality_review)}"
    )
    print("Initial hash thresholds are provisional. Review the sample files before interpreting them.")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Create WP1 PlantVillage and PlantDoc audit outputs.")
    parser.add_argument("--phash-threshold", type=int, default=8, help="provisional 64-bit pHash Hamming threshold")
    parser.add_argument("--dhash-threshold", type=int, default=8, help="provisional 64-bit dHash Hamming threshold")
    parser.add_argument("--calibration-size", type=int, default=50, help="candidate pairs to prepare for manual review")
    parser.add_argument("--quality-review-size", type=int, default=30, help="quality outliers to prepare for manual review")
    parser.add_argument("--max-per-class", type=int, default=300, help="PV-Sub cap per class")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.calibration_size < 0 or args.quality_review_size < 0:
        parser.error("review sizes must be non-negative")
    for name, path in run_audit(
        phash_threshold=args.phash_threshold,
        dhash_threshold=args.dhash_threshold,
        calibration_size=args.calibration_size,
        quality_review_size=args.quality_review_size,
        max_per_class=args.max_per_class,
        seed=args.seed,
    ).items():
        print(name, path)


if __name__ == "__main__":
    main()