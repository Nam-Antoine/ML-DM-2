"""Synthetic, local-only checks for the WP1 audit pipeline."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.wp1_audit import (
    _BKTree,
    _hamming,
    _plantdoc_mapping,
    build_clean_index,
    build_plantdoc_metadata,
    build_plantvillage_metadata,
    check_plantvillage_integrity,
    find_duplicate_pairs,
    make_training_subset,
    profile_image_quality,
    run_audit,
)


class Wp1AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pv_root = self.root / "data" / "raw" / "plantvillage"
        self.raw_root = self.pv_root / "raw"
        self.hf_root = self.pv_root / "hf"
        self.pd_root = self.root / "data" / "raw" / "plantdoc" / "PlantDoc-Dataset"
        self.mapping_path = self.root / "plantdoc_mapping.csv"
        self.items = []

        x, y = np.meshgrid(np.arange(256), np.arange(256))
        pattern = np.stack((x, y, (x + y) % 256), axis=2).astype(np.uint8)
        self.pattern = Image.fromarray(pattern)
        conflict = Image.new("RGB", (256, 256), (220, 30, 50))
        near_array = pattern.copy()
        near_array[0, 0] = (255, 0, 0)
        self._add_image("Apple___healthy", "health___leaf1.png", "train", self.pattern)
        self._add_image("Apple___healthy", "health___leaf1copy.png", "train", self.pattern)
        self._add_image("Apple___healthy", "health___conflict.png", "train", conflict)
        self._add_image("Apple___Apple_scab", "scab___conflict.png", "test", conflict)
        self._add_image("Apple___healthy", "health___near_a.png", "train", self.pattern)
        self._add_image("Apple___healthy", "health___near_b.png", "train", Image.fromarray(near_array))
        self._add_image("Apple___healthy", "health___small.png", "train", Image.new("RGB", (32, 32), "white"))
        self._add_image("Apple___healthy", "health___gray.png", "train", Image.new("L", (256, 256), 80))
        self._add_image("Apple___healthy", "health___missing.png", "train", Image.new("RGB", (256, 256), "green"), missing_gray=True)
        self._write_manifests()
        self._write_mapping()

    def tearDown(self):
        self.temporary.cleanup()

    def _add_image(self, label, filename, split, image, missing_gray=False):
        relative = Path(label) / filename
        color_path = self.raw_root / "color" / relative
        color_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(color_path, format="PNG")
        if not missing_gray:
            gray_path = self.raw_root / "grayscale" / relative
            gray_path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("L").save(gray_path, format="PNG")
        segmented_path = self.raw_root / "segmented" / relative
        segmented_path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(segmented_path, format="PNG")
        self.items.append((relative.as_posix(), split))

    def _write_manifests(self):
        split_root = self.hf_root / "splits"
        split_root.mkdir(parents=True, exist_ok=True)
        for version in ("color", "grayscale", "segmented"):
            for split in ("train", "test"):
                lines = [
                    f"raw/{version}/{relative}"
                    for relative, item_split in self.items
                    if item_split == split
                ]
                (split_root / f"{version}_{split}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
        leaf_map = {
            "leaf1": ["Apple___healthy:::leaf-1"],
            "conflict": ["Apple___healthy:::conflict-healthy", "Apple___Apple_scab:::conflict-scab"],
        }
        leaf_root = self.hf_root / "leaf_grouping"
        leaf_root.mkdir(parents=True, exist_ok=True)
        (leaf_root / "leaf-map.json").write_text(json.dumps(leaf_map), encoding="utf-8")

    def _write_mapping(self):
        self.mapping_path.write_text(
            "plantdoc_class,candidate_target_label,mapping_status,rationale,reviewer,review_notes\n"
            "Apple Scab Leaf,Apple___Apple_scab,pending_greg,Exact disease name,Greg,\n",
            encoding="utf-8",
        )

    def test_inventory_uses_official_splits_and_leaf_map_fallback(self):
        rows = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in rows}
        self.assertEqual(len(rows), len(self.items))
        self.assertEqual(by_name["health___leaf1.png"]["split"], "train")
        self.assertEqual(by_name["scab___conflict.png"]["split"], "test")
        self.assertEqual(by_name["health___leaf1copy.png"]["leaf_id"], "Apple___healthy:::leaf-1")
        self.assertEqual(by_name["health___leaf1copy.png"]["leaf_id_source"], "official_leaf_map")
        self.assertEqual(by_name["health___near_a.png"]["leaf_id_source"], "filename_fallback")
        self.assertFalse(any(row["split_manifest_mismatch"] for row in rows))

    def test_integrity_flags_size_mode_and_missing_version_twin(self):
        rows = build_plantvillage_metadata(self.pv_root, self.hf_root)
        results = {row["image_id"]: row for row in check_plantvillage_integrity(rows)}
        metadata = {row["image_id"]: row for row in rows}
        issues = {
            Path(row["color_path"]).name: results[row["image_id"]]["issues"]
            for row in metadata.values()
        }
        self.assertIn("wrong_color_dimensions", issues["health___small.png"])
        self.assertIn("non_rgb_color", issues["health___gray.png"])
        self.assertIn("missing_grayscale", issues["health___missing.png"])

    def test_exact_and_near_duplicate_detection_and_cleaning(self):
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        duplicates, review = find_duplicate_pairs(metadata, phash_threshold=0, dhash_threshold=0, review_margin=2)
        exact = [row for row in duplicates if row["pair_type"] == "exact"]
        self.assertTrue(any(row["label_conflict"] and row["train_test_leakage"] for row in exact))
        self.assertTrue(any(row["same_class_same_leaf"] for row in exact))
        self.assertTrue(any(row["pair_type"] == "perceptual_candidate" for row in duplicates))
        self.assertTrue(review)

        integrity = check_plantvillage_integrity(metadata)
        clean, exclusions, log = build_clean_index(metadata, integrity, exact)
        excluded_by_id = {row["image_id"]: row["removal_rule"] for row in exclusions}
        conflict_rows = [row for row in exact if row["label_conflict"]]
        for pair in conflict_rows:
            self.assertEqual(excluded_by_id[pair["image_a_id"]], "exact_duplicate_label_conflict")
            self.assertEqual(excluded_by_id[pair["image_b_id"]], "exact_duplicate_label_conflict")
        self.assertTrue(any(row["rule"] == "perceptual_candidates_not_automatically_removed" for row in log))
        self.assertFalse(any(row["image_id"] in excluded_by_id for row in clean))
        same_class_ids = {
            image_id
            for pair in exact
            if pair["label_a"] == pair["label_b"]
            for image_id in (pair["image_a_id"], pair["image_b_id"])
        }
        self.assertEqual(sum(row["image_id"] in same_class_ids for row in clean), 1)
        self.assertIn("exact_duplicate_copy", set(excluded_by_id.values()))
        self.assertTrue(any(row["duplicate_kept_image_id"] for row in exclusions if row["removal_rule"] == "exact_duplicate_copy"))

    def test_bk_tree_and_seeded_subset_are_deterministic(self):
        tree = _BKTree()
        tree.add(0, 0)
        tree.add(3, 1)
        tree.add(255, 2)
        self.assertEqual(_hamming(0, 3), 2)
        self.assertEqual(set(tree.query(0, 2)), {0, 1})
        self.assertEqual(set(tree.query(0, 8)), {0, 1, 2})
        rows = [
            {"image_id": f"{label}-{index}", "label": label, "split": split}
            for label in ("A", "B")
            for split, count in (("train", 8), ("test", 4))
            for index in range(count)
        ]
        first = make_training_subset(rows, max_per_class=3, seed=42)
        second = make_training_subset(list(reversed(rows)), max_per_class=3, seed=42)
        self.assertEqual([row["image_id"] for row in first], [row["image_id"] for row in second])
        self.assertEqual({row["split"] for row in first}, {"train"})
        self.assertEqual({label: sum(row["label"] == label for row in first) for label in ("A", "B")}, {"A": 3, "B": 3})

    def test_quality_profile_and_plantdoc_mapping_keep_reviews_pending(self):
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        quality, review, limits = profile_image_quality(metadata, seed=42, review_size=30)
        self.assertTrue(quality)
        self.assertEqual(set(limits), {"brightness", "rms_contrast", "sharpness_laplacian_variance", "mean_saturation", "leaf_pixel_share"})
        self.assertLessEqual(len(review), 30)
        self.assertTrue(all(row["review_status"] == "pending_manual_review" for row in review))

        image_path = self.pd_root / "train" / "Apple Scab Leaf" / "sample.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        self.pattern.save(image_path)
        unknown_path = self.pd_root / "test" / "Unmapped" / "sample.png"
        unknown_path.parent.mkdir(parents=True, exist_ok=True)
        self.pattern.save(unknown_path)
        plantdoc, plantdoc_integrity = build_plantdoc_metadata(self.pd_root, self.mapping_path)
        mapped = next(row for row in plantdoc if row["plantdoc_class"] == "Apple Scab Leaf")
        self.assertEqual(mapped["candidate_target_label"], "Apple___Apple_scab")
        self.assertEqual(mapped["plantvillage_label"], "")
        self.assertFalse(mapped["is_shared_class"])
        self.assertEqual(mapped["mapping_status"], "pending_greg")
        self.assertEqual(len(plantdoc_integrity), 2)

    def test_versioned_mapping_has_only_reviewable_candidates(self):
        mapping = _plantdoc_mapping(Path(__file__).resolve().parents[1] / "configs" / "plantdoc_mapping.csv")
        candidates = [row for row in mapping.values() if row["candidate_target_label"]]
        self.assertEqual(len(mapping), 28)
        self.assertEqual(len(candidates), 17)
        self.assertTrue(all(row["mapping_status"] == "pending_greg" for row in candidates))

    def test_full_synthetic_run_writes_outputs_without_touching_project_data(self):
        plantdoc_image = self.pd_root / "test" / "Apple Scab Leaf" / "sample.png"
        plantdoc_image.parent.mkdir(parents=True, exist_ok=True)
        self.pattern.save(plantdoc_image)
        out_data = self.root / "generated" / "data"
        out_results = self.root / "generated" / "results"
        out_figures = self.root / "generated" / "figures"
        paths = run_audit(
            pv_root=self.pv_root,
            hf_root=self.hf_root,
            pd_root=self.pd_root,
            mapping_path=self.mapping_path,
            data_dir=out_data,
            results_dir=out_results,
            figures_dir=out_figures,
            phash_threshold=0,
            dhash_threshold=0,
            calibration_size=50,
            quality_review_size=30,
            max_per_class=3,
        )
        expected = {
            "metadata", "integrity", "duplicates", "duplicate_review", "leaf_groups",
            "leaf_summary", "quality", "quality_limits", "quality_review", "clean_index", "subset_index",
            "cleaning_log", "cleaning_exclusions", "count_comparison", "plantdoc_metadata",
            "plantdoc_integrity",
        }
        self.assertTrue(expected.issubset(paths))
        self.assertTrue(all(path.is_file() for path in paths.values()))
        self.assertTrue((out_figures / "fig12_leaf_groups.png").is_file())
        self.assertTrue((out_figures / "fig13_quality.png").is_file())
        self.assertTrue((out_figures / "fig11_duplicates.png").is_file())
        with paths["metadata"].open(encoding="utf-8-sig", newline="") as source:
            metadata_rows = list(csv.DictReader(source))
        self.assertEqual(len(metadata_rows), len(self.items))


if __name__ == "__main__":
    unittest.main()