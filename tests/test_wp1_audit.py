"""Synthetic, local-only checks for the WP1 audit pipeline."""
import csv
import json
import runpy
import tempfile
import warnings
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from src import wp1_audit
from src.wp1_audit import (
    _close_pairs,
    _pairing_review,
    _plantdoc_mapping,
    build_clean_index,
    build_plantdoc_metadata,
    build_plantvillage_metadata,
    check_plantvillage_integrity,
    find_duplicate_pairs,
    profile_image_quality,
    run_audit,
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


class Wp1AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.pv_root = self.root / "data" / "raw" / "plantvillage"
        self.raw_root = self.pv_root / "raw"
        self.pd_root = self.root / "data" / "raw" / "plantdoc" / "PlantDoc-Dataset"
        self.mapping_path = self.root / "plantdoc_mapping.csv"
        self.items = []

        x, y = np.meshgrid(np.arange(256), np.arange(256))
        pattern = np.stack((x, y, (x + y) % 256), axis=2).astype(np.uint8)
        self.pattern = Image.fromarray(pattern)
        conflict = Image.new("RGB", (256, 256), (220, 30, 50))
        near_array = pattern.copy()
        near_array[0, 0] = (255, 0, 0)
        self._add_image("Apple___healthy", "health___leaf1.png", self.pattern)
        self._add_image("Apple___healthy", "health___leaf1copy.png", self.pattern)
        self._add_image("Apple___healthy", "health___conflict.png", conflict)
        self._add_image("Apple___Apple_scab", "scab___conflict.png", conflict)
        self._add_image("Apple___healthy", "health___near_a.png", self.pattern)
        self._add_image("Apple___healthy", "health___near_b.png", Image.fromarray(near_array))
        self._add_image("Apple___healthy", "health___small.png", Image.new("RGB", (32, 32), "white"))
        self._add_image("Apple___healthy", "health___gray.png", Image.new("L", (256, 256), 80))
        self._add_image("Apple___healthy", "health___missing.png", Image.new("RGB", (256, 256), "green"), missing_gray=True)
        self.mapping_path.write_text(
            "plantdoc_class,candidate_target_label,mapping_status,rationale,reviewer,review_notes\n"
            "Apple Scab Leaf,Apple___Apple_scab,pending_greg,Exact disease name,Greg,\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _add_image(self, label, filename, image, missing_gray=False):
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
        self.items.append(relative.as_posix())

    def _metadata_by_name(self):
        metadata = build_plantvillage_metadata(self.pv_root)
        return metadata, {Path(row["color_path"]).name: row for row in metadata}

    def test_image_id_is_the_row_number_in_the_order_of_the_wp3_features(self):
        self._add_image("Apple___healthy", "B upper.JPG", self.pattern)
        self._add_image("Apple___healthy", "a lower.jpg", self.pattern)
        from src import build_features

        metadata = build_plantvillage_metadata(self.pv_root)
        with mock.patch.object(build_features, "PV_ROOT", self.pv_root):
            wp3 = build_features.pv_image_paths()
        self.assertEqual([row["image_id"] for row in metadata], list(range(len(self.items))))
        self.assertEqual([(row["image_id"], Path(row["color_path"]).name) for row in metadata],
                         [(number, path.name) for number, path in wp3])

    def test_index_has_no_metadata_beyond_paths_and_label(self):
        metadata = build_plantvillage_metadata(self.pv_root)
        for column in metadata[0]:
            self.assertNotIn("leaf", column)
            self.assertNotIn("split", column)

    def test_shipped_leaf_map_and_split_lists_are_not_needed(self):
        self.assertFalse((self.pv_root / "hf").exists())
        self.assertEqual(len(build_plantvillage_metadata(self.pv_root)), len(self.items))

    def test_segmented_final_masked_jpg_is_paired_by_stem(self):
        original = self.raw_root / "segmented" / "Apple___healthy" / "health___leaf1.png"
        masked = original.with_name("health___leaf1_final_masked.jpg")
        with Image.open(original) as image:
            image.convert("RGB").save(masked, format="JPEG")
        original.unlink()

        metadata, by_name = self._metadata_by_name()
        row = by_name["health___leaf1.png"]
        self.assertEqual(Path(row["segmented_path"]).resolve(), masked.resolve())
        self.assertEqual(row["segmented_match_status"], "matched")
        self.assertNotIn("missing_segmented", check_plantvillage_integrity(metadata)[row["image_id"]]["issues"])

    def test_unique_segmented_name_with_uuid_is_recorded_as_inferred(self):
        self._add_image("Apple___healthy", "RS_Rust 1563.JPG", self.pattern)
        original = self.raw_root / "segmented" / "Apple___healthy" / "RS_Rust 1563.JPG"
        masked = original.with_name("11ac306b-dd21-4297-9cb7-e5ec10114a16___RS_Rust 1563_final_masked.jpg")
        with Image.open(original) as image:
            image.convert("RGB").save(masked, format="JPEG")
        original.unlink()
        metadata, by_name = self._metadata_by_name()
        row = by_name["RS_Rust 1563.JPG"]
        self.assertEqual(Path(row["segmented_path"]).resolve(), masked.resolve())
        self.assertEqual(row["segmented_match_status"], "matched")
        self.assertEqual(row["segmented_match_method"], "unique_without_uuid")
        review = _pairing_review(metadata, self.pv_root)
        self.assertTrue(any(item["image_id"] == row["image_id"] and item["match_method"] == "unique_without_uuid" for item in review))

    def test_uuid_fallback_does_not_merge_homonymous_color_images(self):
        names = [
            "11111111-1111-4111-8111-111111111111___same.jpg",
            "22222222-2222-4222-8222-222222222222___same.jpg",
        ]
        for name in names:
            self._add_image("Apple___healthy", name, self.pattern)
            (self.raw_root / "segmented" / "Apple___healthy" / name).unlink()
        candidate = self.raw_root / "segmented" / "Apple___healthy" / "same_final_masked.jpg"
        self.pattern.save(candidate, format="JPEG")
        _, by_name = self._metadata_by_name()
        for name in names:
            self.assertEqual(by_name[name]["segmented_match_status"], "ambiguous")
            self.assertEqual(by_name[name]["segmented_path"], "")

    def test_exact_uuid_stems_remain_distinct_even_with_homonymous_suffixes(self):
        names = [
            "11111111-1111-4111-8111-111111111111___same.jpg",
            "22222222-2222-4222-8222-222222222222___same.jpg",
        ]
        for name in names:
            self._add_image("Apple___healthy", name, self.pattern)
        _, by_name = self._metadata_by_name()
        for name in names:
            self.assertEqual(by_name[name]["segmented_match_method"], "exact_stem")
            self.assertEqual(Path(by_name[name]["segmented_path"]).name, name)

    def test_color_stem_collisions_do_not_share_a_version_file(self):
        self._add_image("Apple___healthy", "health___leaf1.jpg", self.pattern)
        _, by_name = self._metadata_by_name()
        for name in ("health___leaf1.png", "health___leaf1.jpg"):
            self.assertEqual(by_name[name]["segmented_match_status"], "ambiguous")
            self.assertEqual(by_name[name]["segmented_path"], "")

    def test_missing_and_ambiguous_twins_are_not_guessed(self):
        segmented = self.raw_root / "segmented" / "Apple___healthy" / "health___leaf1.png"
        with Image.open(segmented) as image:
            image.convert("RGB").save(segmented.with_name("health___leaf1_final_masked.jpg"), format="JPEG")

        metadata, by_name = self._metadata_by_name()
        ambiguous, missing = by_name["health___leaf1.png"], by_name["health___missing.png"]
        self.assertEqual(ambiguous["segmented_match_status"], "ambiguous")
        self.assertEqual(ambiguous["segmented_path"], "")
        self.assertEqual(len(json.loads(ambiguous["segmented_match_candidates"])), 2)
        self.assertEqual(missing["grayscale_match_status"], "missing")
        self.assertEqual(missing["grayscale_path"], "")
        integrity = check_plantvillage_integrity(metadata)
        self.assertIn("ambiguous_segmented", integrity[ambiguous["image_id"]]["issues"])
        self.assertIn("missing_grayscale", integrity[missing["image_id"]]["issues"])
        clean, exclusions, _ = build_clean_index(metadata, integrity, [])
        self.assertNotIn(ambiguous["image_id"], {row["image_id"] for row in clean})
        self.assertIn(ambiguous["image_id"], {row["image_id"] for row in exclusions})

    def test_integrity_flags_size_mode_and_missing_version_twin(self):
        metadata, by_name = self._metadata_by_name()
        integrity = check_plantvillage_integrity(metadata)
        issues = {name: integrity[row["image_id"]]["issues"] for name, row in by_name.items()}
        self.assertIn("wrong_color_dimensions", issues["health___small.png"])
        self.assertIn("non_rgb_color", issues["health___gray.png"])
        self.assertIn("missing_grayscale", issues["health___missing.png"])

    def test_exact_and_near_duplicate_detection_and_cleaning(self):
        metadata = build_plantvillage_metadata(self.pv_root)
        duplicates, review = find_duplicate_pairs(metadata, phash_threshold=0, dhash_threshold=0, review_margin=2)
        exact = [row for row in duplicates if row["pair_type"] == "exact"]
        self.assertTrue(any(row["label_conflict"] for row in exact))
        self.assertTrue(any(not row["label_conflict"] for row in exact))
        self.assertTrue(any(row["pair_type"] == "perceptual_candidate" for row in duplicates))
        pairs = [(row["image_a_id"], row["image_b_id"]) for row in duplicates]
        self.assertEqual(pairs, sorted(set(pairs)))
        self.assertTrue(all(left < right for left, right in pairs))
        self.assertTrue(review)
        self.assertTrue(all(row["review_status"] == "pending_manual_review" for row in review))

        clean, exclusions, log = build_clean_index(metadata, check_plantvillage_integrity(metadata), exact)
        excluded_by_id = {row["image_id"]: row["removal_rule"] for row in exclusions}
        for pair in (row for row in exact if row["label_conflict"]):
            self.assertEqual(excluded_by_id[pair["image_a_id"]], "exact_duplicate_label_conflict")
            self.assertEqual(excluded_by_id[pair["image_b_id"]], "exact_duplicate_label_conflict")
        self.assertEqual([row["rule"] for row in log], [
            "invalid_color_image", "missing_or_invalid_version_twin", "exact_duplicate_label_conflict",
            "exact_duplicate_copy", "perceptual_candidates_not_automatically_removed",
        ])
        self.assertFalse(any(row["image_id"] in excluded_by_id for row in clean))
        same_class_ids = {i for pair in exact if not pair["label_conflict"] for i in (pair["image_a_id"], pair["image_b_id"])}
        kept = [row["image_id"] for row in clean if row["image_id"] in same_class_ids]
        self.assertEqual(kept, [min(same_class_ids)])
        copies = [row for row in exclusions if row["removal_rule"] == "exact_duplicate_copy"]
        self.assertTrue(copies)
        self.assertTrue(all(row["duplicate_kept_image_id"] == kept[0] for row in copies))

    def test_image_zero_can_be_the_kept_copy(self):
        metadata = [{"image_id": i, "label": "A"} for i in range(2)]
        integrity = [{"image_id": i, "issues": ""} for i in range(2)]
        pair = {"pair_type": "exact", "image_a_id": 0, "image_b_id": 1}
        clean, exclusions, _ = build_clean_index(metadata, integrity, [pair])
        self.assertEqual([row["image_id"] for row in clean], [0])
        self.assertEqual(exclusions[0]["duplicate_kept_image_id"], 0)

    def test_close_pairs_match_a_brute_force_comparison(self):
        rng = np.random.default_rng(0)
        base = rng.integers(0, 2**63, size=(12, 2), dtype=np.uint64)
        flips = np.uint64(1) << rng.integers(0, 64, size=(60, 2)).astype(np.uint64)
        hashes = base[rng.integers(0, 12, 60)] ^ flips
        expected = {
            (i, j) for i in range(60) for j in range(i + 1, 60)
            if any(bin(int(hashes[i, k]) ^ int(hashes[j, k])).count("1") <= 2 for k in range(2))
        }
        for block in (7, 256):
            left, right = _close_pairs(hashes, 2, block=block)
            self.assertEqual(set(zip(left.tolist(), right.tolist())), expected)
        self.assertTrue(expected)

    def test_parallel_workers_give_the_same_pairs(self):
        metadata = build_plantvillage_metadata(self.pv_root)
        self.assertEqual(find_duplicate_pairs(metadata, n_jobs=2), find_duplicate_pairs(metadata, n_jobs=1))

    def test_command_line_runs_the_importable_module_that_workers_can_load(self):
        with mock.patch.object(wp1_audit, "main") as main, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # runpy: the module is already imported
            runpy.run_module("src.wp1_audit", run_name="__main__")
        main.assert_called_once_with()

    def test_quality_profile_keeps_reviews_pending(self):
        quality, review, limits = profile_image_quality(build_plantvillage_metadata(self.pv_root), seed=42, review_size=30)
        self.assertTrue(quality)
        self.assertEqual(set(limits), {"brightness", "rms_contrast", "sharpness_laplacian_variance", "mean_saturation", "leaf_pixel_share"})
        self.assertLessEqual(len(review), 30)
        self.assertTrue(all(row["review_status"] == "pending_manual_review" for row in review))

    def test_plantdoc_rows_follow_the_sorted_relative_path_and_mapping_stays_pending(self):
        for relative in ("train/Apple Scab Leaf/sample.png", "test/Unmapped/sample.png", "train/Apple Scab Leaf/B.png"):
            path = self.pd_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            self.pattern.save(path)
        self.pattern.save(self.pd_root / "PlantDoc_Examples.png")  # shipped with the dataset, not a sample
        plantdoc, integrity = build_plantdoc_metadata(self.pd_root, self.mapping_path)
        self.assertEqual([row["image_id"] for row in plantdoc], [0, 1, 2])
        self.assertEqual([(row["split"], Path(row["path"]).name) for row in plantdoc],
                         [("test", "sample.png"), ("train", "B.png"), ("train", "sample.png")])
        mapped = plantdoc[1]
        self.assertEqual(mapped["candidate_target_label"], "Apple___Apple_scab")
        self.assertEqual(mapped["plantvillage_label"], "")
        self.assertFalse(mapped["is_shared_class"])
        self.assertEqual(mapped["mapping_status"], "pending_greg")
        self.assertEqual(len(integrity), 3)

    def test_versioned_mapping_holds_the_decisions_of_the_review(self):
        mapping = _plantdoc_mapping(Path(__file__).resolve().parents[1] / "configs" / "plantdoc_mapping.csv")
        candidates = [row for row in mapping.values() if row["candidate_target_label"]]
        self.assertEqual(len(mapping), 28)
        self.assertEqual(len(candidates), 17)
        rejected = [row["plantdoc_class"] for row in candidates if row["mapping_status"] == "rejected"]
        self.assertEqual(rejected, ["Tomato two spotted spider mites leaf"])  # 2 images, both collages
        self.assertEqual(sum(row["mapping_status"] == "greg_approved" for row in candidates), 16)

    def test_csv_cells_follow_the_results_format(self):
        path = self.root / "out.csv"
        wp1_audit._write_csv(path, [{"a": 0.123456789, "b": float("nan"), "c": True, "d": 0}], ("a", "b", "c", "d"))
        self.assertEqual(path.read_bytes(), b"a,b,c,d\n0.123457,,True,0\n")

    def test_full_synthetic_run_writes_outputs_without_touching_project_data(self):
        plantdoc_image = self.pd_root / "test" / "Apple Scab Leaf" / "sample.png"
        plantdoc_image.parent.mkdir(parents=True, exist_ok=True)
        self.pattern.save(plantdoc_image)
        orphan = self.raw_root / "segmented" / "Apple___healthy" / "orphan_final_masked.jpg"
        self.pattern.save(orphan, format="JPEG")
        out = self.root / "generated"
        paths = run_audit(
            pv_root=self.pv_root, pd_root=self.pd_root, mapping_path=self.mapping_path,
            data_dir=out / "data", results_dir=out / "results", figures_dir=out / "figures",
            phash_threshold=0, dhash_threshold=0,
        )
        self.assertEqual(set(paths), {
            "metadata", "clean_index", "integrity", "pairing_review", "duplicates", "duplicate_review", "quality",
            "quality_limits", "quality_review", "cleaning_log", "cleaning_exclusions", "count_comparison",
            "plantdoc_metadata", "plantdoc_integrity",
        })
        self.assertTrue(all(path.is_file() for path in paths.values()))
        self.assertEqual({path.name for path in (out / "figures").iterdir()}, {"fig11_duplicates.png", "fig13_quality.png"})
        for path in paths.values():
            header = path.read_text(encoding="utf-8").splitlines()[0]
            self.assertNotIn("leaf_id", header)
        self.assertEqual([row["image_id"] for row in read_csv(paths["metadata"])], [str(i) for i in range(len(self.items))])
        pairing = read_csv(paths["pairing_review"])
        self.assertTrue(any(row["match_status"] == "missing" and row["version"] == "grayscale" for row in pairing))
        self.assertTrue(any(row["match_status"] == "unpaired_version_file" and row["version_path"].endswith(orphan.name) for row in pairing))


if __name__ == "__main__":
    unittest.main()
