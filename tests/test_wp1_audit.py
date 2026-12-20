"""Synthetic, local-only checks for the WP1 audit pipeline."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from src.wp1_audit import (
    _BKTree,
    _hamming,
    _pair_row,
    _pairing_review,
    _plantdoc_mapping,
    _write_figures,
    build_clean_index,
    build_plantdoc_metadata,
    build_plantvillage_metadata,
    check_plantvillage_integrity,
    find_duplicate_pairs,
    make_leaf_group_rows,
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
            "leaf1copy": ["Apple___healthy:::leaf-1"],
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

    def _move_manifest_entry_to_test(self, version, relative):
        split_root = self.hf_root / "splits"
        train_path = split_root / f"{version}_train.txt"
        test_path = split_root / f"{version}_test.txt"
        entry = f"raw/{version}/{relative}"
        train = train_path.read_text(encoding="utf-8").splitlines()
        test = test_path.read_text(encoding="utf-8").splitlines()
        self.assertIn(entry, train)
        train.remove(entry)
        test.append(entry)
        train_path.write_text("\n".join(train) + "\n", encoding="utf-8")
        test_path.write_text("\n".join(test) + "\n", encoding="utf-8")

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

    def test_segmented_final_masked_jpg_is_paired_by_stem(self):
        relative = Path("Apple___healthy/health___leaf1.png")
        original = self.raw_root / "segmented" / relative
        masked = original.with_name("health___leaf1_final_masked.jpg")
        with Image.open(original) as image:
            image.convert("RGB").save(masked, format="JPEG")
        original.unlink()
        manifest = self.hf_root / "splits" / "segmented_train.txt"
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace(relative.as_posix(), relative.with_name(masked.name).as_posix()),
            encoding="utf-8",
        )

        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == relative.name)
        integrity = {item["image_id"]: item for item in check_plantvillage_integrity(metadata)}
        self.assertEqual(Path(row["segmented_path"]).resolve(), masked.resolve())
        self.assertEqual(row["segmented_match_status"], "matched")
        self.assertEqual(row["segmented_split"], "train")
        self.assertFalse(row["split_manifest_mismatch"])
        self.assertNotIn("missing_segmented", integrity[row["image_id"]]["issues"])

    def test_unique_segmented_name_with_uuid_is_recorded_as_inferred(self):
        self._add_image("Apple___healthy", "RS_Rust 1563.JPG", "train", self.pattern)
        self._write_manifests()
        relative = Path("Apple___healthy/RS_Rust 1563.JPG")
        original = self.raw_root / "segmented" / relative
        masked = original.with_name("11ac306b-dd21-4297-9cb7-e5ec10114a16___RS_Rust 1563_final_masked.jpg")
        with Image.open(original) as image:
            image.convert("RGB").save(masked, format="JPEG")
        original.unlink()
        manifest = self.hf_root / "splits" / "segmented_train.txt"
        manifest.write_text(
            manifest.read_text(encoding="utf-8").replace(relative.as_posix(), relative.with_name(masked.name).as_posix()),
            encoding="utf-8",
        )
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == relative.name)
        self.assertEqual(Path(row["segmented_path"]).resolve(), masked.resolve())
        self.assertEqual(row["segmented_match_status"], "matched")
        self.assertEqual(row["segmented_match_method"], "unique_without_uuid")
        self.assertEqual(row["segmented_split"], "train")
        review = _pairing_review(metadata, self.pv_root)
        self.assertTrue(any(item["image_id"] == row["image_id"] and item["match_method"] == "unique_without_uuid" for item in review))

    def test_uuid_fallback_does_not_merge_homonymous_color_images(self):
        names = [
            "11111111-1111-4111-8111-111111111111___same.jpg",
            "22222222-2222-4222-8222-222222222222___same.jpg",
        ]
        for name in names:
            self._add_image("Apple___healthy", name, "train", self.pattern)
        self._write_manifests()
        for name in names:
            (self.raw_root / "segmented" / "Apple___healthy" / name).unlink()
        candidate = self.raw_root / "segmented" / "Apple___healthy" / "same_final_masked.jpg"
        self.pattern.save(candidate, format="JPEG")
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        for name in names:
            self.assertEqual(by_name[name]["segmented_match_status"], "ambiguous")
            self.assertEqual(by_name[name]["segmented_path"], "")

    def test_exact_uuid_stems_remain_distinct_even_with_homonymous_suffixes(self):
        names = [
            "11111111-1111-4111-8111-111111111111___same.jpg",
            "22222222-2222-4222-8222-222222222222___same.jpg",
        ]
        for name in names:
            self._add_image("Apple___healthy", name, "train", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        for name in names:
            self.assertEqual(by_name[name]["segmented_match_method"], "exact_stem")
            self.assertEqual(Path(by_name[name]["segmented_path"]).name, name)
        self.assertNotEqual(by_name[names[0]]["segmented_path"], by_name[names[1]]["segmented_path"])

    def test_color_stem_collisions_do_not_share_a_version_file(self):
        self._add_image("Apple___healthy", "health___leaf1.jpg", "train", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        for name in ("health___leaf1.png", "health___leaf1.jpg"):
            self.assertEqual(by_name[name]["segmented_match_status"], "ambiguous")
            self.assertEqual(by_name[name]["segmented_path"], "")

    def test_missing_and_ambiguous_twins_are_not_guessed(self):
        relative = Path("Apple___healthy/health___leaf1.png")
        segmented = self.raw_root / "segmented" / relative
        duplicate = segmented.with_name("health___leaf1_final_masked.jpg")
        with Image.open(segmented) as image:
            image.convert("RGB").save(duplicate, format="JPEG")

        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        ambiguous = by_name[relative.name]
        missing = by_name["health___missing.png"]
        self.assertEqual(ambiguous["segmented_match_status"], "ambiguous")
        self.assertEqual(ambiguous["segmented_path"], "")
        self.assertEqual(len(json.loads(ambiguous["segmented_match_candidates"])), 2)
        self.assertEqual(missing["grayscale_match_status"], "missing")
        self.assertEqual(missing["grayscale_path"], "")
        integrity = check_plantvillage_integrity(metadata)
        by_id = {row["image_id"]: row for row in integrity}
        self.assertIn("ambiguous_segmented", by_id[ambiguous["image_id"]]["issues"])
        self.assertIn("missing_grayscale", by_id[missing["image_id"]]["issues"])
        clean, exclusions, _ = build_clean_index(metadata, integrity, [])
        self.assertNotIn(ambiguous["image_id"], {row["image_id"] for row in clean})
        self.assertIn(ambiguous["image_id"], {row["image_id"] for row in exclusions})

    def test_manifest_disagreement_is_per_image_and_preserves_color_split(self):
        relative = "Apple___healthy/health___near_a.png"
        self._move_manifest_entry_to_test("grayscale", relative)
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        disagreement = by_name["health___near_a.png"]
        self.assertEqual(disagreement["split"], "train")
        self.assertEqual(disagreement["color_split"], "train")
        self.assertEqual(disagreement["grayscale_split"], "test")
        self.assertEqual(disagreement["segmented_split"], "train")
        self.assertTrue(disagreement["split_manifest_mismatch"])
        self.assertFalse(by_name["health___leaf1.png"]["split_manifest_mismatch"])
        integrity = {row["image_id"]: row for row in check_plantvillage_integrity(metadata)}
        self.assertIn("version_split_manifest_mismatch", integrity[disagreement["image_id"]]["issues"])

    def test_missing_and_duplicate_version_manifest_assignments_are_quarantined(self):
        split_root = self.hf_root / "splits"
        train_path = split_root / "grayscale_train.txt"
        test_path = split_root / "grayscale_test.txt"
        unlisted = "raw/grayscale/Apple___healthy/health___near_a.png"
        ambiguous = "raw/grayscale/Apple___healthy/health___near_b.png"
        train = train_path.read_text(encoding="utf-8").splitlines()
        train.remove(unlisted)
        train_path.write_text("\n".join(train) + "\n", encoding="utf-8")
        with test_path.open("a", encoding="utf-8") as target:
            target.write(ambiguous + "\n")

        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        self.assertEqual(by_name["health___near_a.png"]["grayscale_split"], "unlisted")
        self.assertEqual(by_name["health___near_b.png"]["grayscale_split"], "ambiguous")
        integrity = check_plantvillage_integrity(metadata)
        by_id = {row["image_id"]: row for row in integrity}
        self.assertIn("unlisted_grayscale_split", by_id[by_name["health___near_a.png"]["image_id"]]["issues"])
        self.assertIn("ambiguous_grayscale_split", by_id[by_name["health___near_b.png"]["image_id"]]["issues"])
        _, exclusions, _ = build_clean_index(metadata, integrity, [])
        removed = {row["image_id"]: row["removal_rule"] for row in exclusions}
        for name in ("health___near_a.png", "health___near_b.png"):
            self.assertEqual(removed[by_name[name]["image_id"]], "missing_or_ambiguous_version_split")

    def test_official_leaf_spanning_train_test_is_quarantined_without_reassignment(self):
        relative = "Apple___healthy/health___leaf1copy.png"
        for version in ("color", "grayscale", "segmented"):
            self._move_manifest_entry_to_test(version, relative)
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        train = by_name["health___leaf1.png"]
        test = by_name["health___leaf1copy.png"]
        self.assertEqual((train["split"], test["split"]), ("train", "test"))
        self.assertEqual(train["leaf_id"], test["leaf_id"])
        self.assertTrue(train["leaf_split_conflict"])
        self.assertTrue(test["leaf_split_conflict"])
        integrity = check_plantvillage_integrity(metadata)
        clean, exclusions, log = build_clean_index(metadata, integrity, [])
        removed = {row["image_id"]: row["removal_rule"] for row in exclusions}
        self.assertEqual(removed[train["image_id"]], "leaf_group_train_test_leakage")
        self.assertEqual(removed[test["image_id"]], "leaf_group_train_test_leakage")
        self.assertFalse({train["image_id"], test["image_id"]} & {row["image_id"] for row in clean})
        self.assertTrue(any(row["rule"] == "leaf_group_train_test_leakage" and row["images_removed"] == 2 for row in log))

    def test_fallback_leaf_names_spanning_splits_are_flagged_as_uncertain(self):
        self._add_image("Apple___healthy", "health___near_a copy.png", "test", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        train = by_name["health___near_a.png"]
        test = by_name["health___near_a copy.png"]
        self.assertEqual(train["leaf_id_source"], "filename_fallback")
        self.assertEqual(train["leaf_id"], test["leaf_id"])
        self.assertTrue(train["leaf_split_conflict"])
        self.assertTrue(test["leaf_split_conflict"])
        integrity = {row["image_id"]: row for row in check_plantvillage_integrity(metadata)}
        self.assertIn("potential_leaf_group_train_test_leakage", integrity[train["image_id"]]["issues"])
        clean, _, _ = build_clean_index(metadata, list(integrity.values()), [])
        self.assertFalse({train["image_id"], test["image_id"]} & {row["image_id"] for row in clean})

    def test_dot_in_copied_leaf_name_does_not_merge_unrelated_images(self):
        names = ("health___R.S_HL 8093 copy.jpg", "health___R.S_HL 7882 copy 2.jpg")
        self._add_image("Apple___healthy", names[0], "train", self.pattern)
        self._add_image("Apple___healthy", names[1], "test", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        self.assertNotEqual(by_name[names[0]]["leaf_id"], by_name[names[1]]["leaf_id"])
        self.assertFalse(by_name[names[0]]["leaf_split_conflict"])
        self.assertFalse(by_name[names[1]]["leaf_split_conflict"])

    def test_copy_inside_a_regular_word_is_not_stripped(self):
        names = ("health___photo.png", "health___photocopy.png")
        self._add_image("Apple___healthy", names[0], "train", self.pattern)
        self._add_image("Apple___healthy", names[1], "test", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        self.assertNotEqual(by_name[names[0]]["leaf_id"], by_name[names[1]]["leaf_id"])
        self.assertFalse(by_name[names[0]]["leaf_split_conflict"])
        self.assertFalse(by_name[names[1]]["leaf_split_conflict"])

    def test_conflicting_copy_and_base_leaf_map_suggestions_are_not_guessed(self):
        leaf_map_path = self.hf_root / "leaf_grouping" / "leaf-map.json"
        leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        leaf_map["leaf1copy"] = ["Apple___healthy:::leaf-2"]
        leaf_map_path.write_text(json.dumps(leaf_map), encoding="utf-8")
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == "health___leaf1copy.png")
        self.assertEqual(row["leaf_id_source"], "leaf_map_ambiguous")
        self.assertEqual(set(json.loads(row["leaf_id_candidates"])), {"Apple___healthy:::leaf-1", "Apple___healthy:::leaf-2"})
        integrity = check_plantvillage_integrity(metadata)
        _, exclusions, _ = build_clean_index(metadata, integrity, [])
        removed = {item["image_id"]: item["removal_rule"] for item in exclusions}
        self.assertEqual(removed[row["image_id"]], "ambiguous_leaf_identity")

    def test_copy_name_inferred_from_leaf_map_is_grouped_with_its_source(self):
        leaf_map_path = self.hf_root / "leaf_grouping" / "leaf-map.json"
        leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        del leaf_map["leaf1copy"]
        leaf_map_path.write_text(json.dumps(leaf_map), encoding="utf-8")
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == "health___leaf1copy.png")
        self.assertEqual(row["leaf_id_source"], "leaf_map_copy_fallback")
        groups = [group for group in make_leaf_group_rows(metadata) if group["leaf_id"] == "Apple___healthy:::leaf-1"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["image_count"], 2)
        self.assertEqual(groups[0]["leaf_id_source"], "mixed_sources")
        self.assertEqual(set(groups[0]["leaf_id_sources"].split(";")), {"official_leaf_map", "leaf_map_copy_fallback"})

    def test_duplicate_pair_does_not_assert_unknown_leaf_ids_are_different(self):
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        by_name = {Path(row["color_path"]).name: row for row in metadata}
        pair = _pair_row(by_name["health___near_a.png"], by_name["health___near_b.png"], "perceptual_candidate", 0, 0)
        self.assertFalse(pair["same_class_same_leaf"])
        self.assertFalse(pair["same_class_different_leaf"])
        self.assertIn("same_class_leaf_unverified", pair["pair_groups"])

    def test_leaf_map_suggestion_for_a_different_class_is_not_official(self):
        leaf_map_path = self.hf_root / "leaf_grouping" / "leaf-map.json"
        leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        leaf_map["near_a"] = ["Apple___healthy_extra:::not-the-same-class"]
        leaf_map_path.write_text(json.dumps(leaf_map), encoding="utf-8")
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == "health___near_a.png")
        self.assertEqual(row["leaf_id_source"], "leaf_map_class_mismatch")
        self.assertTrue(row["leaf_id"].startswith("fallback_"))

    def test_multiple_suggestions_in_one_class_are_not_silently_selected(self):
        leaf_map_path = self.hf_root / "leaf_grouping" / "leaf-map.json"
        leaf_map = json.loads(leaf_map_path.read_text(encoding="utf-8"))
        leaf_map["near_a"] = ["Apple___healthy:::one", "Apple___healthy:::two"]
        leaf_map_path.write_text(json.dumps(leaf_map), encoding="utf-8")
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        row = next(row for row in metadata if Path(row["color_path"]).name == "health___near_a.png")
        self.assertEqual(row["leaf_id_source"], "leaf_map_ambiguous")
        self.assertTrue(row["leaf_id"].startswith("fallback_"))
        integrity = {item["image_id"]: item for item in check_plantvillage_integrity(metadata)}
        self.assertIn("leaf_map_ambiguous", integrity[row["image_id"]]["issues"])

    def test_fallback_leaf_conflict_is_checked_across_classes(self):
        self._add_image("Apple___healthy", "health___newleaf.png", "train", self.pattern)
        self._add_image("Apple___Apple_scab", "scab___newleaf.png", "test", self.pattern)
        self._write_manifests()
        metadata = build_plantvillage_metadata(self.pv_root, self.hf_root)
        selected = [row for row in metadata if row["leaf_id"] == "fallback_newleaf"]
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(row["leaf_split_conflict"] for row in selected))
        integrity = check_plantvillage_integrity(metadata)
        clean, _, _ = build_clean_index(metadata, integrity, [])
        self.assertFalse({row["image_id"] for row in selected} & {row["image_id"] for row in clean})

    def test_leaf_figure_shows_the_distribution_of_image_counts_by_class(self):
        import matplotlib.pyplot as plt

        groups = [
            {"label": "A", "leaf_id": "a1", "leaf_id_source": "official_leaf_map", "image_count": 1, "is_multi_image_leaf": False},
            {"label": "A", "leaf_id": "a2", "leaf_id_source": "official_leaf_map", "image_count": 3, "is_multi_image_leaf": True},
            {"label": "B", "leaf_id": "b1", "leaf_id_source": "official_leaf_map", "image_count": 2, "is_multi_image_leaf": True},
            {"label": "B", "leaf_id": "b2", "leaf_id_source": "official_leaf_map", "image_count": 2, "is_multi_image_leaf": True},
            {"label": "A", "leaf_id": "a3", "leaf_id_source": "filename_fallback", "image_count": 2, "is_multi_image_leaf": True},
            {"label": "B", "leaf_id": "b3", "leaf_id_source": "filename_fallback", "image_count": 1, "is_multi_image_leaf": False},
        ]
        before = set(plt.get_fignums())
        try:
            with mock.patch.object(plt, "close"):
                _write_figures([], groups, [], self.root / "figures")
            created = sorted(set(plt.get_fignums()) - before)
            leaf_figure = plt.figure(created[1])
            official, fallback = leaf_figure.axes[:2]
            np.testing.assert_array_equal(np.ma.filled(official.images[0].get_array(), 0), [[1, 0, 1], [0, 2, 0]])
            np.testing.assert_array_equal(np.ma.filled(fallback.images[0].get_array(), 0), [[0, 1, 0], [1, 0, 0]])
            self.assertIn("images per leaf", official.get_xlabel().lower())
            self.assertIn("fallback", fallback.get_title().lower())
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)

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
        orphan = self.raw_root / "segmented" / "Apple___healthy" / "orphan_final_masked.jpg"
        self.pattern.save(orphan, format="JPEG")
        self._move_manifest_entry_to_test("grayscale", "Apple___healthy/health___near_a.png")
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
            "plantdoc_integrity", "pairing_review", "split_issues",
        }
        self.assertTrue(expected.issubset(paths))
        self.assertTrue(all(path.is_file() for path in paths.values()))
        self.assertTrue((out_figures / "fig12_leaf_groups.png").is_file())
        self.assertTrue((out_figures / "fig13_quality.png").is_file())
        self.assertTrue((out_figures / "fig11_duplicates.png").is_file())
        with paths["metadata"].open(encoding="utf-8-sig", newline="") as source:
            metadata_rows = list(csv.DictReader(source))
        self.assertEqual(len(metadata_rows), len(self.items))
        with paths["pairing_review"].open(encoding="utf-8-sig", newline="") as source:
            pairing = list(csv.DictReader(source))
        self.assertTrue(any(row["match_status"] == "missing" and row["version"] == "grayscale" for row in pairing))
        self.assertTrue(any(row["match_status"] == "unpaired_version_file" and row["version_path"].endswith(orphan.name) for row in pairing))
        with paths["split_issues"].open(encoding="utf-8-sig", newline="") as source:
            split_issues = list(csv.DictReader(source))
        self.assertTrue(any(row["color_path"].endswith("health___near_a.png") and "version_split_manifest_mismatch" in row["issues"] for row in split_issues))


if __name__ == "__main__":
    unittest.main()