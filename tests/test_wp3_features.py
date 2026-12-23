"""WP3: row alignment of the VGG16 files with the image index (README §2.3, rule 5)."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

import src.vgg16_features as vgg


def _image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((16, 16, 3), value, np.uint8))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Two images; the segmented folder also holds a file that is not in the index, sorted first."""
    data = tmp_path / "data"
    raw = data / "raw" / "plantvillage" / "raw"
    rows = []
    for i, stem in enumerate(("b", "c")):
        names = {"color": f"{stem}.jpg", "grayscale": f"{stem}.jpg", "segmented": f"{stem}_final_masked.jpg"}
        for version, name in names.items():
            _image(raw / version / "Apple___healthy" / name, 60 * (i + 1))
        rows.append({"image_id": i} | {f"{v}_path": (raw / v / "Apple___healthy" / n).relative_to(tmp_path).as_posix()
                                       for v, n in names.items()})
    _image(raw / "segmented" / "Apple___healthy" / "a_extra.jpg", 250)
    pd.DataFrame(rows).to_csv(data / "metadata.csv", index=False)
    plantdoc = data / "raw" / "plantdoc" / "PlantDoc-Dataset"
    _image(plantdoc / "PlantDoc_Examples.png", 250)
    _image(plantdoc / "test" / "Apple leaf" / "x.jpg", 60)
    pd.DataFrame([{"image_id": 0, "path": (plantdoc / "test" / "Apple leaf" / "x.jpg").relative_to(tmp_path).as_posix()}]
                 ).to_csv(data / "plantdoc_metadata.csv", index=False)
    monkeypatch.setattr(vgg, "ROOT", tmp_path)
    monkeypatch.setattr(vgg, "DATA", data)
    monkeypatch.setattr(vgg, "FEATURES", tmp_path / "features")
    return tmp_path


def test_segmented_rows_follow_the_index_not_the_folder(project):
    names = [p.name for p in vgg.index_paths("plantvillage", "segmented")]
    assert names == ["b_final_masked.jpg", "c_final_masked.jpg"]


def test_plantdoc_rows_leave_out_the_example_picture(project):
    assert [p.name for p in vgg.index_paths("plantdoc")] == ["x.jpg"]


def test_index_must_be_the_row_number(project):
    path = project / "data" / "metadata.csv"
    pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="row number"):
        vgg.index_paths("plantvillage", "color")


class _MeanColor:
    """Stands in for VGG16: one value per image, its mean gray level."""

    def extract_batch(self, images):
        return np.asarray([[image.mean()] for image in images], dtype=np.float32)


def test_row_i_of_the_file_is_image_i(project, monkeypatch):
    monkeypatch.setattr(vgg, "VGG16Extractor", _MeanColor)
    features, index = vgg.extract_paths(vgg.index_paths("plantvillage", "segmented"), "vgg16_segmented", batch=1)
    assert np.allclose(np.load(features).ravel(), [60, 120], atol=2)
    assert np.load(index).tolist() == [0, 1]


def test_an_unreadable_image_stops_the_extraction(project, monkeypatch):
    monkeypatch.setattr(vgg, "VGG16Extractor", _MeanColor)
    paths = vgg.index_paths("plantvillage", "color")
    paths[1].write_bytes(b"not an image")
    with pytest.raises(OSError, match="c.jpg"):
        vgg.extract_paths(paths, "vgg16_color")


# --- T3.4: handcrafted features -----------------------------------------------------------------

import src.build_features as build
import src.features as features


def _leaf_image(size: int = 256, seed: int = 0) -> np.ndarray:
    """A noisy green disc with a brown spot on a gray background."""
    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 128, np.uint8)
    y, x = np.ogrid[:size, :size]
    image[(y - size / 2) ** 2 + (x - size / 2) ** 2 < (size / 3) ** 2] = (40, 150, 40)
    image[(y - size / 2) ** 2 + (x - size / 3) ** 2 < (size / 20) ** 2] = (130, 80, 30)
    return np.clip(image + rng.integers(-12, 12, image.shape), 0, 255).astype(np.uint8)


CODEBOOK = np.asarray([[100, 160], [150, 165], [128, 170], [128, 128], [110, 150], [105, 170], [120, 140], [90, 150]],
                      dtype=np.float32)


def test_leaf_texture_ignores_the_background():
    gray = np.random.default_rng(0).integers(0, 256, (64, 64)).astype(np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    changed = np.where(mask, gray, 255 - gray)
    leaf = features.texture_features(gray, mask=mask)
    np.testing.assert_array_equal(leaf, features.texture_features(changed, mask=mask))
    np.testing.assert_allclose(leaf[:12], features.texture_features(gray[16:48, 16:48])[:12], rtol=1e-5)


def test_texture_of_an_empty_mask_is_finite():
    gray = np.full((64, 64), 90, np.uint8)
    assert np.isfinite(features.texture_features(gray, mask=np.zeros((64, 64), bool))[:12]).all()


def test_lightness_features_are_the_only_ones_that_clahe_changes():
    rgb = _leaf_image()
    with_clahe = features.handcrafted_features(rgb, codebook=CODEBOOK)
    without = features.handcrafted_features(rgb, codebook=CODEBOOK, clahe=False)
    mask = features.lab_kmeans_mask(rgb)
    values = features.lightness_features(features.preprocess_rgb(rgb, clahe=False)["lab"], mask, CODEBOOK)
    for new, expected, columns, names in ((with_clahe[0], without[0], build.FULL_COLUMNS, features.LIGHTNESS_FULL),
                                          (with_clahe[1], without[1], build.LEAF_COLUMNS, features.LIGHTNESS_LEAF)):
        replaced = pd.Series(new, index=columns)
        part = values[:3] if len(names) == 3 else values[3:]
        assert not np.allclose(replaced[names], expected[[columns.index(n) for n in names]])
        replaced[names] = part
        np.testing.assert_allclose(replaced, expected, rtol=1e-5)


@pytest.fixture
def small_plantvillage(tmp_path, monkeypatch):
    root = tmp_path / "pv" / "raw" / "color"
    for label in ("Apple___healthy", "Tomato___healthy"):
        for i in range(3):
            (root / label).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / label / f"{i}.png"), _leaf_image(seed=i)[..., ::-1])
    plantdoc = tmp_path / "wide.png"
    cv2.imwrite(str(plantdoc), cv2.resize(_leaf_image(), (600, 300))[..., ::-1])
    (tmp_path / "data").mkdir()
    pd.DataFrame({"image_id": [0], "path": ["wide.png"]}).to_csv(tmp_path / "data" / "plantdoc_metadata.csv", index=False)
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "PV_ROOT", tmp_path / "pv")
    monkeypatch.setattr(build, "DATA", tmp_path / "data")
    monkeypatch.setattr(build, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(build, "BLOCK_SIZE", 4)
    return tmp_path


def test_build_features_writes_aligned_files_and_removes_the_blocks(small_plantvillage):
    out = build.build_features(n_jobs=1)
    assert not (small_plantvillage / "features" / "blocks").exists()
    assert np.load(out["class_labels"]).tolist() == ["Apple___healthy"] * 3 + ["Tomato___healthy"] * 3
    assert np.load(out["hog"]).shape == (6, 1764) and np.load(out["pixels64"]).shape == (6, 12288)
    leaf = pd.read_parquet(out["hc_leaf"])
    one = build.extract_one(4, build.pv_image_paths()[4][1], np.load(out["color_codebook"]))
    np.testing.assert_allclose(leaf.iloc[4], pd.Series(one[3], index=build.LEAF_COLUMNS)[leaf.columns])
    assert build.build_plantdoc_features(n_jobs=1)["hc_leaf"].exists()
    plantdoc = pd.read_parquet(small_plantvillage / "features" / "hc_leaf_plantdoc.parquet")
    assert list(plantdoc.columns) == list(leaf.columns) and len(plantdoc) == 1


def test_an_interrupted_extraction_continues(small_plantvillage, monkeypatch):
    rows = build.pv_image_paths()
    folder = small_plantvillage / "blocks"
    first = build.extract_all(rows, CODEBOOK, folder, n_jobs=1, block_size=2)
    first[1].unlink()
    seen = []
    original = build.extract_one
    monkeypatch.setattr(build, "extract_one", lambda i, *a: seen.append(i) or original(i, *a))
    build.extract_all(rows, CODEBOOK, folder, n_jobs=1, block_size=2)
    assert seen == [2, 3]
    build.extract_all(rows, CODEBOOK + 1, folder, n_jobs=1, block_size=2)  # another codebook: nothing is used again
    assert seen == [2, 3, 0, 1, 2, 3, 4, 5]


def test_plantdoc_images_keep_their_proportions(small_plantvillage):
    rgb = build.read_rgb256(small_plantvillage / "wide.png", fit=True)
    assert rgb.shape == (256, 256, 3)
    with pytest.raises(ValueError, match="256 x 256"):
        build.read_rgb256(small_plantvillage / "wide.png")
