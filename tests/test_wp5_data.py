import numpy as np
import pandas as pd
import pytest

from src.config import CLASSES
from src.wp5_data import (
    FeatureAlignmentError,
    is_healthy,
    load_features,
    load_labels,
    load_pv_sub,
    load_split,
)


def test_load_labels_maps_to_class_ids(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    assert y.dtype == np.int64 and set(y) == set(range(38))


def test_load_labels_rejects_unknown_label(synthetic_dir):
    labels = np.load(synthetic_dir.features / "class_labels.npy")
    labels[0] = "Banana___healthy"
    np.save(synthetic_dir.features / "class_labels.npy", labels)
    with pytest.raises(ValueError, match="Banana"):
        load_labels(synthetic_dir.features)


def test_load_features_family_by_prefix(synthetic_dir):
    X, cols = load_features("lesion", synthetic_dir.features)
    assert X.dtype == np.float32 and cols and all(c.startswith("les_") for c in cols)


def test_load_features_npy_gets_generated_names(synthetic_dir):
    X, cols = load_features("hog", synthetic_dir.features)
    assert X.dtype == np.float32 and X.shape == (760, 50) and cols[0] == "hog_0000"


def test_load_features_rejects_row_mismatch(synthetic_dir):
    np.save(synthetic_dir.features / "vgg16_segmented.npy", np.zeros((761, 16), np.float32))
    with pytest.raises(FeatureAlignmentError, match="761"):
        load_features("vgg16_segmented", synthetic_dir.features)


def test_load_features_rejects_index_not_arange(synthetic_dir):
    np.save(synthetic_dir.features / "vgg16_color_index.npy", np.arange(760)[::-1])
    with pytest.raises(FeatureAlignmentError):
        load_features("vgg16_color", synthetic_dir.features)


def test_empty_family_raises(synthetic_dir):
    df = pd.read_parquet(synthetic_dir.features / "hc_leaf.parquet")
    df.drop(columns=[c for c in df if c.startswith("les_")]).to_parquet(synthetic_dir.features / "hc_leaf.parquet")
    with pytest.raises(ValueError, match="lesion"):
        load_features("lesion", synthetic_dir.features)


def test_unknown_feature_set_raises(synthetic_dir):
    with pytest.raises(ValueError, match="sift"):
        load_features("sift", synthetic_dir.features)


def test_split_from_csv_keeps_groups_on_one_side(synthetic_dir):
    s = load_split(load_labels(synthetic_dir.features), synthetic_dir.data)
    assert s.version == "t1.6"
    assert not set(s.train_idx) & set(s.test_idx)
    assert not set(s.groups[s.train_idx]) & set(s.groups[s.test_idx])


def test_split_rejects_group_on_both_sides(synthetic_dir):
    path = synthetic_dir.data / "split.csv"
    df = pd.read_csv(path)
    df.loc[df.image_id == 0, "split"] = "train"  # image 1 (same group) stays in test
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="group"):
        load_split(load_labels(synthetic_dir.features), synthetic_dir.data)


def _write_metadata(data_dir, y):
    pd.DataFrame({"image_id": np.arange(len(y)), "label": [CLASSES[i] for i in y]}).to_csv(
        data_dir / "metadata.csv", index=False)


def test_split_accepts_metadata_in_feature_order(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    _write_metadata(synthetic_dir.data, y)
    assert load_split(y, synthetic_dir.data).version == "t1.6"


def test_split_rejects_features_in_another_order_than_metadata(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    _write_metadata(synthetic_dir.data, y[::-1])
    with pytest.raises(FeatureAlignmentError, match="metadata.csv"):
        load_split(y, synthetic_dir.data)


def test_split_rejects_metadata_of_another_length(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    _write_metadata(synthetic_dir.data, y[:-1])
    with pytest.raises(FeatureAlignmentError, match="metadata.csv"):
        load_split(y, synthetic_dir.data, allow_provisional=True)


def test_split_missing_requires_opt_in(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split(np.repeat(np.arange(38), 10), tmp_path)


def test_provisional_split_is_marked_and_stratified(tmp_path):
    y = np.repeat(np.arange(38), 10)
    with pytest.warns(UserWarning):
        s = load_split(y, tmp_path, allow_provisional=True)
    assert s.version == "provisional"
    assert np.bincount(y[s.test_idx], minlength=38).tolist() == [2] * 38


def test_pv_sub_caps_classes_and_stays_in_train(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    s = load_split(y, synthetic_dir.data)
    sub = load_pv_sub(s, y, synthetic_dir.data, per_class=5)
    assert set(sub) <= set(s.train_idx) and np.bincount(y[sub]).max() <= 5


def test_pv_sub_from_csv_must_be_in_train(synthetic_dir):
    y = load_labels(synthetic_dir.features)
    s = load_split(y, synthetic_dir.data)
    pd.DataFrame({"image_id": [int(s.test_idx[0])]}).to_csv(synthetic_dir.data / "subset_index.csv", index=False)
    with pytest.raises(ValueError, match="train"):
        load_pv_sub(s, y, synthetic_dir.data)


def test_is_healthy():
    from src.config import CLASS_TO_ID

    y = np.array([CLASS_TO_ID["Apple___healthy"], CLASS_TO_ID["Apple___Black_rot"]])
    assert is_healthy(y).tolist() == [True, False]
