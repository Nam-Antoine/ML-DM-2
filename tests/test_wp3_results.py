"""WP3 results (src.wp3_report), the lab-to-field test (src.wp3_lab_to_field) and their use in WP5."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import src.config
import src.wp3_lab_to_field as lab
import src.wp3_report as report
from src.config import CLASSES
from src.wp5_data import FeatureAlignmentError, load_features
from src.wp5_eval import outer_jobs
from src.wp5_models import make_pipeline


def test_border_pixels_are_the_8_points_only(synthetic_dir):
    X, columns = load_features("border_pixels", synthetic_dir.features)
    assert X.shape[1] == 24 and all(c.startswith("bg_border_") for c in columns)
    assert load_features("background", synthetic_dir.features)[0].shape[1] == 36


def test_one_forest_at_a_time():
    assert outer_jobs(make_pipeline("forest")) == 1 and outer_jobs(make_pipeline("bagging")) == 1
    assert outer_jobs(RandomForestClassifier()) == 1
    assert outer_jobs(make_pipeline("knn")) == -1


def test_without_clahe_replaces_only_the_lightness_features():
    leaf = pd.DataFrame({"col_lab_mean_l": [1.0], "col_lab_mean_a": [2.0], "les_mean_lab_l": [3.0]})
    lightness = pd.DataFrame({f"leaf_{c}": [9.0] for c in report.LIGHTNESS_LEAF})
    out = report.without_clahe(leaf, lightness)
    assert out.iloc[0].tolist() == [9.0, 2.0, 9.0] and leaf.iloc[0].tolist() == [1.0, 2.0, 3.0]


def test_border_shares(tmp_path):
    import cv2

    image = np.full((256, 256, 3), 128, np.uint8)
    image[:, :128] = (40, 150, 40)  # the left half is green: 3 of the 8 points, and half of the frame
    cv2.imwrite(str(tmp_path / "half.png"), image)
    points, frame = report._border_shares(tmp_path / "half.png")
    assert points == pytest.approx(3 / 8) and frame == pytest.approx(0.5)


# --- T3.9 ---------------------------------------------------------------------------------------

FOLDERS = {"scab": "Apple___Apple_scab", "rust": "Corn_(maize)___Common_rust_", "leaf": None}


@pytest.fixture
def field(synthetic_dir, out_dirs, monkeypatch, tmp_path):
    """PlantDoc: 5 images of each folder of FOLDERS, copies of PlantVillage rows of the right class."""
    monkeypatch.setattr(src.config, "FEATURES", synthetic_dir.features)
    monkeypatch.setattr(src.config, "DATA", synthetic_dir.data)
    mapping = tmp_path / "mapping.csv"
    monkeypatch.setattr(src.config, "PLANTDOC_MAPPING_CSV", mapping)
    pd.DataFrame({"plantdoc_class": list(FOLDERS), "candidate_target_label": list(FOLDERS.values()),
                  "mapping_status": ["pending_greg", "pending_greg", "unmapped_pending_greg"]}).to_csv(mapping, index=False)
    names = np.repeat(list(FOLDERS), 5)
    pd.DataFrame({"image_id": np.arange(15), "plantdoc_class": names}).to_csv(
        synthetic_dir.data / "plantdoc_metadata.csv", index=False)
    source = np.concatenate([20 * CLASSES.index(FOLDERS[f] or CLASSES[-1]) + np.arange(5) for f in FOLDERS])
    leaf = pd.read_parquet(synthetic_dir.features / "hc_leaf.parquet").iloc[source]
    leaf[leaf.columns[::-1]].to_parquet(synthetic_dir.features / "hc_leaf_plantdoc.parquet", index=False)
    np.save(synthetic_dir.features / "vgg16_plantdoc.npy", np.load(synthetic_dir.features / "vgg16_color.npy")[source])
    out_dirs.results.mkdir(parents=True)
    pd.DataFrame({"model": ["forest", "linear_svm"], "cv_mean": [0.9, 0.8], "split_version": "t1.6",
                  "best_params": [json.dumps({"clf__n_estimators": 20}), json.dumps({"clf__C": 1})]}
                 ).to_csv(out_dirs.results / "wp5_classifiers.csv", index=False)
    return synthetic_dir, out_dirs, mapping


def test_lab_to_field_rows(field):
    _, out, _ = field
    table, classes = lab.run_lab_to_field()
    assert len(table) == 2 * 2 * 2 * 2 and (table.mapping == "candidate, not approved yet").all()
    plantdoc = table[table.domain == "plantdoc"]
    assert (plantdoc.n_images == 10).all() and (plantdoc.n_test_classes == 2).all()  # the unmapped folder is left out
    assert set(table.loc[table.train_classes == "shared", "n_train_classes"]) == {2}
    assert set(table.loc[table.train_classes == "all", "n_train_classes"]) == {38}
    shared = plantdoc[(plantdoc.train_classes == "shared") & (plantdoc.feature_set == "hc_leaf")]
    assert (shared.accuracy > 0.9).all()  # copies of the lab images: the reversed columns were put back in order
    lab_rows = table[table.domain == "plantvillage"].reset_index(drop=True)
    field_rows = plantdoc.reset_index(drop=True)
    np.testing.assert_allclose(field_rows.accuracy_drop, lab_rows.accuracy - field_rows.accuracy)
    assert (classes.groupby(["feature_set", "model", "train_classes", "domain"]).size() == 2).all()
    assert (out.results / "wp3_lab_to_field_classes.csv").exists() and (out.figures / "fig34_lab_to_field.png").exists()


def test_only_approved_rows_count_once_greg_has_approved_some(field):
    _, _, mapping = field
    rows = pd.read_csv(mapping)
    rows.loc[0, "mapping_status"] = "greg_approved"
    rows.to_csv(mapping, index=False)
    y, state = lab.plantdoc_labels()
    assert state == "approved" and y.tolist() == [CLASSES.index("Apple___Apple_scab")] * 5 + [-1] * 10


def test_shifted_plantdoc_features_are_rejected(field):
    dirs, _, _ = field
    X = np.load(dirs.features / "vgg16_plantdoc.npy")
    np.save(dirs.features / "vgg16_plantdoc.npy", np.vstack([X[:1], X]))
    with pytest.raises(FeatureAlignmentError):
        lab.run_lab_to_field()
