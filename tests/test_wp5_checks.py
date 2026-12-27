"""Control checks of the WP5 conclusions (src.wp5_checks)."""
import numpy as np
import pandas as pd
import pytest

import src.wp5_checks as checks
from test_wp3_results import field  # noqa: F401  (fixture: synthetic PlantVillage and PlantDoc)


@pytest.fixture
def table(field):  # noqa: F811
    _, out, _ = field
    return checks.run_checks(n_jobs=1), out


def test_checks_are_saved_as_one_table(table):
    df, out = table
    assert df.check.value_counts().to_dict() == {"same_features": 2, "field": 4, "cv_full_train": 1, "roc_target": 1}
    saved = pd.read_csv(out.results / "wp5_checks.csv")
    assert len(saved) == len(df) and (saved.split_version == "t1.6").all()


def test_same_features_leaves_out_shape_and_lesion(table):
    df, _ = table
    same = df[df.check == "same_features"]
    assert set(same.model) == {"rbf_svm", "linear_svm"}
    assert (same.n_features == 4).all()  # 2 color and 2 texture columns of the 8 synthetic ones, as in hc_full


def test_field_scores_come_from_plantdoc(table):
    df, _ = table
    f = df[(df.check == "field") & (df.measured_on == "plantdoc")].set_index("feature_set")
    assert set(f.index) == {"hc_leaf", "hc_leaf+vgg16_color"} and set(f.n_features) == {8, 24}
    assert (f.accuracy > 0.9).all()  # the synthetic PlantDoc images are copies of the lab images


def test_cv_and_roc_use_the_training_folds(table):
    df, _ = table
    cv = df[df.check == "cv_full_train"].iloc[0]
    assert cv.measured_on == "train folds" and 0 <= cv.macro_f1 <= 1 and cv.macro_f1_std >= 0
    roc = df[df.check == "roc_target"].iloc[0]
    assert roc.tpr_target == 0.99 and 0 <= roc.tpr <= 1 and 0 <= roc.fpr <= 1
    assert np.isnan(cv.tpr) and np.isnan(roc.macro_f1)
