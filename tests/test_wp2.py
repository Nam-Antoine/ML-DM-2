"""WP2 statistics on small cases with a known answer."""
import cv2
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

import src.wp2 as wp2


def test_imbalance():
    ratio, entropy = wp2.imbalance([10, 10, 10])
    assert ratio == 1 and entropy == pytest.approx(1)
    assert wp2.imbalance([30, 10])[0] == 3 and wp2.imbalance([30, 10])[1] < 1


def test_pixel_statistics_of_two_flat_regions(tmp_path):
    image = np.full((64, 64, 3), 128, np.uint8)
    image[16:48, 16:48] = (30, 160, 40)
    cv2.imwrite(str(tmp_path / "leaf.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    sums, hue = wp2.pixel_sums(tmp_path / "leaf.png")
    leaf, background = (wp2.region_stats(s) for s in sums)
    assert sums[0, 0] == 32 * 32 and hue.sum() == 32 * 32
    assert (leaf["r_mean"], leaf["g_mean"], leaf["b_mean"]) == (30, 160, 40) and leaf["g_var"] == pytest.approx(0, abs=1e-6)
    assert background["r_mean"] == 128 and background["a_mean"] == pytest.approx(0, abs=0.1)


def test_circular_hue_mean_does_not_average_to_the_opposite_colour():
    total = np.zeros(21)
    total[0] = 2  # two reds: 10 and 350 degrees
    angles = np.deg2rad([10, 350])
    total[19], total[20] = np.cos(angles).sum(), np.sin(angles).sum()
    hue = wp2.region_stats(total)["h_mean_deg"]
    assert min(hue, 360 - hue) == pytest.approx(0, abs=1e-6)


def test_cliffs_delta():
    assert wp2.cliffs_delta([4, 5, 6], [1, 2, 3])[0] == 1
    assert wp2.cliffs_delta([1, 2, 3], [4, 5, 6])[0] == -1
    assert wp2.cliffs_delta([1, 2, 3], [1, 2, 3])[0] == 0
    assert [wp2.magnitude(v) for v in (0.1, -0.2, 0.4, -0.9)] == ["negligible", "small", "medium", "large"]


def test_pca_by_hand_equals_sklearn():
    X = np.random.default_rng(0).normal(size=(200, 6)) @ np.random.default_rng(1).normal(size=(6, 6)) + 3
    mean, values, vectors = wp2.pca_fit(X)
    reference = PCA().fit(X)
    assert values / values.sum() == pytest.approx(reference.explained_variance_ratio_)
    assert np.abs((vectors * reference.components_.T).sum(axis=0)) == pytest.approx(np.ones(6))
    cov = np.cov(((X - mean) @ vectors).T, bias=True)
    assert np.allclose(cov, np.diag(values), atol=1e-9)
    assert wp2.n_components(np.array([5.0, 3, 1, 1]), 0.8) == 2 and wp2.n_components(np.array([5.0, 3, 1, 1]), 0.85) == 3


def test_feature_checks():
    X = pd.DataFrame({"col_a": np.r_[np.zeros(9999), 1], "tex_b": np.arange(10000.0), "les_c": np.arange(10000) % 2})
    out = wp2.feature_checks(X).set_index("feature")
    assert out["near_constant"].tolist() == [True, False, False]
    assert out["almost_only_unique"].tolist() == [False, True, False]


def test_neighbour_agreement_ignores_near_duplicates():
    X = np.array([[0.0], [0.01], [1.0], [1.01]])
    labels = np.array(["a", "a", "b", "b"])
    assert wp2.neighbour_agreement(X, labels, np.arange(4), k=1) == 1
    assert wp2.neighbour_agreement(X, labels, np.array([0, 0, 1, 1]), k=1) == 0


def test_balanced_rows_have_the_same_classes():
    y_lab, y_field = np.repeat([0, 1, 2], [50, 5, 9]), np.repeat([0, 1, -1], [8, 20, 4])
    lab, field = wp2.balanced_rows(y_lab, y_field)
    assert np.bincount(y_lab[lab]).tolist() == np.bincount(y_field[field]).tolist() == [8, 5]


def test_shift_table_and_domain_classifier():
    rng = np.random.default_rng(0)
    lab = pd.DataFrame({"col_x": rng.normal(0, 1, 300), "tex_y": rng.normal(0, 1, 300)})
    field = pd.DataFrame({"col_x": rng.normal(4, 1, 300), "tex_y": rng.normal(0, 1, 300)})
    out = wp2.shift_table(lab, field)
    assert out["feature"][0] == "col_x" and out["smd"][0] == pytest.approx(4, abs=0.4) and abs(out["smd"][1]) < 0.3
    domain = np.repeat([0, 1], 300)
    X = np.vstack([lab, field])
    assert ((wp2.domain_scores(X, domain, np.arange(600)) > 0) == domain).mean() > 0.95
    assert abs(((wp2.domain_scores(X[:, 1:], domain, np.arange(600)) > 0) == domain).mean() - 0.5) < 0.1


def test_background_colour_and_kruskal():
    colour = wp2.background_colour([[255, 0, 0], [0, 0, 255], [128, 128, 128]])
    assert colour["hue"][:2].tolist() == [0, 240] and colour["saturation"][2] == 0
    labels = np.repeat([0, 1], 50)
    assert wp2.kruskal(np.r_[np.arange(50.0), np.arange(100.0, 150)], labels)[2] > 0.7


def test_plantdoc_copies():
    meta = pd.DataFrame({"image_id": range(5), "plantdoc_class": ["a", "b", "a", "a", "c"]})
    out = wp2.plantdoc_copies(meta, ["x", "x", "y", "y", "z"])
    assert out["image_ids"].tolist() == ["0 1", "2 3"] and out["label_conflict"].tolist() == [True, False]


def test_shift_by_size():
    lab, field = pd.DataFrame({"f": np.zeros(40)}), pd.DataFrame({"f": np.r_[np.zeros(20), np.ones(20)]})
    out = wp2.shift_by_size(lab, field, np.arange(40), ["f"])
    assert out["ks"].tolist() == [0, 0, 1, 1]
