"""Tests of the anomaly and label-noise detectors (T1.8), on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src import wp1_anomalies as wa


def test_dbscan_noise_finds_the_point_far_from_its_class():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.3, (60, 2)), rng.normal(10, 0.3, (60, 2)), [[5.0, 5.0]]])
    y = np.repeat([0, 1], [60, 61])
    noise = wa.dbscan_noise(X, y)
    assert noise[-1]
    assert noise.mean() < 0.2


def test_dbscan_noise_uses_each_class_alone():
    """A point in the middle of the other class is noise for its own class."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.3, (60, 2)), rng.normal(10, 0.3, (60, 2)), [[0.0, 0.0]]])
    y = np.repeat([0, 1], [60, 61])
    assert wa.dbscan_noise(X, y)[-1]


def test_centroid_distance_is_measured_to_the_own_class():
    X = np.array([[0.0, 0], [2, 0], [10, 0], [10, 4]])
    assert wa.centroid_distance(X, np.array([0, 0, 1, 1])) == pytest.approx([1, 1, 2, 2])


def test_top_share_flags_one_percent_of_every_class():
    distance = np.concatenate([np.arange(200.0), 1000 + np.arange(300.0)])
    flags = wa.top_share(distance, np.repeat([0, 1], [200, 300]), share=0.01)
    assert np.flatnonzero(flags).tolist() == [198, 199, 497, 498, 499]


def test_top_share_flags_at_least_one_image_of_a_small_class():
    assert wa.top_share(np.arange(20.0), np.zeros(20, int), share=0.01).sum() == 1


def test_knn_disagreement_counts_the_neighbours_with_another_label():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([1, 0], 0.01, (30, 2)), rng.normal([0, 1], 0.01, (30, 2))])
    y = np.repeat([0, 1], 30)
    y[0] = 1  # a wrong label: its 10 neighbours are all of class 0
    count, other = wa.knn_disagreement(X, y, k=10, block=7)
    assert count[0] == 10 and other[0] == 0
    assert count[1:].max() <= 1
    assert other[40] == -1  # no neighbour disagrees


def test_knn_disagreement_does_not_use_the_length_of_the_vectors():
    X = np.array([[1.0, 0], [100, 1], [0, 1], [1, 100]])
    count, _ = wa.knn_disagreement(X, np.array([0, 0, 1, 1]), k=1)
    assert count.tolist() == [0, 0, 0, 0]


def test_rank_candidates_puts_the_images_of_more_detectors_first():
    df = pd.DataFrame({"image_id": [5, 6, 7, 8], "dbscan_noise": [True, True, False, False],
                       "centroid_flag": [True, False, False, False], "knn_flag": [False, True, True, False],
                       "knn_disagreement": [1, 9, 10, 2], "centroid_ratio": [3.0, 1.0, 1.0, 1.0]})
    ranked = wa.rank_candidates(df)
    assert ranked["image_id"].tolist() == [6, 5, 7]  # image 8 has no flag
    assert ranked["rank"].tolist() == [1, 2, 3]
    assert ranked["n_detectors"].tolist() == [2, 2, 1]


def test_wilson_interval_matches_the_known_values():
    assert wa.wilson(0, 100) == pytest.approx((0.0, 0.0370), abs=1e-4)
    assert wa.wilson(10, 100) == pytest.approx((0.0552, 0.1744), abs=1e-4)


def test_label_noise_keeps_the_two_samples_apart():
    review = pd.DataFrame({"image_id": range(6), "sample": ["candidates"] * 4 + ["random"] * 2,
                           "category": ["mislabelled", "rare symptom", "mislabelled", "lighting or blur",
                                        "label ok", "label ok"]})
    table = wa.label_noise(review).set_index("sample")
    assert table.loc["candidates", ["n_images", "n_mislabelled"]].tolist() == [4, 2]
    assert table.loc["candidates", "rate"] == 0.5
    assert table.loc["random", "n_mislabelled"] == 0
    assert table.loc["random", "ci_low"] == 0
    assert table.loc["random", "ci_high"] > 0.5


def test_label_noise_refuses_an_unknown_category():
    review = pd.DataFrame({"image_id": [1], "sample": ["random"], "category": ["mislabeled"]})
    with pytest.raises(ValueError, match="mislabeled"):
        wa.label_noise(review)


def test_random_sample_leaves_the_candidates_out():
    ids = np.arange(100)
    sample = wa.random_sample(ids, exclude=np.arange(50), n=20)
    assert len(set(sample)) == 20 and min(sample) >= 50
    assert np.array_equal(sample, wa.random_sample(ids, exclude=np.arange(50), n=20))


def test_compare_errors_gives_the_error_share_of_the_flagged_test_images():
    ranked = pd.DataFrame({"image_id": [1, 2, 3, 9], "dbscan_noise": [True, True, False, True],
                           "centroid_flag": [False, True, False, True], "knn_flag": [True, False, True, True]})
    table = wa.compare_errors(ranked, test_ids=np.array([1, 2, 3, 4, 5]), error_ids=np.array([1, 4]), n_first=2)
    table = table.set_index("images")
    assert table.loc["all test images", ["n_test", "n_errors"]].tolist() == [5, 2]
    assert table.loc["dbscan_noise", ["n_test", "n_errors"]].tolist() == [2, 1]  # image 9 is not a test image
    assert table.loc["centroid_flag", "error_share"] == 0
    assert table.loc["first 2", ["n_test", "n_errors"]].tolist() == [2, 1]
    assert table.loc["no detector", ["n_test", "n_errors"]].tolist() == [2, 1]
