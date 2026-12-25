"""Tests of the WP4 code on small synthetic data. Run: python -m pytest tests/test_wp4.py -q"""
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import davies_bouldin_score, normalized_mutual_info_score, rand_score

from src import config, mining, wp4
from src.config import CLASSES
from src.evaluation import external_metrics, internal_metrics


def test_external_metrics_lecture_example():
    m = external_metrics([1, 1, 1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 1, 2, 2, 2, 3, 3, 3, 3])
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["nmi"] == pytest.approx(0.563, abs=1e-3)
    assert m["rand"] == pytest.approx(0.711, abs=1e-3)
    assert m["jaccard"] == pytest.approx(0.434, abs=1e-3)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y, labels = rng.integers(0, 3, 200), rng.integers(0, 5, 200)
    m = external_metrics(y, labels)
    assert m["nmi"] == pytest.approx(normalized_mutual_info_score(y, labels, average_method="geometric"))
    assert m["rand"] == pytest.approx(rand_score(y, labels))
    i = internal_metrics(X, labels)
    assert i["davies_bouldin"] == pytest.approx(davies_bouldin_score(X, labels))
    assert i["intra_var"] + i["inter_var"] == pytest.approx(((X - X.mean(0)) ** 2).sum(1).mean())


def test_dunn_on_two_segments():
    X = np.array([[0.0, 0], [1, 0], [10, 0], [12, 0]])
    # centroids 0.5 and 11, largest diameter 2
    assert internal_metrics(X, np.array([0, 0, 1, 1]))["dunn"] == pytest.approx(10.5 / 2)


def test_laplacian_score_matches_the_dense_formula():
    rng = np.random.default_rng(1)
    X, k = rng.normal(size=(40, 3)), 5
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    near = np.argsort(d2, axis=1)[:, 1:k + 1]
    A = np.zeros((40, 40), bool)
    A[np.repeat(np.arange(40), k), near.ravel()] = True
    t = d2[A].mean()
    S = np.where(A | A.T, np.exp(-d2 / t), 0)
    D = np.diag(S.sum(1))
    one = np.ones(40)
    expected = []
    for f in X.T:
        f = f - (f @ D @ one) / (one @ D @ one)
        expected.append((f @ (D - S) @ f) / (f @ D @ f))
    assert mining.laplacian_score(X, k) == pytest.approx(expected)


def test_drop_redundant_keeps_the_better_feature():
    assert mining.drop_redundant(["a", "b", "c"], {frozenset(("b", "a"))}) == ["a", "c"]


def test_wrappers_find_the_only_useful_feature():
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1], 60)
    X = rng.normal(size=(120, 4))
    X[:, 2] += 6 * y
    folds = [(np.arange(i % 2, 120, 2), np.arange((i + 1) % 2, 120, 2)) for i in range(2)]
    assert mining.forward_search(X, y, folds, 2)[0] == 2
    order = mining.backward_search(X, y, folds)
    assert order[0] == 2 and sorted(order) == [0, 1, 2, 3]


def test_class_rules_find_a_planted_rule():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"u": rng.random(600), "v": rng.random(600)})
    sick = X["u"].to_numpy() > 2 / 3
    items = mining.discretise(X, mining.tertile_edges(X))
    assert (items.filter(like="u=").sum(axis=1) == 1).all()
    targets = pd.DataFrame({"class=sick": sick, "class=ok": ~sick})
    rules = wp4.prune(mining.class_rules(items, targets))
    best = rules[rules["consequent"] == "class=sick"].iloc[0]
    assert best["antecedent"] == "u=high" and best["confidence"] > 0.97 and best["lift"] > 2.8
    again = mining.score_rule(best, items, targets)
    assert again["confidence_test"] == pytest.approx(best["confidence"])
    assert again["support_test"] == pytest.approx(best["support"])


def test_mantel():
    rng = np.random.default_rng(3)
    A = rng.random((12, 12))
    A = A + A.T
    rho, p = wp4.mantel(A, -A, 99)
    assert rho == pytest.approx(-1) and p == pytest.approx(0.01)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Feature files with 30 images per class, where every column depends on the class."""
    rng = np.random.default_rng(4)
    for name in ("features", "data", "results", "figures"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(config, name.upper(), tmp_path / name)
    y = np.repeat(np.arange(38), 30)
    np.save(tmp_path / "features" / "class_labels.npy", np.array([CLASSES[i] for i in y]))

    def signal(n):
        return rng.random((38, n))[y] + rng.normal(0, 0.1, (len(y), n))

    cols = list(wp4.DESCRIPTORS.values()) + [f"tex_lbp8_{i:02d}" for i in range(10)] + ["col_a", "col_b", "shp_a"]
    leaf = pd.DataFrame(signal(len(cols)), columns=cols).abs()
    leaf["col_b"] = leaf["col_a"] * 2
    leaf.to_parquet(tmp_path / "features" / "hc_leaf.parquet", index=False)
    leaf.filter(regex="col_|tex_").to_parquet(tmp_path / "features" / "hc_full.parquet", index=False)
    np.save(tmp_path / "features" / "vgg16_color.npy", signal(128).astype(np.float32))
    return tmp_path


def test_provisional_split_goes_to_the_ignored_folder(project, monkeypatch):
    monkeypatch.setattr(wp4, "K_RANGE", range(2, 5))
    d = wp4.load()
    assert not d.official and not set(d.train) & set(d.test) and set(d.sub) <= set(d.train)
    wp4.run_reduction(d)
    out = wp4.run_clustering(d)
    assert set(out["space"]) == {"hc", "hc_full", "vgg16"}
    wp4.run_within_crop(d)
    wp4.run_similarity(d)
    wp4.run_rules(d)
    wp4.run_symptoms(d)
    times = wp4.run_timing(d, n_runs=1).set_index("method")["median_time_s"]
    assert (times > 0).all() and {"PCA", "k-means", "DBSCAN", "SOM", "Apriori"} <= set(times.index)
    assert not list((project / "results").glob("*.csv"))
    names = {p.stem for p in (project / "results" / "provisional").glob("*.csv")}
    assert {"wp4_clustering_metrics", "wp4_within_crop", "wp4_rules", "wp4_rules_test", "wp4_rules_vs_symptoms",
            "wp4_timing"} <= names
    assert len(list((project / "figures" / "provisional").glob("fig4*.png"))) == 6


def test_selection_and_official_split(project):
    n = 38 * 30
    test = np.arange(n) % 5 == 0
    pd.DataFrame({"image_id": range(n), "split": np.where(test, "test", "train"), "group_id": range(n)}).to_csv(
        project / "data" / "split.csv", index=False)
    pd.DataFrame({"image_id": np.flatnonzero(~test)}).to_csv(project / "data" / "subset_index.csv", index=False)
    d = wp4.load()
    assert d.official
    scores = wp4.run_selection(d, wrapper_per_class=8)
    top = json.loads((project / "results" / "wp4_selected_features.json").read_text())["top_k"]
    assert set(top) <= set(scores["feature"]) and not {"col_a", "col_b"} <= set(top)


def test_rows_must_match(project):
    pd.read_parquet(project / "features" / "hc_leaf.parquet").iloc[:-1].to_parquet(
        project / "features" / "hc_leaf.parquet", index=False)
    with pytest.raises(ValueError, match="same rows"):
        wp4.load().X
