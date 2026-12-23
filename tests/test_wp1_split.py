"""Synthetic checks for the image groups, the 80/20 split and PV-Sub (T1.4, T1.6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, plotting, wp1_split, wp4, wp5_data
from src.wp1_split import class_trees, cut_groups, embed, make_pv_sub, make_split, review_pairs

CLASSES = ("Apple___Apple_scab", "Apple___healthy", "Tomato___healthy")
SHOTS = 3  # photos of the same leaf


def fake_vgg(n_leaves: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n_leaves leaves per class, SHOTS close vectors per leaf. Returns vectors, labels, true leaf.

    More leaves than PCA components, as in the real data: otherwise the whitening amplifies pure noise.
    """
    rng = np.random.default_rng(seed)
    leaves = np.abs(rng.normal(size=(len(CLASSES) * n_leaves, 512)))
    leaf = np.repeat(np.arange(len(leaves)), SHOTS)
    vgg = np.abs(leaves[leaf] + rng.normal(scale=0.05, size=(len(leaf), 512)))
    return vgg.astype(np.float32), np.asarray(CLASSES)[leaf // n_leaves], leaf


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("DATA", "FEATURES", "RESULTS", "FIGURES"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(config, name, folder)
    monkeypatch.setattr(plotting, "FIGURES", tmp_path / "figures")
    vgg, labels, leaf = fake_vgg()
    np.save(tmp_path / "features" / "vgg16_color.npy", vgg)
    np.save(tmp_path / "features" / "vgg16_color_index.npy", np.arange(len(vgg)))
    np.save(tmp_path / "features" / "class_labels.npy", labels)
    metadata = pd.DataFrame({"image_id": np.arange(len(vgg)), "label": labels, "color_path": "missing.jpg"})
    metadata.to_csv(tmp_path / "data" / "metadata.csv", index=False)
    metadata.drop(index=[0, 301]).to_csv(tmp_path / "data" / "clean_index.csv", index=False)
    return tmp_path


def test_groups_recover_the_shots_of_each_leaf_and_never_mix_classes():
    vgg, labels, leaf = fake_vgg()
    groups = cut_groups(class_trees(embed(vgg), labels), len(labels), threshold=0.5)
    pairs = pd.DataFrame({"group": groups, "leaf": leaf}).drop_duplicates()
    assert len(pairs) == pairs["group"].nunique() == pairs["leaf"].nunique() == 300
    assert pd.DataFrame({"group": groups, "label": labels}).groupby("group")["label"].nunique().max() == 1


def test_a_larger_threshold_never_splits_a_group():
    vgg, labels, _ = fake_vgg()
    trees = class_trees(embed(vgg), labels)
    counts = [len(np.unique(cut_groups(trees, len(labels), t))) for t in (0.0, 0.3, 0.6, 0.9, 2.1)]
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] == len(CLASSES)


def test_a_class_with_one_image_is_its_own_group():
    vgg, labels, _ = fake_vgg()
    keep = np.r_[0, np.arange(300, 900)]
    groups = cut_groups(class_trees(embed(vgg[keep]), labels[keep]), len(keep), threshold=0.5)
    assert (groups == groups[0]).sum() == 1


def test_split_is_80_20_by_class_with_each_group_on_one_side():
    _, labels, leaf = fake_vgg()
    split = make_split(labels, leaf)
    frame = pd.DataFrame({"label": labels, "group": leaf, "split": split})
    assert frame.groupby("group")["split"].nunique().max() == 1
    share = (frame["split"] == "test").groupby(frame["label"]).mean()
    assert share.between(0.15, 0.25).all()
    np.testing.assert_array_equal(split, make_split(labels, leaf))


def test_pv_sub_holds_train_rows_only_and_is_capped():
    labels = np.repeat(CLASSES, (10, 4, 8))
    split = np.asarray(["train", "test"] * 11)
    sub = make_pv_sub(labels, split, per_class=3)
    assert (split[sub] == "train").all()
    assert pd.Series(labels[sub]).value_counts().to_dict() == {CLASSES[0]: 3, CLASSES[1]: 2, CLASSES[2]: 3}
    np.testing.assert_array_equal(sub, make_pv_sub(labels, split, per_class=3))


def test_review_pairs_reach_the_requested_number_when_a_distance_bin_is_nearly_empty():
    distances = np.r_[0.05, np.linspace(0.41, 0.99, 98)]  # one close merge, all the others far away
    left = np.r_[0, np.arange(100, 198)]
    tree = np.c_[left, np.arange(1, 100), distances, np.arange(2, 101)]
    pairs = review_pairs({"a": (np.arange(100), tree)}, n_pairs=50)
    assert len(pairs) == 50
    assert not pairs.duplicated(["row_a", "row_b"]).any()
    assert pairs["merge_distance"].min() == 0.05


def test_review_pairs_cover_the_distance_range_and_stay_in_one_class():
    vgg, labels, _ = fake_vgg()
    pairs = review_pairs(class_trees(embed(vgg), labels), n_pairs=20)
    assert 0 < len(pairs) <= 20
    assert pairs["merge_distance"].is_monotonic_increasing
    assert (labels[pairs["row_a"]] == labels[pairs["row_b"]]).all()
    assert (pairs["row_a"] != pairs["row_b"]).all()


def test_build_writes_the_split_that_wp4_and_wp5_read(project):
    wp1_split.main(["build", "--threshold", "0.5"])
    split = pd.read_csv(project / "data" / "split.csv")
    assert list(split.columns) == ["image_id", "split", "group_id"]
    assert set(split["image_id"]) == set(range(900)) - {0, 301}  # rows removed by the cleaning stay out

    y = wp5_data.load_labels(project / "features")
    loaded = wp5_data.load_split(y, project / "data")
    assert loaded.version == "t1.6"
    assert set(wp5_data.load_pv_sub(loaded, y, project / "data")) <= set(loaded.train_idx)
    assert wp4.load().official

    summary = pd.read_csv(project / "results" / "wp1_dup_groups.csv")
    assert summary["threshold"].eq(0.5).all()
    total = summary.set_index("label").loc["__ALL__"]
    assert total["images"] == 898 == total["train_images"] + total["test_images"]
    assert (project / "figures" / "fig12_dup_groups.png").is_file()


def test_build_requires_a_threshold_chosen_by_a_person(project, capsys):
    with pytest.raises(SystemExit):
        wp1_split.main(["build"])
    assert "--threshold" in capsys.readouterr().err


def test_build_warns_when_a_group_unbalances_a_class(project, capsys, monkeypatch):
    def one_giant_group(trees, n_rows, threshold):
        groups = np.arange(n_rows)
        groups[:250] = 0  # most of the first class
        return groups

    monkeypatch.setattr(wp1_split, "cut_groups", one_giant_group)
    wp1_split.main(["build", "--threshold", "0.5"])
    out = capsys.readouterr().out
    assert f"WARNING {CLASSES[0]}" in out
    assert CLASSES[1] not in out


@pytest.mark.parametrize("problem, message", [
    ("missing", "vgg16_color.npy"), ("short", "898 rows"), ("order", "row order"),
])
def test_unusable_vgg16_file_stops_before_anything_is_written(project, capsys, problem, message):
    path = project / "features" / "vgg16_color.npy"
    if problem == "missing":
        path.unlink()
    elif problem == "short":
        np.save(path, np.load(path)[:898])
    else:
        np.save(project / "features" / "vgg16_color_index.npy", np.arange(900)[::-1])
    with pytest.raises(SystemExit):
        wp1_split.main(["build", "--threshold", "0.5"])
    assert message in capsys.readouterr().err
    assert not (project / "data" / "split.csv").exists()


def test_review_never_overwrites_a_human_judgment(project, capsys):
    wp1_split.main(["review"])
    path = project / "results" / "wp1_group_review.csv"
    assert (project / "data" / "wp1_group_review.png").is_file()
    assert (project / "results" / "wp1_dup_groups_by_threshold.csv").is_file()
    review = pd.read_csv(path)
    review["same_leaf"] = review["same_leaf"].astype(object)
    review.loc[0, "same_leaf"] = "yes"
    review.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        wp1_split.main(["review"])
    assert "same_leaf" in capsys.readouterr().err
    assert pd.read_csv(path).loc[0, "same_leaf"] == "yes"
