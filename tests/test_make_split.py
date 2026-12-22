"""Tests of the T1.6 split on a small synthetic index."""
import numpy as np
import pandas as pd
import pytest

from src import config, make_split

N_PER_CLASS = 50
CLASSES = ("Apple___healthy", "Corn___rust")


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("DATA", "RESULTS", "FEATURES"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
        (tmp_path / name.lower()).mkdir()
    n = N_PER_CLASS * len(CLASSES)
    label = np.repeat(CLASSES, N_PER_CLASS)
    ids = [f"id{(i * 37) % n:03d}" for i in range(n)]  # WP1 ids are not in row order
    pd.DataFrame({"image_id": ids, "color_path": [f"{c}/{i:03d}.jpg" for i, c in enumerate(label)], "label": label,
                  }).to_csv(config.RESULTS / "wp1_quality.csv", index=False, encoding="utf-8-sig")
    pairs = [  # row a, row b, type, pHash distance, dHash distance
        (1, 0, "exact", 0, 0),
        (2, 3, "perceptual_candidate", 8, 8), (3, 4, "perceptual_candidate", 2, 6),
        (5, 6, "perceptual_candidate", 2, 9),    # only one hash is close
        (7, 60, "perceptual_candidate", 0, 0),   # two classes
    ]
    pd.DataFrame([{"image_a_id": ids[a], "image_b_id": ids[b], "label_a": label[a], "label_b": label[b],
                   "pair_type": t, "phash_hamming": p, "dhash_hamming": d} for a, b, t, p, d in pairs]
                 ).to_csv(config.RESULTS / "wp1_duplicates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"image_id": [ids[10], ids[11]],
                  "removal_rule": ["invalid_color_image", "leaf_group_train_test_leakage"]}
                 ).to_csv(config.RESULTS / "wp1_cleaning_exclusions.csv", index=False, encoding="utf-8-sig")
    return tmp_path


def run():
    make_split.main()
    return pd.read_csv(config.DATA / "split.csv"), pd.read_csv(config.DATA / "subset_index.csv")


def test_rows_and_groups(project):
    split, _ = run()
    # Row 1 is a copy of row 0 and row 10 is not valid. Row 11 stays: its rule uses the leaf map.
    assert set(range(100)) - set(split["image_id"]) == {1, 10}
    group = split.set_index("image_id")["group_id"]
    assert group[2] == group[3] == group[4]
    assert group[5] != group[6] and group[7] != group[60]
    assert (split.groupby("group_id")["split"].nunique() == 1).all()


def test_split_is_stratified_and_repeatable(project):
    split, subset = run()
    test = split[split["split"] == "test"]["image_id"]
    assert abs((test < 50).sum() - 10) <= 2 and abs((test >= 50).sum() - 10) <= 2
    again, subset_again = run()
    pd.testing.assert_frame_equal(split, again)
    pd.testing.assert_frame_equal(subset, subset_again)


def test_subset_is_in_train(project, monkeypatch):
    monkeypatch.setattr(make_split, "PER_CLASS", 20)
    split, subset = run()
    assert set(subset["image_id"]) <= set(split.loc[split["split"] == "train", "image_id"])
    assert (subset["label"].value_counts() == 20).all()


def test_labels_must_match_the_features(project):
    np.save(config.FEATURES / "class_labels.npy", np.repeat(CLASSES[::-1], N_PER_CLASS))
    with pytest.raises(ValueError, match="same rows"):
        run()
