import json
import time

import numpy as np
import pandas as pd
import pytest

import src.wp5_experiments as wp5_experiments
from src.wp5_experiments import (
    RunConfig,
    best_models,
    estimate_full_fit_s,
    make_tuned,
    run_classifiers,
)
from src.wp5_models import MODELS

# --- Task 5: T5.2, T5.3 -------------------------------------------------------------------------


def test_estimate_full_fit_s():
    assert estimate_full_fit_s(10, 100, 1000) == 1000


def test_run_classifiers_rows_and_files(classified):
    _, out, df = classified
    assert set(df.model) == {"majority", "stratified", *MODELS, "voting"}
    assert (df.split_version == "t1.6-quick").all()  # quick numbers are never official
    assert df.loc[df.model == "knn", "precision_at_10"].notna().all()
    assert df.loc[df.model != "knn", "precision_at_10"].isna().all()
    assert set(df.fit_on) == {"pv_sub"}
    assert set(df.loc[df.model != "voting", "tuned_on"]) == {"pv_sub"}  # the vote itself is not tuned
    assert not (out.results / "wp5_classifiers.csv").exists()
    assert (out.unofficial / "wp5_classifiers.csv").exists()
    assert (out.unofficial / "wp5_classifiers_cv.csv").exists()
    assert (out.unofficial_figures / "fig56_overfitting_ensembles.png").exists()


def test_read_wp5_refuses_a_file_from_another_mode(out_dirs):
    out_dirs.unofficial.mkdir(parents=True)
    pd.DataFrame({"model": ["knn"], "best_params": ["{}"], "cv_mean": [0.9], "split_version": ["provisional-quick"]}
                 ).to_csv(out_dirs.unofficial / "wp5_classifiers.csv", index=False)
    with pytest.raises(ValueError, match="provisional-quick"):
        wp5_experiments.read_wp5("wp5_classifiers", "provisional")


def test_classifiers_learn_the_synthetic_classes(classified):
    _, _, df = classified
    scores = df.set_index("model")["test_macro_f1"]
    assert scores["forest"] > 0.8 and scores["majority"] < 0.1


def test_classifiers_cv_has_every_grid_configuration(classified):
    _, out, _ = classified
    cv = pd.read_csv(out.unofficial / "wp5_classifiers_cv.csv")
    assert (cv.model == "knn").sum() == 20 and (cv.model == "forest").sum() == 6


def test_ensemble_theory_and_tree_depth(classified):
    _, out, _ = classified
    theory = pd.read_csv(out.unofficial / "wp5_ensemble_theory.csv")
    assert theory.n_trees.tolist() == [1, 5, 10, 25, 50, 100, 300]
    assert {"single_tree_error_mean", "binomial_error", "forest_error"} <= set(theory.columns)
    # the course's binomial argument only holds when a single tree is wrong less than half the time
    assert (theory.binomial_valid == (theory.single_tree_error_mean < 0.5)).all()
    depth = pd.read_csv(out.unofficial / "wp5_tree_depth.csv")
    assert len(depth) == 7 and {"max_depth", "train_accuracy", "validation_accuracy"} <= set(depth.columns)


def test_rbf_falls_back_to_2x_pv_sub(synthetic_dir, out_dirs, monkeypatch):
    monkeypatch.setattr(wp5_experiments, "estimate_full_fit_s", lambda *a: 3601.0)
    df = run_classifiers(RunConfig(synthetic_dir.features, synthetic_dir.data), models=("rbf_svm",))
    row = df.set_index("model").loc["rbf_svm"]
    assert row["fit_on"] == "2x_pv_sub" and row["tuned_on"] == "pv_sub"


def test_rbf_fits_full_train_when_fast(synthetic_dir, out_dirs, monkeypatch):
    monkeypatch.setattr(wp5_experiments, "estimate_full_fit_s", lambda *a: 10.0)
    df = run_classifiers(RunConfig(synthetic_dir.features, synthetic_dir.data), models=("rbf_svm", "tree"))
    rows = df.set_index("model")
    assert rows.loc["rbf_svm", "fit_on"] == "train" and rows.loc["tree", "tuned_on"] == "train"
    assert "voting" not in rows.index  # voting needs knn, rbf_svm and forest


def test_provisional_outputs_go_to_provisional_dir(synthetic_dir, out_dirs):
    (synthetic_dir.data / "split.csv").unlink()
    with pytest.warns(UserWarning):
        df = run_classifiers(RunConfig(synthetic_dir.features, synthetic_dir.data, allow_provisional=True,
                                       quick=True), models=("tree",))
    assert (df.split_version == "provisional-quick").all()
    assert (out_dirs.results / "provisional" / "wp5_classifiers.csv").exists()
    assert not (out_dirs.results / "wp5_classifiers.csv").exists()
    assert (out_dirs.figures / "provisional" / "fig56_overfitting_ensembles.png").exists()


def test_best_models_ranked_by_cv_not_test(out_dirs):
    out_dirs.results.mkdir(parents=True)
    pd.DataFrame({"model": ["forest", "knn", "voting", "majority"], "best_params": ["{}"] * 4,
                  "cv_mean": [0.80, 0.90, 0.99, 0.99], "test_macro_f1": [0.95, 0.70, 0.99, 0.99]}
                 ).to_csv(out_dirs.results / "wp5_classifiers.csv", index=False)
    assert [m for m, _ in best_models(2, "t1.6")] == ["knn", "forest"]


def test_make_tuned_applies_params():
    pipe = make_tuned("knn", json.loads('{"clf__metric": "cosine", "clf__n_neighbors": 5}'))
    assert pipe.named_steps["clf"].n_neighbors == 5 and pipe.named_steps["clf"].metric == "cosine"


# --- Task 6: T5.4 -------------------------------------------------------------------------------

def _quick(dirs, **kw):
    return RunConfig(dirs.features, dirs.data, quick=True, **kw)


def test_ablation_notes_missing_topk(classified_env):
    dirs, out = classified_env
    df = wp5_experiments.run_ablation(_quick(dirs))
    topk = df[df.feature_set == "topk"]
    assert len(topk) and (topk.note == "waiting for T4.1").all() and topk.test_macro_f1.isna().all()
    assert (out.unofficial / "wp5_ablation.csv").exists() and (out.unofficial_figures / "fig51_ablation.png").exists()


def test_ablation_uses_wp4_topk(classified_env):
    dirs, out = classified_env
    (out.results / "wp4_selected_features.json").write_text(json.dumps({"top_k": ["col_f0", "tex_f1"]}))
    df = wp5_experiments.run_ablation(_quick(dirs))
    topk = df[df.feature_set == "topk"]
    assert (topk.n_features == 2).all() and topk.test_macro_f1.notna().all()


def test_ablation_feature_sets_and_models(classified_env):
    dirs, _ = classified_env
    df = wp5_experiments.run_ablation(_quick(dirs))
    sets = df[df.experiment == "feature_set"]
    assert set(sets.feature_set) == set(wp5_experiments.ABLATION_SETS)
    assert set(sets.loc[sets.feature_set == "vgg16_color", "model"]) == {"linear_svm"}
    best2 = {m for m, _ in best_models(2, "t1.6-quick")}
    assert set(sets.loc[sets.feature_set == "color", "model"]) == best2
    assert set(sets.loc[sets.feature_set == "hc_leaf+vgg16_color", "model"]) == best2 | {"linear_svm"}
    assert (sets.loc[sets.feature_set == "hc_leaf+vgg16_color", "n_features"] == 8 + 16).all()


def test_ablation_has_nine_normalisation_rows(classified_env):
    dirs, _ = classified_env
    norm = wp5_experiments.run_ablation(_quick(dirs)).query("experiment == 'normalisation'")
    assert len(norm) == 9
    assert set(norm.scaler) == {"none", "minmax", "zscore"} and set(norm.model) == {"knn", "linear_svm", "rbf_svm"}


# --- Task 7: T5.5 -------------------------------------------------------------------------------

def test_leakage_refuses_provisional_split(classified_env):
    dirs, _ = classified_env
    (dirs.data / "split.csv").unlink()
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="T1.3"):
        wp5_experiments.run_leakage(_quick(dirs, allow_provisional=True))


def test_leakage_splits_keep_groups_only_when_grouped():
    y = np.repeat(np.arange(5), 40)
    groups = np.arange(200) // 4
    rows = np.arange(200)
    splits = wp5_experiments.leakage_splits(rows, y, groups, seed=42)
    tr, te = splits["grouped"]
    assert not set(groups[tr]) & set(groups[te])
    tr, te = splits["random"]
    assert len(te) == 40 and set(groups[tr]) & set(groups[te])  # a random split cuts groups


def test_leakage_rows_and_gap(classified_env):
    dirs, out = classified_env
    df = wp5_experiments.run_leakage(_quick(dirs))
    runs = df[df.split_type != "gap"]
    assert len(runs) == 2 * 5 * 2 and set(runs.seed) == {42, 43, 44, 45, 46}
    assert set(runs.model) == {"forest", "knn"}
    assert set(runs.loc[runs.model == "knn", "feature_set"]) == {"vgg16_color"}
    gap = df[df.split_type == "gap"]
    assert len(gap) == 2 and ((gap.ci_low <= gap.gap_mean) & (gap.gap_mean <= gap.ci_high)).all()
    assert (out.unofficial / "wp5_leakage.csv").exists()


# --- Task 8: T5.6 -------------------------------------------------------------------------------

def test_bias_rows(classified_env):
    dirs, out = classified_env
    df = wp5_experiments.run_bias(_quick(dirs))
    assert set(df.part) == {"a", "b"}
    assert set(df.feature_set) == {"border_pixels", "background", "hc_full", "hc_leaf", "vgg16_color", "vgg16_gray", "vgg16_segmented"}
    a = df[df.part == "a"].iloc[0]
    assert a.model == "forest" and a.chance == pytest.approx(1 / 38) and a.noyan_accuracy == 0.49
    assert df.test_accuracy.notna().all()
    assert set(df.loc[df.feature_set.str.startswith("vgg16"), "model"]) == {"linear_svm"}
    assert (out.unofficial / "wp5_bias.csv").exists() and (out.unofficial_figures / "fig52_bias.png").exists()


def test_bias_notes_misaligned_set(classified_env):
    dirs, _ = classified_env
    np.save(dirs.features / "vgg16_segmented.npy", np.zeros((761, 16), np.float32))
    df = wp5_experiments.run_bias(_quick(dirs))
    seg = df[df.feature_set == "vgg16_segmented"].iloc[0]
    assert seg.note.startswith("misaligned:") and np.isnan(seg.test_accuracy)
    assert df[df.feature_set != "vgg16_segmented"].test_accuracy.notna().all()


# --- Task 9: T5.7 -------------------------------------------------------------------------------

def test_roc_handles_models_without_proba(classified_env):
    dirs, _ = classified_env
    auc = wp5_experiments.run_roc(_quick(dirs), models=["perceptron", "linear_svm"])
    assert set(auc.model) == {"perceptron", "linear_svm"} and auc["auc"].between(0, 1).all()


def test_roc_outputs(classified_env):
    dirs, out = classified_env
    auc = wp5_experiments.run_roc(_quick(dirs))
    assert [m for m, _ in best_models(4, "t1.6-quick")] == auc.model.tolist()
    assert (auc.tpr_target == 0.95).all() and auc.fpr_test_at_threshold.between(0, 1).all()
    roc = pd.read_csv(out.unofficial / "wp5_binary_roc.csv")
    for _, curve in roc.groupby("model"):
        assert curve.fpr.is_monotonic_increasing and curve.tpr.is_monotonic_increasing
    assert (out.unofficial / "wp5_binary_auc.csv").exists() and (out.unofficial_figures / "fig53_roc.png").exists()


def test_roc_threshold_does_not_depend_on_test_rows(classified_env):
    dirs, _ = classified_env
    before = wp5_experiments.run_roc(_quick(dirs), models=["linear_svm"]).iloc[0]
    split = pd.read_csv(dirs.data / "split.csv")
    test_rows = split.loc[split.split == "test", "image_id"].to_numpy()
    df = pd.read_parquet(dirs.features / "hc_leaf.parquet")
    df.iloc[test_rows] = np.random.default_rng(3).normal(size=(len(test_rows), df.shape[1]))
    df.to_parquet(dirs.features / "hc_leaf.parquet", index=False)
    after = wp5_experiments.run_roc(_quick(dirs), models=["linear_svm"]).iloc[0]
    assert after.threshold_at_tpr_target == pytest.approx(before.threshold_at_tpr_target)
    assert 0 <= after.tpr_test_at_threshold <= 1 and 0 <= after.fpr_test_at_threshold <= 1


def test_roc_positive_class_is_diseased(classified_env):
    dirs, _ = classified_env
    auc = wp5_experiments.run_roc(_quick(dirs), models=["forest"])
    assert auc["auc"].iloc[0] > 0.5  # scores rank diseased leaves above healthy ones


# --- Task 10: T5.8, T5.9 ------------------------------------------------------------------------

def test_pareto_front():
    f1, t = np.array([0.9, 0.8, 0.95, 0.7]), np.array([10, 5, 50, 20])
    assert wp5_experiments.pareto_front(f1, t).tolist() == [True, True, True, False]


def test_time_model_repeats_only_the_short_predictions():
    class Model:
        def __init__(self, seconds):
            self.seconds, self.calls = seconds, 0

        def fit(self, X, y):
            return self

        def predict(self, X):
            self.calls += 1
            time.sleep(self.seconds)
            return np.zeros(len(X), dtype=int)

    X, y, rows = np.zeros((4, 1)), np.zeros(4, dtype=int), np.arange(4)
    quick, slow = Model(0.0), Model(1.05)
    assert wp5_experiments._time_model(quick, X, y, rows, rows)["infer_ms_per_image"] >= 0 and quick.calls == 5
    assert wp5_experiments._time_model(slow, X, y, rows, rows)["infer_ms_per_image"] > 250 and slow.calls == 1


def test_complexity_without_wp3_timing(classified_env):
    dirs, out = classified_env
    df = wp5_experiments.run_complexity(_quick(dirs))
    assert set(MODELS) <= set(df.model)
    assert df.extraction_ms_per_image.isna().all() and df.train_complexity.notna().all()
    assert df.set_index("model").loc["forest", "train_complexity"].startswith("θ(K·d·n log n)")
    assert (out.unofficial / "wp5_complexity.csv").exists() and (out.unofficial_figures / "fig54_pareto.png").exists()


def test_complexity_adds_wp3_extraction_time(classified_env):
    dirs, out = classified_env
    pd.DataFrame({"feature_family": ["handcrafted", "full_pixels64"], "median_seconds_per_image": [0.02, 0.001]}
                 ).to_csv(out.results / "wp3_timing.csv", index=False)
    df = wp5_experiments.run_complexity(_quick(dirs)).set_index("model")
    assert df.loc["knn", "extraction_ms_per_image"] == pytest.approx(20.0)
    assert df.loc["knn", "total_ms_per_image"] == pytest.approx(20.0 + df.loc["knn", "infer_ms_per_image"])


def test_complexity_measures_its_own_times_on_the_same_models(classified_env):
    dirs, out = classified_env
    path = out.unofficial / "wp5_classifiers.csv"
    table = pd.read_csv(path).assign(train_time_s=-1.0, infer_ms_per_image=-1.0)
    table.to_csv(path, index=False)
    df = wp5_experiments.run_complexity(_quick(dirs))
    assert (df.train_time_s > 0).all() and (df.infer_ms_per_image > 0).all()
    table.assign(test_macro_f1=table.test_macro_f1 - 0.1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="rerun T5.3"):
        wp5_experiments.run_complexity(_quick(dirs))


def test_benchmark_tomato_subset_has_ten_classes(classified_env):
    dirs, out = classified_env
    df = wp5_experiments.run_benchmark(_quick(dirs))
    tomato = pd.read_csv(out.unofficial / "wp5_benchmark_tomato.csv")
    assert (tomato.n_classes == 10).all() and set(tomato.feature_set) == {"hc_leaf", "vgg16_color"}
    assert len(df) == len(wp5_experiments.PUBLISHED)
    assert df.loc[df.source.str.startswith("Tan"), "ours"].notna().all()
    assert df.loc[df.setting.str.contains("color, 80-20"), "ours"].isna().all()  # wp5_bias.csv not there yet


def test_benchmark_reads_bias_results(classified_env):
    dirs, out = classified_env
    pd.DataFrame({"part": ["a", "a", "b"], "feature_set": ["border_pixels", "background", "vgg16_color"],
                  "model": ["forest", "forest", "linear_svm"],
                  "test_macro_f1": [0.3, 0.5, 0.97], "test_accuracy": [0.41, 0.6, 0.98]}
                 ).to_csv(out.unofficial / "wp5_bias.csv", index=False)
    df = wp5_experiments.run_benchmark(_quick(dirs))
    assert df.loc[df.source.str.startswith("Noyan"), "ours"].iloc[0] == pytest.approx(0.41)
    assert df.loc[df.setting.str.contains("color, 80-20"), "ours"].iloc[0] == pytest.approx(0.97)


def test_benchmark_leaves_ambiguous_rows_empty(classified_env):
    dirs, out = classified_env
    pd.DataFrame({"feature_set": "vgg16_color", "model": "linear_svm", "train_classes": "all", "domain": "plantdoc",
                  "accuracy": [0.2, 0.3]}
                 ).to_csv(out.results / "wp3_lab_to_field.csv", index=False)
    df = wp5_experiments.run_benchmark(_quick(dirs))
    row = df[df.setting.str.contains("internet")].iloc[0]
    assert np.isnan(row.ours) and "2 rows" in row.note


# --- Task 11: T5.10, T5.11 ----------------------------------------------------------------------


def test_errors_csv_lists_every_misclassified_test_image(classified_env):
    dirs, out = classified_env
    wp5_experiments.run_errors(_quick(dirs), model="tree")
    errors = pd.read_csv(out.unofficial / "wp5_errors.csv")
    split = pd.read_csv(dirs.data / "split.csv")
    assert len(errors) > 0 and set(errors.image_id) <= set(split.loc[split.split == "test", "image_id"])
    assert (errors.true_label != errors.predicted_label).all() and (errors.model == "tree").all()

def test_confusion_csv_shape(classified_env):
    dirs, out = classified_env
    wp5_experiments.run_errors(_quick(dirs))
    cm = pd.read_csv(out.unofficial / "wp5_confusion.csv")
    from src.config import CLASSES

    assert cm.shape == (38, 39 + 1)  # true_label, 38 classes, split_version
    assert cm.columns[0] == "true_label" and cm.true_label.tolist() == CLASSES
    sums = cm[CLASSES].sum(axis=1)
    assert np.allclose(sums[sums > 0], 1)


def test_confused_pairs(classified_env):
    dirs, out = classified_env
    pairs = wp5_experiments.run_errors(_quick(dirs), model="tree")
    assert len(pairs) <= 10 and (pairs.true_label != pairs.predicted_label).all()
    assert pairs.rate.is_monotonic_decreasing and (pairs["count"] > 0).all() and (pairs.model == "tree").all()
    assert (out.unofficial_figures / "fig55_confusion.png").exists() and (out.unofficial_figures / "fig57_misclassified.png").exists()


def test_misclassified_grid_draws_pixel_thumbnails(classified_env):
    dirs, out = classified_env
    df = pd.read_parquet(dirs.features / "hc_leaf.parquet")
    noise = np.random.default_rng(1).normal(size=df.shape)
    pd.DataFrame(noise, columns=df.columns).to_parquet(dirs.features / "hc_leaf.parquet", index=False)
    pairs = wp5_experiments.run_errors(_quick(dirs), model="tree")
    assert len(pairs) == 10 and (out.unofficial_figures / "fig57_misclassified.png").exists()


# --- Task 12: CLI ---------------------------------------------------------------------------------

def test_cli_classifiers_quick(synthetic_dir, out_dirs):
    wp5_experiments.main(["classifiers", "--features-dir", str(synthetic_dir.features),
                          "--data-dir", str(synthetic_dir.data), "--quick"])
    assert (out_dirs.unofficial / "wp5_classifiers.csv").exists()


def test_cli_all_skips_tasks_without_inputs(classified_env, capsys, monkeypatch):
    dirs, _ = classified_env
    (dirs.data / "split.csv").unlink()
    called = []
    fake = {name: (lambda cfg, name=name: called.append(name) or pd.DataFrame()) for name in wp5_experiments.TASKS}
    fake["leakage"] = wp5_experiments.run_leakage  # raises ValueError on the provisional split
    monkeypatch.setattr(wp5_experiments, "TASKS", fake)
    wp5_experiments.main(["all", "--features-dir", str(dirs.features), "--data-dir", str(dirs.data),
                          "--allow-provisional", "--quick"])
    assert "leakage: skipped" in capsys.readouterr().out
    assert called == [n for n in fake if n != "leakage"]
