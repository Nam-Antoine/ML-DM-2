"""WP5 experiments (README §5): one run_* function per task, T5.2 to T5.11.

Every result goes to results/wp5_<name>.csv with a split_version column. Only full runs on the T1.6
split land there. Results of the provisional split (before T1.6) or of quick mode go to
results/provisional/ and figures/provisional/, which Git ignores, so that they can never be cited by
mistake; their split_version is "provisional", "provisional-quick" or "t1.6-quick". The "best" model is always the one with the highest cv_mean,
never the highest test score (T5.1).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_score, train_test_split, validation_curve

import src.config as config
import src.plotting as plotting
from src.config import CLASSES, DATA, FEATURES, SEED
from src.io_utils import save_results
from src.wp5_data import FeatureAlignmentError, Split, is_healthy, load_features, load_labels, load_pv_sub, load_split
from sklearn import config_context

from src.wp5_eval import (
    WORKING_MEMORY_MB, binomial_ensemble_error, confusion, evaluate, make_cv, oof_scores, outer_jobs, paired_ci,
    precision_at_k, predict_scores, threshold_at_tpr, tune,
)
from src.wp5_models import GRIDS, MODELS, TUNED_ON_PV_SUB, make_baseline, make_pipeline, make_voting

PROVISIONAL = "provisional"  # split version before T1.6, and the folder of every result that is never cited
OFFICIAL = "t1.6"  # the only split version whose full runs are reported
NOT_RANKED = {"majority", "stratified", "voting"}
ONE_HOUR_S = 3600.0
TREE_DEPTHS = [1, 2, 3, 5, 10, 20, None]
FOREST_SIZES = [1, 5, 10, 25, 50, 100, 300]


@dataclass(frozen=True)
class RunConfig:
    features_dir: Path = FEATURES
    data_dir: Path = DATA
    allow_provisional: bool = False
    quick: bool = False  # tune and fit on PV-Sub only, test on the full test split: fast first numbers


@dataclass(frozen=True)
class Context:
    cfg: RunConfig
    y: np.ndarray
    split: Split
    pv_sub: np.ndarray

    @property
    def version(self) -> str:
        """Split version, with "-quick" in quick mode: quick numbers are never reported."""
        return f"{self.split.version}-quick" if self.cfg.quick else self.split.version

    @property
    def train(self) -> np.ndarray:
        """Rows used to fit models: PV-Sub in quick mode, else the whole train split."""
        return self.pv_sub if self.cfg.quick else self.split.train_idx


def load_context(cfg: RunConfig) -> Context:
    y = load_labels(cfg.features_dir)
    split = load_split(y, cfg.data_dir, allow_provisional=cfg.allow_provisional)
    return Context(cfg, y, split, load_pv_sub(split, y, cfg.data_dir))


def load_set(cfg: RunConfig, name: str) -> tuple[np.ndarray, list[str]]:
    """load_features, plus 'a+b' for the concatenation of two feature sets."""
    parts = [load_features(part, cfg.features_dir) for part in name.split("+")]
    return np.hstack([X for X, _ in parts]), [c for _, cols in parts for c in cols]


# --- outputs ------------------------------------------------------------------------------------

def is_official(version: str) -> bool:
    return version == OFFICIAL


def results_dir(version: str) -> Path:
    return config.RESULTS if is_official(version) else config.RESULTS / PROVISIONAL


def save_wp5(df: pd.DataFrame, name: str, version: str) -> Path:
    """Write results/<name>.csv (results/provisional/ unless official) with a split_version column."""
    df = df.assign(split_version=version)
    if not is_official(version):
        (config.RESULTS / PROVISIONAL).mkdir(parents=True, exist_ok=True)
        return save_results(df, f"{PROVISIONAL}/{name}")
    return save_results(df, name)


def savefig_wp5(fig, name: str, version: str) -> Path:
    """Save figures/<name>.png (figures/provisional/ unless official) at 300 dpi with the shared style."""
    if not is_official(version):
        (plotting.FIGURES / PROVISIONAL).mkdir(parents=True, exist_ok=True)
        return plotting.savefig(fig, f"{PROVISIONAL}/{name}")
    return plotting.savefig(fig, name)


def read_wp5(name: str, version: str) -> pd.DataFrame:
    """Read a WP5 result written by a run of the same version (a quick run never feeds a full one)."""
    path = results_dir(version) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the task that writes it first")
    df = pd.read_csv(path)
    if "split_version" in df and not (df["split_version"] == version).all():
        found = sorted(df["split_version"].astype(str).unique())
        raise ValueError(f"{path} was written by a {', '.join(found)} run, but this run is {version}: "
                         "rerun the task that writes it with the same options first")
    return df


# --- shared helpers -----------------------------------------------------------------------------

def best_models(n: int, version: str) -> list[tuple[str, dict]]:
    """The n models with the highest cv_mean in wp5_classifiers.csv (baselines and voting excluded)."""
    df = read_wp5("wp5_classifiers", version)
    df = df[~df["model"].isin(NOT_RANKED)].sort_values("cv_mean", ascending=False, kind="stable")
    return [(m, json.loads(p)) for m, p in zip(df["model"].head(n), df["best_params"].head(n))]


def make_tuned(model: str, params: dict, scaler: str = "zscore", svd_components: int | None = None):
    """make_pipeline with the given (best) parameters applied."""
    return make_pipeline(model, scaler=scaler, svd_components=svd_components).set_params(**params)


def estimate_full_fit_s(t_sub_s: float, n_sub: int, n_full: int) -> float:
    """Kernel SVM fit time grows about as n² (README §7.3): scale the PV-Sub fit time to the full train split."""
    return t_sub_s * (n_full / n_sub) ** 2


def sample_per_class(rows: np.ndarray, y: np.ndarray, per_class: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for label in np.unique(y[rows]):
        class_rows = rows[y[rows] == label]
        out.extend(rng.choice(class_rows, size=min(per_class, len(class_rows)), replace=False))
    return np.sort(np.asarray(out, dtype=np.int64))


def rows_for(ctx: Context, fit_on: str) -> np.ndarray:
    """Training rows for a fit_on value of wp5_classifiers.csv."""
    if fit_on == "pv_sub":
        return ctx.pv_sub
    if fit_on == "2x_pv_sub":
        return sample_per_class(ctx.split.train_idx, ctx.y, 600)
    return ctx.split.train_idx


def fit_rows_for(ctx: Context, model: str) -> tuple[np.ndarray, str]:
    """Training rows of a model in later tasks: PV-Sub in quick mode, else its fit_on from T5.3."""
    if ctx.cfg.quick:
        return ctx.pv_sub, "pv_sub"
    df = read_wp5("wp5_classifiers", ctx.version).set_index("model")
    fit_on = df.loc[model, "fit_on"] if model in df.index else "train"
    return rows_for(ctx, fit_on), fit_on


# --- T5.2, T5.3 ---------------------------------------------------------------------------------

def _classifier_row(model, feature_set, params, cv_mean, cv_std, metrics, p10, tuned_on, fit_on) -> dict:
    return {
        "model": model, "feature_set": feature_set, "best_params": params,
        "cv_mean": cv_mean, "cv_std": cv_std, **metrics,
        "precision_at_10": p10, "tuned_on": tuned_on, "fit_on": fit_on,
    }


def _ensemble_theory(forest, X: np.ndarray, y: np.ndarray, fit_rows: np.ndarray, test: np.ndarray) -> pd.DataFrame:
    """Binomial prediction of a vote of independent trees vs the real vote of the first K trees (DM5)."""
    if forest.named_steps["clf"].n_estimators != max(FOREST_SIZES):
        forest = clone(forest).set_params(clf__n_estimators=max(FOREST_SIZES)).fit(X[fit_rows], y[fit_rows])
    rf = forest.named_steps["clf"]
    Xs = forest[:-1].transform(X[test])
    y_test = y[test]
    preds = np.stack([tree.predict(Xs).astype(int) for tree in rf.estimators_])  # indices into rf.classes_
    single_error = float(np.mean([(rf.classes_[p] != y_test).mean() for p in preds]))
    counts = np.zeros((len(test), len(rf.classes_)))
    records = []
    for k, p in enumerate(preds, start=1):
        counts[np.arange(len(test)), p] += 1
        if k in FOREST_SIZES:
            records.append({
                "n_trees": k,
                "single_tree_error_mean": single_error,
                "binomial_error": binomial_ensemble_error(single_error, k),
                "binomial_valid": single_error < 0.5,  # the course's argument assumes eps < 0.5
                "forest_error": float((rf.classes_[counts.argmax(axis=1)] != y_test).mean()),
            })
    return pd.DataFrame(records)


def _tree_depth_curve(X: np.ndarray, y: np.ndarray, groups: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    """Train vs validation accuracy of the decision tree against max_depth (overfitting, DM4)."""
    train_scores, val_scores = validation_curve(
        make_pipeline("tree"), X[rows], y[rows], param_name="clf__max_depth", param_range=TREE_DEPTHS,
        groups=groups[rows], cv=make_cv(), scoring="accuracy", n_jobs=-1,
    )
    return pd.DataFrame({
        "max_depth": TREE_DEPTHS,
        "train_accuracy": train_scores.mean(axis=1),
        "validation_accuracy": val_scores.mean(axis=1),
        "validation_std": val_scores.std(axis=1),
    })


def _plot_overfitting(depth: pd.DataFrame, theory: pd.DataFrame | None, version: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), gridspec_kw={"wspace": 0.3})
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.22), "frameon": False}
    labels = ["None" if d is None or pd.isna(d) else str(int(d)) for d in depth["max_depth"]]
    axes[0].plot(labels, depth["train_accuracy"], marker="o", label="train")
    axes[0].plot(labels, depth["validation_accuracy"], marker="o", label="validation (grouped 5-fold)")
    axes[0].set(xlabel="max_depth", ylabel="accuracy", title="(a) Decision tree")
    axes[0].legend(**below)
    if theory is not None:
        axes[1].plot(theory["n_trees"], 1 - theory["forest_error"], marker="o", label="random forest (test)")
        axes[1].plot(theory["n_trees"], 1 - theory["binomial_error"], marker="s", linestyle="--",
                     label="independent trees (binomial)")
        axes[1].axhline(1 - theory["single_tree_error_mean"].iloc[0], color="grey", linestyle=":",
                        label="single tree (mean)")
        axes[1].set_xscale("log")
        axes[1].legend(**below)
    title = "(b) Random forest"
    if theory is not None and not theory["binomial_valid"].iloc[0]:
        title += "\nsingle-tree error ≥ 0.5: the binomial argument does not apply"
    axes[1].set(xlabel="number of trees K", ylabel="accuracy", title=title)
    savefig_wp5(fig, "fig56_overfitting_ensembles", version)


def run_classifiers(cfg: RunConfig, feature_set: str = "hc_leaf", models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    """T5.2 baselines and T5.3 classifier comparison, with the overfitting and ensemble analysis."""
    ctx = load_context(cfg)
    X, _ = load_set(cfg, feature_set)
    y, groups, test = ctx.y, ctx.split.groups, ctx.split.test_idx
    base_on = "pv_sub" if cfg.quick else "train"
    rows, tables, fitted, theory = [], [], {}, None

    for name, strategy in (("majority", "most_frequent"), ("stratified", "stratified")):
        est, table = tune(make_baseline(strategy), {}, X, y, groups, ctx.train)
        metrics = evaluate(est, X, y, ctx.train, test, fit=False) | {"train_time_s": table.refit_time_s[0]}
        rows.append(_classifier_row(name, feature_set, "{}", table.cv_mean[0], table.cv_std[0], metrics,
                                    np.nan, base_on, base_on))

    for model in models:
        tuned_on = "pv_sub" if cfg.quick or model in TUNED_ON_PV_SUB else "train"
        tune_rows = rows_for(ctx, tuned_on)
        est, table = tune(make_pipeline(model), GRIDS[model], X, y, groups, tune_rows)
        if cfg.quick:
            fit_on = "pv_sub"
        elif model in TUNED_ON_PV_SUB:
            estimate = estimate_full_fit_s(table.refit_time_s[0], len(ctx.pv_sub), len(ctx.split.train_idx))
            fit_on = "2x_pv_sub" if estimate > ONE_HOUR_S else "train"
        else:
            fit_on = "train"
        fit_rows = rows_for(ctx, fit_on)
        if fit_on == tuned_on:  # tune() already refitted the best model on these rows
            metrics = evaluate(est, X, y, fit_rows, test, fit=False) | {"train_time_s": table.refit_time_s[0]}
        else:
            est = clone(est)
            metrics = evaluate(est, X, y, fit_rows, test)
        p10 = np.nan
        if model == "knn":
            Xs = est[:-1].transform(X)
            p10 = precision_at_k(Xs[fit_rows], y[fit_rows], Xs[test], y[test], k=10,
                                 metric=est.named_steps["clf"].metric)
        best = table.loc[table["cv_mean"].idxmax()]
        rows.append(_classifier_row(model, feature_set, best["params"], best["cv_mean"], best["cv_std"],
                                    metrics, p10, tuned_on, fit_on))
        tables.append(table.assign(model=model))
        if model == "forest":
            theory = _ensemble_theory(est, X, y, fit_rows, test)
        fitted[model] = (clone(est), fit_rows, fit_on)  # unfitted: a fitted forest takes more than 1 GB
        del est

    if {"knn", "rbf_svm", "forest"} <= set(fitted):
        fit_rows, fit_on = fitted["rbf_svm"][1], fitted["rbf_svm"][2]
        voting = make_voting(*(clone(fitted[m][0]) for m in ("knn", "rbf_svm", "forest")))
        metrics = evaluate(voting, X, y, fit_rows, test)
        rows.append(_classifier_row("voting", feature_set, "{}", np.nan, np.nan, metrics, np.nan, "", fit_on))

    result = pd.DataFrame(rows).assign(split_version=ctx.version)
    save_wp5(result.drop(columns="split_version"), "wp5_classifiers", ctx.version)
    if tables:
        cv = pd.concat(tables, ignore_index=True)[["model", "params", "cv_mean", "cv_std", "train_mean"]]
        save_wp5(cv, "wp5_classifiers_cv", ctx.version)

    depth = _tree_depth_curve(X, y, groups, ctx.train)
    save_wp5(depth, "wp5_tree_depth", ctx.version)
    if theory is not None:
        save_wp5(theory, "wp5_ensemble_theory", ctx.version)
    _plot_overfitting(depth, theory, ctx.version)
    return result


# --- shared by T5.4 to T5.10 --------------------------------------------------------------------

def classifier_params(version: str) -> dict[str, dict]:
    """Best parameters of every model in wp5_classifiers.csv (T5.4 to T5.10 reuse them, T5.1 section 5)."""
    df = read_wp5("wp5_classifiers", version)
    return {m: json.loads(p) for m, p in zip(df["model"], df["best_params"]) if m not in NOT_RANKED}


def input_note(error: Exception) -> str:
    """Note written in a results row when a feature set cannot be used."""
    kind = "misaligned" if isinstance(error, FeatureAlignmentError) else "missing"
    return f"{kind}: {error}"


def score_model(ctx: Context, X: np.ndarray, model: str, params: dict, scaler: str = "zscore",
                svd_components: int | None = None) -> dict[str, float]:
    """Grouped 5-fold CV with fixed parameters on the train rows, then fit and test (kernel SVMs: CV on PV-Sub)."""
    pipe = make_tuned(model, params, scaler=scaler, svd_components=svd_components)
    cv_rows = ctx.pv_sub if model in TUNED_ON_PV_SUB else ctx.train
    y, groups = ctx.y, ctx.split.groups
    with config_context(working_memory=WORKING_MEMORY_MB):
        cv = cross_val_score(pipe, X[cv_rows], y[cv_rows], groups=groups[cv_rows], cv=make_cv(),
                             scoring="f1_macro", n_jobs=outer_jobs(pipe))
    fit_rows, _ = fit_rows_for(ctx, model)
    return {"cv_mean": float(cv.mean()), "cv_std": float(cv.std())} | evaluate(clone(pipe), X, y, fit_rows,
                                                                            ctx.split.test_idx)


# --- T5.4 ---------------------------------------------------------------------------------------

ABLATION_SETS = ("color", "texture", "shape", "lesion", "hog", "hc_leaf", "topk", "vgg16_color",
                 "hc_leaf+vgg16_color")
HOG_SVD_COMPONENTS = 100


class WaitingForT41(FileNotFoundError):
    """results/wp4_selected_features.json (Igor, T4.1) does not exist yet."""


def _topk_features(cfg: RunConfig) -> tuple[np.ndarray, list[str]]:
    """hc_leaf columns listed under top_k in results/wp4_selected_features.json (Igor, T4.1)."""
    path = config.RESULTS / "wp4_selected_features.json"
    if not path.exists():
        raise WaitingForT41(str(path))
    wanted = json.loads(path.read_text(encoding="utf-8"))["top_k"]
    X, cols = load_set(cfg, "hc_leaf")
    unknown = sorted(set(wanted) - set(cols))
    if unknown:
        raise ValueError(f"top_k columns not in hc_leaf.parquet: {unknown}")
    return X[:, [cols.index(c) for c in wanted]], list(wanted)


# Names of the models, feature sets and scalers in the figures.
MODEL_NAMES = {"majority": "majority class", "stratified": "stratified random", "knn": "kNN", "perceptron": "Perceptron",
               "linear_svm": "linear SVM", "poly_svm": "polynomial SVM", "rbf_svm": "Gaussian SVM", "tree": "decision tree",
               "forest": "random forest", "bagging": "bagging", "voting": "voting"}
SET_NAMES = {"hog": "HOG", "hc_leaf": "handcrafted\n(leaf)", "hc_full": "handcrafted\n(full image)", "topk": "top-k",
             "vgg16_color": "VGG16\n(color)", "vgg16_gray": "VGG16\n(grayscale)", "vgg16_segmented": "VGG16\n(segmented)",
             "hc_leaf+vgg16_color": "handcrafted\n+ VGG16"}
SCALER_NAMES = {"none": "no scaler", "minmax": "min-max", "zscore": "z-score"}
MODEL_COLORS = {"linear_svm": "C0", "rbf_svm": "C1"}
SCALER_COLORS = {"none": "#c7c7c7", "minmax": "#8c8c8c", "zscore": "#3b3b3b"}


def _grouped_bars(ax, table: pd.DataFrame, group_names: dict, bar_names: dict, colors: dict, rotation: int = 0) -> None:
    """One group of bars per row and one bar per column; a missing value leaves no bar and no gap in its group."""
    width = 0.8 / table.shape[1]
    seen = set()
    for x, (_, row) in enumerate(table.iterrows()):
        values = row.dropna()
        for i, (name, value) in enumerate(values.items()):
            bar = ax.bar(x + (i - (len(values) - 1) / 2) * width, value, width * 0.94, color=colors.get(name),
                         label=None if name in seen else bar_names.get(name, name))
            ax.bar_label(bar, fmt="%.2f", fontsize=5.5, padding=1)
            seen.add(name)
    ax.set_xticks(range(len(table)), [group_names.get(g, g) for g in table.index], rotation=rotation, fontsize=6.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=table.shape[1])


def _plot_ablation(df: pd.DataFrame, version: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.14})
    sets = df[(df.experiment == "feature_set") & df.test_macro_f1.notna()]
    table = sets.pivot_table(index="feature_set", columns="model", values="test_macro_f1")
    table = table.reindex([s for s in ABLATION_SETS if s in table.index])
    names = SET_NAMES | {"hc_leaf": "all hand-\ncrafted", "vgg16_color": "VGG16", "hc_leaf+vgg16_color": "all hand-\ncrafted\n+ VGG16"}
    _grouped_bars(axes[0], table, names, MODEL_NAMES, MODEL_COLORS)
    axes[0].set(ylabel="macro-F1 (test)", title="(a) Feature sets")
    norm = df[df.experiment == "normalisation"].pivot_table(index="model", columns="scaler", values="test_macro_f1")
    _grouped_bars(axes[1], norm[list(SCALER_NAMES)], MODEL_NAMES, SCALER_NAMES, SCALER_COLORS)
    axes[1].set(title="(b) Scalers")
    savefig_wp5(fig, "fig51_ablation", version)


def run_ablation(cfg: RunConfig, models: tuple[str, str] | None = None) -> pd.DataFrame:
    """T5.4: feature sets with the 2 best classifiers (linear SVM for VGG16), and none/min-max/z-score scaling."""
    ctx = load_context(cfg)
    params = classifier_params(ctx.version)
    models = tuple(models or (m for m, _ in best_models(2, ctx.version)))
    records = []

    def add(experiment: str, feature_set: str, model: str, scaler: str = "zscore", X=None, error=None,
            svd: int | None = None) -> None:
        base = {"experiment": experiment, "feature_set": feature_set, "model": model, "scaler": scaler}
        if error is not None:
            note = "waiting for T4.1" if isinstance(error, WaitingForT41) else input_note(error)
            records.append(base | {"n_features": np.nan, "note": note})
            return
        records.append(base | {"n_features": X.shape[1], "note": ""}
                       | score_model(ctx, X, model, params.get(model, {}), scaler, svd))

    for feature_set in ABLATION_SETS:
        if feature_set == "vgg16_color":
            set_models = ("linear_svm",)
        elif feature_set == "hc_leaf+vgg16_color":
            set_models = tuple(dict.fromkeys(models + ("linear_svm",)))
        else:
            set_models = models
        try:
            X, _ = _topk_features(cfg) if feature_set == "topk" else load_set(cfg, feature_set)
        except (FileNotFoundError, ValueError) as error:
            for model in set_models:
                add("feature_set", feature_set, model, error=error)
            continue
        svd = min(HOG_SVD_COMPONENTS, X.shape[1] - 1) if feature_set == "hog" else None
        for model in set_models:
            add("feature_set", feature_set, model, X=X, svd=svd)

    X, _ = load_set(cfg, "hc_leaf")
    for scaler in ("none", "minmax", "zscore"):
        for model in ("knn", "linear_svm", "rbf_svm"):
            add("normalisation", "hc_leaf", model, scaler=scaler, X=X)

    columns = ["experiment", "feature_set", "model", "scaler", "n_features", "cv_mean", "cv_std",
               "test_macro_f1", "test_accuracy", "train_time_s", "infer_ms_per_image", "note"]
    df = pd.DataFrame(records).reindex(columns=columns)
    save_wp5(df, "wp5_ablation", ctx.version)
    _plot_ablation(df, ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.5 ---------------------------------------------------------------------------------------

LEAKAGE_SEEDS = (42, 43, 44, 45, 46)
LEAKAGE_MODELS = (("forest", "hc_leaf"), ("knn", "vgg16_color"))


def leakage_splits(rows: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Two 80/20 splits of the same rows: random image-level, and near-duplicate-grouped (first grouped fold)."""
    random_train, random_test = train_test_split(rows, test_size=0.2, stratify=y[rows], random_state=seed)
    train_pos, test_pos = next(make_cv(seed=seed).split(rows, y[rows], groups[rows]))
    return {"random": (np.sort(random_train), np.sort(random_test)),
            "grouped": (rows[train_pos], rows[test_pos])}


def run_leakage(cfg: RunConfig, seeds: tuple[int, ...] = LEAKAGE_SEEDS) -> pd.DataFrame:
    """T5.5: macro-F1 with a random image-level split vs a near-duplicate-grouped split, on train and test merged."""
    ctx = load_context(cfg)
    if ctx.split.version == PROVISIONAL:
        raise ValueError("T5.5 needs the near-duplicate groups of T1.3 (data/split.csv from T1.6); "
                         "the provisional split has none, so 'grouped' would equal 'random'")
    params = classifier_params(ctx.version)
    rows = np.sort(np.concatenate([ctx.split.train_idx, ctx.split.test_idx]))
    if cfg.quick:
        rows = sample_per_class(rows, ctx.y, 300)
    records = []
    for model, feature_set in LEAKAGE_MODELS:
        try:
            X, _ = load_set(cfg, feature_set)
        except (FileNotFoundError, ValueError) as error:
            records.append({"model": model, "feature_set": feature_set, "split_type": "gap", "note": input_note(error)})
            continue
        scores = {"random": [], "grouped": []}
        for seed in seeds:
            for split_type, (train, test) in leakage_splits(rows, ctx.y, ctx.split.groups, seed).items():
                metrics = evaluate(make_tuned(model, params.get(model, {})), X, ctx.y, train, test)
                scores[split_type].append(metrics["test_macro_f1"])
                records.append({"model": model, "feature_set": feature_set, "seed": seed, "split_type": split_type,
                                "test_macro_f1": metrics["test_macro_f1"], "test_accuracy": metrics["test_accuracy"]})
        gap_mean, ci_low, ci_high = paired_ci(np.array(scores["random"]), np.array(scores["grouped"]))
        records.append({"model": model, "feature_set": feature_set, "split_type": "gap",
                        "gap_mean": gap_mean, "ci_low": ci_low, "ci_high": ci_high})
    columns = ["model", "feature_set", "seed", "split_type", "test_macro_f1", "test_accuracy",
               "gap_mean", "ci_low", "ci_high", "note"]
    df = pd.DataFrame(records).reindex(columns=columns)
    df["seed"] = df["seed"].astype("Int64")
    save_wp5(df, "wp5_leakage", ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.6 ---------------------------------------------------------------------------------------

CHANCE = 1 / 38
NOYAN_ACCURACY = 0.49  # Noyan (2022): 8 background pixels only


def _plot_bias(df: pd.DataFrame, version: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.7], "wspace": 0.25})
    a = df[df.part == "a"].set_index("feature_set")["test_accuracy"]
    bars = axes[0].bar(["8 border\npixels", "8 pixels\n+ frame", "Noyan\n(2022)", "chance"],
                       [a.get("border_pixels", np.nan), a.get("background", np.nan), NOYAN_ACCURACY, CHANCE],
                       color=["C0", "C0", "C7", "C7"], width=0.7)
    axes[0].bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    axes[0].tick_params(axis="x", labelsize=6.5)
    axes[0].grid(axis="x", visible=False)
    axes[0].set(ylabel="accuracy (test)", title="(a) Background pixels only", ylim=(0, 1.08))
    b = df[(df.part == "b") & df.test_macro_f1.notna()]
    table = b.pivot_table(index="feature_set", columns="model", values="test_macro_f1")
    _grouped_bars(axes[1], table, SET_NAMES, MODEL_NAMES, MODEL_COLORS)
    axes[1].set(ylabel="macro-F1 (test)", title="(b) With and without the background")
    savefig_wp5(fig, "fig52_bias", version)


def run_bias(cfg: RunConfig) -> pd.DataFrame:
    """T5.6: (a) random forest on background-only features; (b) full image vs leaf only, and VGG16 color/gray/segmented."""
    ctx = load_context(cfg)
    params = classifier_params(ctx.version)
    best2 = [m for m, _ in best_models(2, ctx.version)]
    specs = ([("a", fs, "forest") for fs in ("border_pixels", "background")]
             + [("b", fs, m) for fs in ("hc_full", "hc_leaf") for m in best2]
             + [("b", f"vgg16_{v}", "linear_svm") for v in ("color", "gray", "segmented")])
    records = []
    for part, feature_set, model in specs:
        base = {"part": part, "feature_set": feature_set, "model": model, "chance": CHANCE,
                "noyan_accuracy": NOYAN_ACCURACY if part == "a" else np.nan}
        try:
            X, _ = load_set(cfg, feature_set)
        except (FileNotFoundError, ValueError) as error:
            records.append(base | {"note": input_note(error)})
            continue
        fit_rows, _ = fit_rows_for(ctx, model)
        metrics = evaluate(make_tuned(model, params.get(model, {})), X, ctx.y, fit_rows, ctx.split.test_idx)
        records.append(base | {"test_macro_f1": metrics["test_macro_f1"], "test_accuracy": metrics["test_accuracy"],
                               "note": ""})
    columns = ["part", "feature_set", "model", "test_macro_f1", "test_accuracy", "chance", "noyan_accuracy", "note"]
    df = pd.DataFrame(records).reindex(columns=columns)
    save_wp5(df, "wp5_bias", ctx.version)
    _plot_bias(df, ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.7 ---------------------------------------------------------------------------------------

def _plot_roc(curves: pd.DataFrame, summary: pd.DataFrame, version: str) -> None:
    """fig53: the full ROC curves, and a zoom on the corner where the best models separate."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3), gridspec_kw={"wspace": 0.3})
    auc = summary.set_index("model")["auc"].sort_values(ascending=False)
    for model, value in auc.items():
        part = curves[curves.model == model]
        for ax in axes:
            ax.plot(part["fpr"], part["tpr"], linewidth=1.4, label=f"{MODEL_NAMES[model]} (AUC = {value:.4f})")
    axes[0].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate (diseased)", title="(a) Full curves")
    axes[1].set(xlabel="false positive rate", title="(b) Zoom", xlim=(0, 0.1), ylim=(0.9, 1.002))
    axes[0].legend(loc="lower right", fontsize=6.5)
    savefig_wp5(fig, "fig53_roc", version)


def run_roc(cfg: RunConfig, models: list[str] | None = None, tpr_target: float = 0.95) -> pd.DataFrame:
    """T5.7: healthy vs diseased on hc_leaf; ROC curves and AUC of the best models (DM4).

    The positive class is "diseased": missing a disease costs more than a false alarm. The threshold that
    reaches tpr_target is chosen on out-of-fold scores of the fit rows (grouped 5-fold CV), never on the
    test set; the summary gives the test TPR and FPR at that threshold.
    """
    ctx = load_context(cfg)
    params = classifier_params(ctx.version)
    models = list(models or (m for m, _ in best_models(4, ctx.version)))
    X, _ = load_set(cfg, "hc_leaf")
    diseased = (~is_healthy(ctx.y)).astype(int)
    test = ctx.split.test_idx
    curves, summary = [], []
    for model in models:
        fit_rows, _ = fit_rows_for(ctx, model)
        pipe = make_tuned(model, params.get(model, {}))
        threshold = threshold_at_tpr(diseased[fit_rows],
                                     oof_scores(pipe, X, diseased, ctx.split.groups, fit_rows), tpr_target)
        pipe.fit(X[fit_rows], diseased[fit_rows])
        scores = predict_scores(pipe, X[test])
        fpr, tpr, thresholds = roc_curve(diseased[test], scores)
        auc = float(roc_auc_score(diseased[test], scores))
        flagged, sick = scores >= threshold, diseased[test] == 1
        curves.append(pd.DataFrame({"model": model, "fpr": fpr, "tpr": tpr, "threshold": thresholds}))
        summary.append({"model": model, "auc": auc, "tpr_target": tpr_target, "threshold_at_tpr_target": threshold,
                        "tpr_test_at_threshold": float(flagged[sick].mean()),
                        "fpr_test_at_threshold": float(flagged[~sick].mean())})
    curves, df = pd.concat(curves, ignore_index=True), pd.DataFrame(summary)
    save_wp5(curves, "wp5_binary_roc", ctx.version)
    save_wp5(df, "wp5_binary_auc", ctx.version)
    _plot_roc(curves, df, ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.8 ---------------------------------------------------------------------------------------

# Theoretical complexity (README §7.3; course formulas where it gives them). n samples, d features,
# c classes, K trees, t iterations, n_SV support vectors.
COMPLEXITY: dict[str, tuple[str, str]] = {
    "majority": ("O(n)", "O(1)"),
    "stratified": ("O(n)", "O(1)"),
    "knn": ("none (stores the data)", "O(n·d) per query"),
    "perceptron": ("O(t·n·d) per class", "O(c·d)"),
    "linear_svm": ("about O(n·d) per pass", "O(c·d)"),
    "poly_svm": ("O(n²·d) to O(n³)", "O(n_SV·d)"),
    "rbf_svm": ("O(n²·d) to O(n³)", "O(n_SV·d)"),
    "tree": ("O(d·n log n)", "O(depth)"),
    "forest": ("θ(K·d·n log n) (course, DM5)", "O(K·depth)"),
    "bagging": ("θ(K·d·n log n) (course, DM5)", "O(K·depth)"),
    "voting": ("sum of its 3 members", "sum of its 3 members"),
}


def pareto_front(f1: np.ndarray, time_ms: np.ndarray) -> np.ndarray:
    """True for points that no other point beats on both macro-F1 (higher) and time (lower)."""
    f1, time_ms = np.asarray(f1, dtype=float), np.asarray(time_ms, dtype=float)
    better_or_equal = (f1[None, :] >= f1[:, None]) & (time_ms[None, :] <= time_ms[:, None])
    strictly = (f1[None, :] > f1[:, None]) | (time_ms[None, :] < time_ms[:, None])
    return ~(better_or_equal & strictly).any(axis=1)


def _extraction_ms() -> float:
    """Median handcrafted extraction time per image (ms) from results/wp3_timing.csv (Minh, T3.6), or NaN."""
    path = config.RESULTS / "wp3_timing.csv"
    if not path.exists():
        return float("nan")
    timing = pd.read_csv(path)
    row = timing[timing["feature_family"] == "handcrafted"]
    return float(row["median_seconds_per_image"].iloc[0] * 1000) if len(row) else float("nan")


def _time_model(model, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, repeats: int = 5) -> dict:
    """evaluate(), with the median of several predictions when one takes less than a second: one short time is not reliable."""
    metrics = evaluate(model, X, y, train_idx, test_idx)
    times = [metrics["infer_ms_per_image"]]
    if times[0] * len(test_idx) < 1000:
        for _ in range(repeats - 1):
            start = time.perf_counter()
            model.predict(X[test_idx])
            times.append((time.perf_counter() - start) / len(test_idx) * 1000)
    return metrics | {"infer_ms_per_image": float(np.median(times))}


def _measure_times(ctx: Context, clf: pd.DataFrame) -> pd.DataFrame:
    """Fit and predict time of every model of wp5_classifiers.csv, one model at a time (run it on a quiet machine).

    The searches of T5.3 share the processor between several fits, so their times cannot be compared.
    """
    X, _ = load_set(ctx.cfg, "hc_leaf")
    tuned = {m: make_tuned(m, json.loads(p)) for m, p in zip(clf["model"], clf["best_params"]) if m not in NOT_RANKED}
    records = []
    for row in clf.itertuples():
        if row.model == "voting":
            model = make_voting(*(clone(tuned[m]) for m in ("knn", "rbf_svm", "forest")))
        elif row.model in NOT_RANKED:
            model = make_baseline("most_frequent" if row.model == "majority" else "stratified")
        else:
            model = clone(tuned[row.model])
        metrics = _time_model(model, X, ctx.y, rows_for(ctx, row.fit_on), ctx.split.test_idx)
        if abs(metrics["test_macro_f1"] - row.test_macro_f1) > 0.002:
            raise ValueError(f"{row.model}: macro-F1 {metrics['test_macro_f1']:.4f} here, {row.test_macro_f1:.4f} in "
                             "wp5_classifiers.csv: rerun T5.3 first")
        records.append({"train_time_s": metrics["train_time_s"], "infer_ms_per_image": metrics["infer_ms_per_image"]})
    return pd.DataFrame(records)


# Side of the name of a model in fig54: (offset in points, horizontal alignment, vertical alignment).
PARETO_LABELS = {"linear_svm": ((0, 6), "center", "bottom"), "poly_svm": ((-2, 6), "right", "bottom"),
                 "rbf_svm": ((-4, 5), "right", "bottom"), "bagging": ((0, -6), "center", "top"),
                 "knn": ((0, -6), "center", "top"), "voting": ((0, -6), "center", "top")}


def _plot_pareto(df: pd.DataFrame, version: str) -> None:
    """fig54: macro-F1 against the prediction time. The two baselines are left out.

    The extraction time is the same for every model, so it changes neither the order nor the Pareto front.
    """
    df = df[~df["model"].isin(["majority", "stratified"])]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    front = df[df["pareto"]].sort_values("infer_ms_per_image")
    others = df[~df["pareto"]]
    ax.plot(front["infer_ms_per_image"], front["test_macro_f1"], color="C0", linewidth=1.4, marker="o", markersize=6, label="Pareto front")
    ax.scatter(others["infer_ms_per_image"], others["test_macro_f1"], color="#8c8c8c", s=32, zorder=3, label="other models")
    for row in df.itertuples():
        offset, ha, va = PARETO_LABELS.get(row.model, ((6, 0), "left", "center"))
        ax.annotate(MODEL_NAMES[row.model], (row.infer_ms_per_image, row.test_macro_f1), fontsize=7, xytext=offset,
                    textcoords="offset points", ha=ha, va=va)
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.12)
    ax.set(xlabel="prediction time per image (ms, log scale)", ylabel="macro-F1 (test)")
    ax.legend(loc="lower right", frameon=False)
    savefig_wp5(fig, "fig54_pareto", version)


def run_complexity(cfg: RunConfig) -> pd.DataFrame:
    """T5.8: theoretical complexity, measured training and inference times, and the macro-F1 vs time Pareto front."""
    ctx = load_context(cfg)
    clf = read_wp5("wp5_classifiers", ctx.version)
    times = _measure_times(ctx, clf)
    extraction = _extraction_ms()
    df = pd.DataFrame({
        "model": clf["model"],
        "train_complexity": [COMPLEXITY[m][0] for m in clf["model"]],
        "predict_complexity": [COMPLEXITY[m][1] for m in clf["model"]],
        "test_macro_f1": clf["test_macro_f1"],
        "train_time_s": times["train_time_s"],
        "infer_ms_per_image": times["infer_ms_per_image"],
        "extraction_ms_per_image": extraction,
        "total_ms_per_image": times["infer_ms_per_image"] + extraction,
    })
    time_axis = df["infer_ms_per_image"] if np.isnan(extraction) else df["total_ms_per_image"]
    df["pareto"] = pareto_front(df["test_macro_f1"], time_axis)
    save_wp5(df, "wp5_complexity", ctx.version)

    _plot_pareto(df, ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.9 ---------------------------------------------------------------------------------------

# README §7.2. "ours" says where our comparable number comes from: (results file, row filter, column).
PUBLISHED = [
    {"source": "Mohanty et al. (2016)", "setting": "GoogLeNet, transfer learning, color, 80-20", "metric": "f1",
     "published": 0.9934, "ours": ("wp5_bias", {"feature_set": "vgg16_color"}, "test_macro_f1")},
    {"source": "Mohanty et al. (2016)", "setting": "GoogLeNet, transfer learning, grayscale, 80-20", "metric": "f1",
     "published": 0.9800, "ours": ("wp5_bias", {"feature_set": "vgg16_gray"}, "test_macro_f1")},
    {"source": "Mohanty et al. (2016)", "setting": "GoogLeNet, transfer learning, segmented, 80-20", "metric": "f1",
     "published": 0.9925, "ours": ("wp5_bias", {"feature_set": "vgg16_segmented"}, "test_macro_f1")},
    {"source": "Mohanty et al. (2016)", "setting": "best model tested on internet images", "metric": "accuracy",
     "published": 0.314, "ours": ("wp3_lab_to_field", {"feature_set": "vgg16_color", "model": "linear_svm",
                                                       "train_classes": "all", "domain": "plantdoc"}, "accuracy")},
    {"source": "Noyan (2022)", "setting": "8 background pixels only (chance 0.026)", "metric": "accuracy",
     "published": 0.49, "ours": ("wp5_bias", {"feature_set": "border_pixels"}, "test_accuracy")},
    {"source": "Tan et al. (2021)", "setting": "SVM on color + GLCM, PlantVillage tomato (10 classes)",
     "metric": "accuracy", "published": 0.910, "ours": ("wp5_benchmark_tomato", {"feature_set": "hc_leaf"}, "test_accuracy")},
    {"source": "Tan et al. (2021)", "setting": "ResNet34, PlantVillage tomato (10 classes)", "metric": "accuracy",
     "published": 0.997, "ours": ("wp5_benchmark_tomato", {"feature_set": "vgg16_color"}, "test_accuracy")},
]


def _lookup(name: str, version: str, where: dict, column: str) -> tuple[float, str]:
    """One number from one of our results files and a note; NaN unless exactly one row matches."""
    folder = config.RESULTS if name.startswith("wp3") else results_dir(version)
    path = folder / f"{name}.csv"
    if not path.exists():
        return float("nan"), f"{name}.csv not there yet"
    df = pd.read_csv(path)
    for key, value in where.items():
        df = df[df[key] == value]
    if column not in df or len(df) == 0:
        return float("nan"), f"no matching row in {name}.csv"
    if len(df) > 1:
        return float("nan"), f"{len(df)} rows match in {name}.csv: pick the comparable one by hand"
    return float(df[column].iloc[0]), ""


def run_benchmark(cfg: RunConfig) -> pd.DataFrame:
    """T5.9: published numbers next to ours; the tomato subset (10 classes) is rerun for a like-for-like comparison."""
    ctx = load_context(cfg)
    params = classifier_params(ctx.version)
    tomato_ids = [i for i, c in enumerate(CLASSES) if c.startswith("Tomato___")]
    is_tomato = np.isin(ctx.y, tomato_ids)
    best_model = best_models(1, ctx.version)[0][0]
    tomato = []
    for feature_set, model in (("hc_leaf", best_model), ("vgg16_color", "linear_svm")):
        try:
            X, _ = load_set(cfg, feature_set)
        except (FileNotFoundError, ValueError) as error:
            tomato.append({"feature_set": feature_set, "model": model, "note": input_note(error)})
            continue
        fit_rows, _ = fit_rows_for(ctx, model)
        train, test = fit_rows[is_tomato[fit_rows]], ctx.split.test_idx[is_tomato[ctx.split.test_idx]]
        metrics = evaluate(make_tuned(model, params.get(model, {})), X, ctx.y, train, test)
        tomato.append({"feature_set": feature_set, "model": model, "n_classes": len(np.unique(ctx.y[test])),
                       "test_accuracy": metrics["test_accuracy"], "test_macro_f1": metrics["test_macro_f1"], "note": ""})
    save_wp5(pd.DataFrame(tomato), "wp5_benchmark_tomato", ctx.version)

    rows = []
    for item in PUBLISHED:
        name, where, column = item["ours"]
        ours, note = _lookup(name, ctx.version, where, column)
        rows.append({"source": item["source"], "setting": item["setting"], "metric": item["metric"],
                     "published": item["published"], "ours": ours, "our_source": f"{name}.csv", "note": note})
    df = pd.DataFrame(rows)
    save_wp5(df, "wp5_benchmark", ctx.version)
    return df.assign(split_version=ctx.version)


# --- T5.10, T5.11 -------------------------------------------------------------------------------

def _plot_confusion(cm: np.ndarray, version: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6.5))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    labels = [plotting.short_label(c) for c in CLASSES]
    ax.set_xticks(range(len(CLASSES)), labels, rotation=90, fontsize=5)
    ax.set_yticks(range(len(CLASSES)), labels, fontsize=5)
    ax.set(xlabel="predicted class", ylabel="true class")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, label="share of the true class")
    savefig_wp5(fig, "fig55_confusion", version)


def _plot_misclassified(cfg: RunConfig, rows: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
                        version: str) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.8))
    for ax in axes.ravel():
        ax.axis("off")
    if len(rows) == 0:
        axes[0, 0].text(0, 0.5, "no misclassified test image", fontsize=8)
    else:
        pixels, _ = load_set(cfg, "pixels64")
        for ax, row, t, p in zip(axes.ravel(), rows, y_true, y_pred):
            ax.imshow(pixels[row].reshape(64, 64, 3).astype(np.uint8))
            ax.set_title(f"{plotting.short_label(CLASSES[t])}\n→ {plotting.short_label(CLASSES[p])}", fontsize=4.5,
                         wrap=True)
    savefig_wp5(fig, "fig57_misclassified", version)


def run_errors(cfg: RunConfig, model: str | None = None, n_examples: int = 16) -> pd.DataFrame:
    """T5.10 error analysis of the best model on hc_leaf, and T5.11 hand-over of the confusion matrix to T4.5."""
    ctx = load_context(cfg)
    params = classifier_params(ctx.version)
    model = model or best_models(1, ctx.version)[0][0]
    X, _ = load_set(cfg, "hc_leaf")
    fit_rows, _ = fit_rows_for(ctx, model)
    test = ctx.split.test_idx
    pipe = make_tuned(model, params.get(model, {})).fit(X[fit_rows], ctx.y[fit_rows])
    y_true, y_pred = ctx.y[test], pipe.predict(X[test])

    cm = confusion(y_true, y_pred, len(CLASSES))
    wide = pd.DataFrame(cm, columns=CLASSES)
    wide.insert(0, "true_label", CLASSES)
    save_wp5(wide, "wp5_confusion", ctx.version)

    counts = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASSES)))
    off = [(i, j) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and counts[i, j] > 0]
    pairs = pd.DataFrame([{"model": model, "true_label": CLASSES[i], "predicted_label": CLASSES[j],
                           "rate": cm[i, j], "count": int(counts[i, j])} for i, j in off],
                         columns=["model", "true_label", "predicted_label", "rate", "count"])
    pairs = pairs.sort_values(["rate", "count"], ascending=False, kind="stable").head(10).reset_index(drop=True)
    save_wp5(pairs, "wp5_confused_pairs", ctx.version)

    _plot_confusion(cm, ctx.version)
    wrong = np.flatnonzero(y_true != y_pred)
    # every misclassified test image by row number, for the cross-check with T1.8 label-noise candidates
    save_wp5(pd.DataFrame({"model": model, "image_id": test[wrong], "true_label": np.asarray(CLASSES)[y_true[wrong]],
                           "predicted_label": np.asarray(CLASSES)[y_pred[wrong]]}), "wp5_errors", ctx.version)
    pick = np.sort(np.random.default_rng(SEED).choice(wrong, size=min(n_examples, len(wrong)), replace=False))
    _plot_misclassified(cfg, test[pick], y_true[pick], y_pred[pick], ctx.version)
    return pairs.assign(split_version=ctx.version)


# --- CLI ----------------------------------------------------------------------------------------

# Order of "all": T5.3 first (the others reuse its parameters), the benchmark after the bias results.
TASKS = {
    "classifiers": run_classifiers,
    "ablation": run_ablation,
    "bias": run_bias,
    "roc": run_roc,
    "errors": run_errors,
    "leakage": run_leakage,
    "complexity": run_complexity,
    "benchmark": run_benchmark,
}


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the WP5 experiments (README §5, T5.2 to T5.11).")
    parser.add_argument("task", choices=[*TASKS, "all"])
    parser.add_argument("--features-dir", type=Path, default=FEATURES)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--allow-provisional", action="store_true",
                        help="use a provisional split if data/split.csv (T1.6) is missing; outputs go to */provisional/")
    parser.add_argument("--quick", action="store_true",
                        help="tune and fit on PV-Sub only, for fast first numbers; outputs go to */provisional/")
    args = parser.parse_args(argv)
    cfg = RunConfig(args.features_dir, args.data_dir, args.allow_provisional, args.quick)
    for name in (list(TASKS) if args.task == "all" else [args.task]):
        try:
            df = TASKS[name](cfg)
        except (FileNotFoundError, ValueError) as error:
            if args.task != "all":
                raise
            print(f"{name}: skipped ({error})")
            continue
        print(f"{name}: {len(df)} rows written")


if __name__ == "__main__":
    main()
