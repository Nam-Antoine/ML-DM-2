"""T3.9: train on PlantVillage (lab), test on PlantDoc (field). No PlantDoc image is ever used for training.

The classes are the PlantDoc folders with a PlantVillage class in configs/plantdoc_mapping.csv. The models reuse the
best parameters of T5.3 (protocol, section 5), without new tuning. Two training sets are compared:
  shared  the shared classes only (README T3.9);
  all     the 38 classes, like the model that Mohanty et al. (2016) tested on internet images.

Usage: python -m src.wp3_lab_to_field
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

import src.config as config
import src.plotting as plotting
from src.config import CLASS_TO_ID, CLASSES
from src.io_utils import save_results
from src.wp5_data import FeatureAlignmentError, load_features, load_labels, load_split
from src.wp5_experiments import OFFICIAL, classifier_params, make_tuned

FEATURE_SETS = ("hc_leaf", "vgg16_color")
MODELS = ("forest", "linear_svm")
APPROVED = {"approved", "greg_approved"}  # the statuses that src.wp1_audit accepts
MOHANTY_FIELD_ACCURACY = 0.314


def plantdoc_labels() -> tuple[np.ndarray, str]:
    """Class id of every PlantDoc image (-1: folder without a PlantVillage class), and the state of the mapping.

    Greg approves the mapping (T1.7). Until he does, the candidate classes are used and the results say so.
    """
    mapping = pd.read_csv(config.PLANTDOC_MAPPING_CSV)
    mapped = mapping[mapping["candidate_target_label"].notna()]
    approved = mapped["mapping_status"].str.lower().isin(APPROVED)
    if approved.any():
        mapped, state = mapped[approved], "approved"
    else:
        state = "candidate, not approved yet"
    target = dict(zip(mapped["plantdoc_class"], mapped["candidate_target_label"].map(CLASS_TO_ID)))
    index = pd.read_csv(config.DATA / "plantdoc_metadata.csv", usecols=["image_id", "plantdoc_class"])
    if not np.array_equal(index["image_id"], np.arange(len(index))):
        raise FeatureAlignmentError("plantdoc_metadata.csv: image_id must be the row number 0, 1, 2, ...")
    return index["plantdoc_class"].map(target).fillna(-1).to_numpy(dtype=np.int64), state


def load_plantdoc(feature_set: str, columns: list[str], n_index: int) -> np.ndarray:
    """PlantDoc features with the columns of the PlantVillage file; row i is image i of the PlantDoc index."""
    if feature_set == "hc_leaf":
        X = pd.read_parquet(config.FEATURES / "hc_leaf_plantdoc.parquet")[columns].to_numpy(dtype=np.float32)
    else:
        X = np.load(config.FEATURES / "vgg16_plantdoc.npy").astype(np.float32)
    if len(X) != n_index:
        raise FeatureAlignmentError(f"{feature_set}: {len(X)} PlantDoc rows, but the index has {n_index} rows")
    return X


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    labels = np.unique(y_true)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))}


def run_lab_to_field(version: str = OFFICIAL) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = load_labels(config.FEATURES)
    split = load_split(y, config.DATA)
    params = classifier_params(version)
    field_y, state = plantdoc_labels()
    field = np.flatnonzero(field_y >= 0)
    shared = np.unique(field_y[field])
    test = split.test_idx[np.isin(y[split.test_idx], shared)]
    train_sets = {"shared": split.train_idx[np.isin(y[split.train_idx], shared)], "all": split.train_idx}

    records, per_class = [], []
    for feature_set in FEATURE_SETS:
        X, columns = load_features(feature_set, config.FEATURES)
        X_field = load_plantdoc(feature_set, columns, len(field_y))
        for model in MODELS:
            for train_classes, train in train_sets.items():
                pipe = make_tuned(model, params[model]).fit(X[train], y[train])
                base = {"feature_set": feature_set, "model": model, "train_classes": train_classes,
                        "n_train_classes": len(np.unique(y[train]))}
                scores = {}
                for domain, truth, inputs in (("plantvillage", y[test], X[test]), ("plantdoc", field_y[field], X_field[field])):
                    pred = pipe.predict(inputs)
                    scores[domain] = _scores(truth, pred)
                    records.append(base | {"domain": domain, "n_images": len(truth), "n_test_classes": len(np.unique(truth)),
                                           **scores[domain], "chance": 1 / base["n_train_classes"],
                                           "majority_share": np.bincount(truth).max() / len(truth)})
                    precision, recall, f1, support = precision_recall_fscore_support(
                        truth, pred, labels=shared, average=None, zero_division=0)
                    per_class += [base | {"domain": domain, "label": CLASSES[c], "n_images": int(n), "precision": p,
                                          "recall": r, "f1": f}
                                  for c, p, r, f, n in zip(shared, precision, recall, f1, support)]
                for metric in ("accuracy", "macro_f1"):
                    records[-1][f"{metric}_drop"] = scores["plantvillage"][metric] - scores["plantdoc"][metric]
    table = pd.DataFrame(records).assign(mapping=state, split_version=version)
    classes = pd.DataFrame(per_class).assign(mapping=state, split_version=version)
    save_results(table, "wp3_lab_to_field")
    save_results(classes, "wp3_lab_to_field_classes")
    _plot(table, classes)
    return table, classes


def _class_name(label: str) -> str:
    """Class name that fits in a small figure."""
    name = plotting.short_label(label)
    for long, short in (("Cercospora leaf spot Gray leaf spot", "Gray leaf spot"), ("Tomato: Tomato ", "Tomato: "),
                        ("Spider mites Two-spotted spider mite", "Spider mites"), ("Yellow Leaf Curl Virus", "Yellow leaf curl")):
        name = name.replace(long, short)
    return name


def _plot(table: pd.DataFrame, classes: pd.DataFrame) -> None:
    """fig34: (a) accuracy in the lab and in the field; (b) recall of each class for the best field model."""
    names = {"hc_leaf": "handcrafted", "vgg16_color": "VGG16", "forest": "random forest", "linear_svm": "linear SVM"}
    lab_color, field_color = "#1f77b4", "#d95f02"
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.72})
    shared = table[table.train_classes == "shared"]
    wide = shared.pivot(index=["feature_set", "model"], columns="domain", values="accuracy").sort_values("plantdoc")
    positions = np.arange(len(wide))
    for offset, (domain, label, color) in zip((0.2, -0.2), (("plantvillage", "PlantVillage test (lab)", lab_color),
                                                         ("plantdoc", "PlantDoc (field)", field_color))):
        bars = axes[0].barh(positions + offset, wide[domain], height=0.37, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=6.5, padding=2)
    axes[0].axvline(shared["chance"].iloc[0], color="black", linestyle=":", linewidth=1, label="chance")
    axes[0].set_yticks(positions, [f"{names[f]},\n{names[m]}" for f, m in wide.index], fontsize=7)
    axes[0].grid(axis="y", visible=False)
    axes[0].set(xlabel="accuracy", xlim=(0, 1.12), title="(a) Models")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3, fontsize=7.5)

    field = shared[shared.domain == "plantdoc"]
    best = field.loc[field["macro_f1"].idxmax()]
    part = classes[(classes.train_classes == "shared") & (classes.feature_set == best.feature_set) & (classes.model == best.model)]
    recall = part.pivot(index="label", columns="domain", values="recall").sort_values("plantdoc")
    rows = np.arange(len(recall))
    axes[1].hlines(rows, recall["plantdoc"], recall["plantvillage"], color="#bbbbbb", linewidth=1.2, zorder=1)
    axes[1].scatter(recall["plantvillage"], rows, color=lab_color, s=22, zorder=2)
    axes[1].scatter(recall["plantdoc"], rows, color=field_color, s=22, zorder=2)
    axes[1].set_yticks(rows, [_class_name(label) for label in recall.index], fontsize=6.5)
    axes[1].set(xlabel="recall", xlim=(-0.03, 1.03), title=f"(b) Classes, {names[best.feature_set]}, {names[best.model]}")
    for ax in axes:
        ax.title.set_fontsize(9.5)
    plotting.savefig(fig, "fig34_lab_to_field")


def main() -> None:
    table, _ = run_lab_to_field()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
