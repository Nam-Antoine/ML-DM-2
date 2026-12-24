"""WP2 statistics, PCA and exploratory analysis (T2.1 to T2.7), from pixels and class labels only.

The statistics describe the clean index of WP1. What another work package uses (redundant pairs, PCA) is
fitted on the train split only. Tests use one random image per near-duplicate group (T1.4), because photos of
the same leaf are not independent and would make the p-values too small.

  python -m src.wp2 all          # or: classes pixels tests features pca eigenleaves tsne background shift
"""
from __future__ import annotations

import argparse
from functools import cached_property

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.sparse.linalg import svds
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from statsmodels.stats.multitest import multipletests

import src.config as config
import src.plotting as plotting
from src.config import CLASSES, CROP_COLORS, CROPS, SEED
from src.features import lab_kmeans_mask
from src.io_utils import md5_file, save_results
from src.mining import correlated_pairs
from src.wp4 import FAMILIES, rule_descriptors

CROP_OF = np.array([c.split("___")[0] for c in CLASSES])
HEALTHY = np.array([c.endswith("___healthy") for c in CLASSES])
CHANNELS = ("r", "g", "b", "h", "s", "v", "l", "a", "b_lab")
HEALTHY_COLOR, DISEASED_COLOR = "#1baf7a", "#4a3aa7"
LAB_COLOR, FIELD_COLOR = "#1f77b4", "#d95f02"  # the colours of fig34
MAX_Z = 5  # the same limit as T4.2
KEY_DESCRIPTORS = {
    "mean hue": "col_hsv_mean_h", "mean a*": "col_lab_mean_a", "yellow ratio": "les_yellow_ratio",
    "brown ratio": "les_brown_ratio", "lesion ratio": "les_area_ratio", "GLCM contrast": "tex_glcm_contrast_00",
    "LBP entropy": "lbp_entropy",
}


def crop_name(crop: str) -> str:
    return plotting.short_label(f"{crop}___x").split(":")[0]


def class_name(label: str) -> str:
    """Class name that fits in a small figure."""
    name = plotting.short_label(label)
    for long, short in (("Cercospora leaf spot Gray leaf spot", "Gray leaf spot"), ("Tomato: Tomato ", "Tomato: "),
                        ("Spider mites Two-spotted spider mite", "Spider mites"), ("Yellow Leaf Curl Virus", "Yellow leaf curl"),
                        ("Leaf blight (Isariopsis Leaf Spot)", "Leaf blight"), ("Haunglongbing (Citrus greening)", "Greening"),
                        ("Esca (Black Measles)", "Esca")):
        name = name.replace(long, short)
    return name


class Data:
    """Labels, split and features; row i is image i of the index (README §2.3, rule 5)."""

    def __init__(self) -> None:
        self.meta = pd.read_csv(config.DATA / "metadata.csv", usecols=["image_id", "label", "color_path"])
        split = pd.read_csv(config.DATA / "split.csv")
        self.y = self.meta["label"].map(config.CLASS_TO_ID).to_numpy()
        self.clean = np.sort(split["image_id"].to_numpy())
        self.train = np.sort(split.loc[split["split"] == "train", "image_id"].to_numpy())
        self.test = np.sort(split.loc[split["split"] == "test", "image_id"].to_numpy())
        self.groups = np.full(len(self.y), -1)
        self.groups[split["image_id"]] = split["group_id"]
        self.sub = np.sort(pd.read_csv(config.DATA / "subset_index.csv")["image_id"].to_numpy())

    @cached_property
    def hc(self) -> pd.DataFrame:
        X = pd.read_parquet(config.FEATURES / "hc_leaf.parquet")
        labels = np.load(config.FEATURES / "class_labels.npy")
        if len(X) != len(self.y) or not np.array_equal(labels, self.meta["label"].to_numpy(dtype=str)):
            raise ValueError("the features and data/metadata.csv are not in the same row order")
        return X

    @cached_property
    def one_per_group(self) -> np.ndarray:
        """One random clean image of every near-duplicate group."""
        rows = np.random.default_rng(SEED).permutation(self.clean)
        return np.sort(rows[np.unique(self.groups[rows], return_index=True)[1]])


# --- T2.1 class distribution ---------------------------------------------------------------------

def imbalance(counts) -> tuple[float, float]:
    """Largest / smallest class, and Shannon entropy divided by its maximum log(K) (1 = balanced)."""
    counts = np.asarray(counts, dtype=float)
    p = counts / counts.sum()
    return counts.max() / counts.min(), float(-(p * np.log(p)).sum() / np.log(len(p)))


def run_classes(d: Data) -> pd.DataFrame:
    levels = {"class": np.array(CLASSES)[d.y], "crop": CROP_OF[d.y],
              "health": np.where(HEALTHY[d.y], "healthy", "diseased")}
    rows, summary = [], []
    for level, values in levels.items():
        table = pd.DataFrame({name: pd.Series(values[idx]).value_counts()
                              for name, idx in (("clean", d.clean), ("train", d.train), ("test", d.test))}).sort_index()
        rows += [{"level": level, "name": n, "images": r.clean, "train_images": r.train, "test_images": r.test,
                  "share": r.clean / len(d.clean)} for n, r in table.iterrows()]
        for part in table:
            ratio, entropy = imbalance(table[part])
            summary.append({"level": level, "part": part, "n_values": len(table), "images": table[part].sum(),
                            "largest": table[part].idxmax(), "smallest": table[part].idxmin(),
                            "imbalance_ratio": ratio, "normalised_entropy": entropy})
    out = pd.DataFrame(rows)
    save_results(out, "wp2_class_stats")
    save_results(pd.DataFrame(summary), "wp2_imbalance")

    part = out[out.level == "class"].sort_values("images")
    healthy = part["name"].str.endswith("___healthy").to_numpy()
    fig, ax = plt.subplots(figsize=(5.2, 6.8))
    y = np.arange(len(part))
    for flag, color, name in ((True, HEALTHY_COLOR, "healthy"), (False, DISEASED_COLOR, "diseased")):
        ax.barh(y[healthy == flag], part["images"][healthy == flag], height=0.72, color=color, label=name)
    for i, n in enumerate(part["images"]):
        ax.text(n + 50, i, f"{n:,}", va="center", fontsize=6.5)
    ax.set_yticks(y, [class_name(c) for c in part["name"]], fontsize=7)
    ax.set(xlabel="number of images (after cleaning)", xlim=(0, part["images"].max() * 1.1))
    ax.margins(y=0.01)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    plotting.savefig(fig, "fig21_class_distribution")
    return out


# --- T2.2 pixel statistics -----------------------------------------------------------------------

def _hue(pixels: np.ndarray, bins: int = 36) -> np.ndarray:
    return np.histogram(pixels, bins=bins, range=(0, 180))[0].astype(float)


def pixel_sums(path) -> tuple[np.ndarray, np.ndarray]:
    """Sums over the leaf and over the background of one image, without CLAHE.

    Shape (2 regions, 1 + 9 + 9 + 2): number of pixels, sum and sum of squares of each channel, and the sum of
    cos and sin of the hue, because the hue is an angle. Also the hue histogram of the leaf (36 bins of 10 deg).
    """
    cv2.setNumThreads(1)
    rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = lab_kmeans_mask(rgb).astype(bool)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)  # L* in 0-100, a* and b* centred on 0
    values = np.concatenate([rgb, hsv, lab], axis=2, dtype=np.float64)
    out = []
    for region in (mask, ~mask):
        v = values[region]
        angle = np.deg2rad(2 * v[:, 3])
        out.append(np.r_[len(v), v.sum(axis=0), (v ** 2).sum(axis=0), np.cos(angle).sum(), np.sin(angle).sum()])
    return np.stack(out), _hue(hsv[..., 0][mask])


def region_stats(total: np.ndarray) -> dict[str, float]:
    """Mean and variance per channel from the sums of pixel_sums; circular mean and variance for the hue."""
    n = total[0]
    mean, square = total[1:10] / n, total[10:19] / n
    out = {}
    for i, channel in enumerate(CHANNELS):
        if channel == "h":
            c, s = total[19] / n, total[20] / n
            out["h_mean_deg"] = float(np.degrees(np.arctan2(s, c)) % 360)
            out["h_circular_var"] = float(1 - np.hypot(c, s))
        else:
            out[f"{channel}_mean"], out[f"{channel}_var"] = float(mean[i]), float(square[i] - mean[i] ** 2)
    return out


def run_pixels(d: Data) -> pd.DataFrame:
    """Leaf and background statistics on PV-Sub (at most 300 images per class)."""
    paths = [config.ROOT / p for p in d.meta["color_path"].iloc[d.sub]]
    sums, hues = zip(*Parallel(n_jobs=-2, batch_size=32)(delayed(pixel_sums)(p) for p in paths))
    sums, hues, y = np.stack(sums), np.stack(hues), d.y[d.sub]
    share = sums[:, :, 0] / sums[:, :, 0].sum(axis=1, keepdims=True)
    rows = []
    for c in np.unique(y):
        for r, region in enumerate(("leaf", "background")):
            rows.append({"label": CLASSES[c], "region": region, "n_images": int((y == c).sum()),
                         "mean_pixel_share": share[y == c, r].mean(), **region_stats(sums[y == c, r].sum(axis=0))})
    out = pd.DataFrame(rows)
    save_results(out, "wp2_pixel_stats")

    # average leaf of each class, on all clean images
    pixels = np.load(config.FEATURES / "pixels64.npy", mmap_mode="r")
    fig, axes = plt.subplots(5, 8, figsize=(7.6, 5.6))
    for ax in axes.flat:
        ax.axis("off")
    for c, ax in enumerate(axes.flat[:len(CLASSES)]):
        rows_c = d.clean[d.y[d.clean] == c]
        ax.imshow(pixels[rows_c].mean(axis=0).reshape(64, 64, 3).round().astype(np.uint8))
        ax.set_title(class_name(CLASSES[c]).replace(": ", "\n"), fontsize=5.8, pad=2)
    fig.subplots_adjust(hspace=0.42, wspace=0.08)
    plotting.savefig(fig, "fig22_mean_leaves")

    # hue histogram of the leaf, one panel per crop
    multi = [c for c in CROPS if (CROP_OF == c).sum() > 1]
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 5.6), sharex=True)
    centers = np.arange(36) * 10 + 5
    for ax, crop in zip(axes.flat, multi):
        for c in np.flatnonzero(CROP_OF == crop):
            h = hues[y == c].sum(axis=0)
            ax.plot(centers, h / h.sum(), color=HEALTHY_COLOR if HEALTHY[c] else DISEASED_COLOR,
                    lw=2 if HEALTHY[c] else 0.9, alpha=1 if HEALTHY[c] else 0.65, zorder=3 if HEALTHY[c] else 2)
        ax.set(title=crop_name(crop), xlim=(0, 240), ylim=(0, None))
    for ax in axes[-1]:
        ax.set_xlabel("hue (degrees)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of leaf pixels")
    handles = [plt.Line2D([], [], color=HEALTHY_COLOR, lw=2), plt.Line2D([], [], color=DISEASED_COLOR, lw=0.9)]
    fig.tight_layout()
    fig.legend(handles, ["healthy class", "one diseased class per line"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    plotting.savefig(fig, "fig23_hue_histograms")
    return out


# --- T2.3 hypothesis tests -----------------------------------------------------------------------

def cliffs_delta(a, b) -> tuple[float, float]:
    """Cliff's delta = P(a > b) - P(a < b), and the p-value of the Mann-Whitney U test."""
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(2 * u / (len(a) * len(b)) - 1), float(p)


def magnitude(delta: float) -> str:
    """Usual limits of |delta| (Romano et al., 2006)."""
    size = abs(delta)
    return "negligible" if size < 0.147 else "small" if size < 0.33 else "medium" if size < 0.474 else "large"


def run_tests(d: Data) -> pd.DataFrame:
    rows = d.one_per_group
    X = d.hc.iloc[rows]
    X = X.assign(lbp_entropy=rule_descriptors(X)["lbp_entropy"])
    y, records = d.y[rows], []
    for crop in CROPS:
        ids = np.flatnonzero(CROP_OF == crop)
        healthy = [c for c in ids if HEALTHY[c]]
        if not healthy or len(ids) < 2:
            continue
        for name, column in KEY_DESCRIPTORS.items():
            h = X[column].to_numpy(dtype=float)[y == healthy[0]]
            for c in (c for c in ids if not HEALTHY[c]):
                s = X[column].to_numpy(dtype=float)[y == c]
                delta, p = cliffs_delta(s, h)
                normal = [stats.normaltest(v).pvalue if v.std() > 0 else np.nan for v in (h, s)]
                records.append({"crop": crop, "label": CLASSES[c], "descriptor": name, "n_healthy": len(h),
                                "n_diseased": len(s), "median_healthy": np.median(h), "median_diseased": np.median(s),
                                "normality_p_healthy": normal[0], "normality_p_diseased": normal[1],
                                "mannwhitney_p": p, "cliffs_delta": delta, "magnitude": magnitude(delta)})
    out = pd.DataFrame(records)
    out.insert(out.columns.get_loc("mannwhitney_p") + 1, "holm_p", multipletests(out["mannwhitney_p"], method="holm")[1])
    out["significant"] = out["holm_p"] < 0.05
    save_results(out, "wp2_tests")
    out["large"] = out["significant"] & (out["magnitude"] == "large")
    summary = out.groupby(["crop", "descriptor"], sort=False).agg(
        n_diseases=("label", "size"), n_significant=("significant", "sum"), n_large=("large", "sum"),
        median_abs_delta=("cliffs_delta", lambda v: v.abs().median())).reset_index()
    total = out.groupby("descriptor", sort=False).agg(
        n_diseases=("label", "size"), n_significant=("significant", "sum"), n_large=("large", "sum"),
        median_abs_delta=("cliffs_delta", lambda v: v.abs().median())).reset_index()
    summary = pd.concat([summary, total.assign(crop="__ALL__")], ignore_index=True)
    save_results(summary, "wp2_tests_summary")
    return out


# --- T2.4 feature analysis -----------------------------------------------------------------------

def feature_checks(X: pd.DataFrame, near_constant: float = 1e-3, unique_share: float = 0.95) -> pd.DataFrame:
    """Is the data relevant? (DM2.5) Variance after min-max scaling, most frequent value and unique values."""
    low, high = X.min(), X.max()
    scaled = (X - low) / (high - low).replace(0, 1)
    out = pd.DataFrame({"feature": X.columns, "family": [FAMILIES[c[:4]] for c in X.columns],
                        "minmax_variance": scaled.var(ddof=0).to_numpy(),
                        "share_most_frequent_value": [X[c].value_counts(normalize=True).iloc[0] for c in X],
                        "share_unique_values": (X.nunique() / len(X)).to_numpy()})
    out["near_constant"] = out["minmax_variance"] < near_constant
    # expected for a continuous measure; only a problem for a feature that acts as an identifier
    out["almost_only_unique"] = out["share_unique_values"] > unique_share
    return out


def run_features(d: Data) -> pd.DataFrame:
    X = d.hc.iloc[d.train].astype(float)
    checks = feature_checks(X)
    save_results(checks, "wp2_feature_checks")
    pairs = correlated_pairs(X)
    order = pairs["pearson_r"].abs().sort_values(ascending=False).index
    pairs = pairs.loc[order].reset_index(drop=True)
    pairs["family_a"], pairs["family_b"] = ([FAMILIES[f[:4]] for f in pairs[c]] for c in ("feature_a", "feature_b"))
    save_results(pairs, "wp2_redundant_pairs")

    # the covariance matrix of the z-scores is the Pearson correlation matrix
    Z = StandardScaler().fit_transform(X)
    R = Z.T @ Z / len(Z)
    save_results(pd.DataFrame(R, columns=X.columns).assign(feature=X.columns)[["feature", *X.columns]], "wp2_correlation")
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    image = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    families = checks["family"].to_numpy()
    starts = np.flatnonzero(np.r_[True, families[1:] != families[:-1]])
    ends = np.r_[starts[1:], len(families)]
    for s in starts[1:]:
        ax.axhline(s - 0.5, color="black", lw=0.7)
        ax.axvline(s - 0.5, color="black", lw=0.7)
    middle = (starts + ends - 1) / 2
    ax.set_yticks(middle, [f"{families[s]} ({e - s})" for s, e in zip(starts, ends)])
    ax.set_xticks(middle, [families[s] for s in starts], rotation=30)
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Pearson correlation r", shrink=0.85)
    plotting.savefig(fig, "fig24_correlation")
    return pairs


# --- T2.5 PCA, eigenleaves, t-SNE ----------------------------------------------------------------

def pca_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA in the steps of the course (DM3): mean, eigenvalues (largest first), eigenvectors in columns."""
    mean = X.mean(axis=0)                             # 1. center the data
    centered = X - mean
    covariance = centered.T @ centered / len(X)       # 2. covariance matrix, 1/n as in the course
    values, vectors = np.linalg.eigh(covariance)      # 3. eigenvalues and eigenvectors
    order = np.argsort(values)[::-1]
    return mean, np.maximum(values[order], 0), vectors[:, order]


def n_components(values: np.ndarray, share: float) -> int:
    """4. The smallest p that keeps this share of the variance."""
    return int(np.searchsorted(np.cumsum(values) / values.sum(), share) + 1)


def scaled(X: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """z-scores fitted on fit_rows and limited to [-5, 5], as in T4.2."""
    return np.clip(StandardScaler().fit(X[fit_rows]).transform(X), -MAX_Z, MAX_Z)


def run_pca(d: Data) -> pd.DataFrame:
    from sklearn.decomposition import PCA

    Z = scaled(d.hc.to_numpy(dtype=float), d.train)
    mean, values, vectors = pca_fit(Z[d.train])
    reference = PCA(svd_solver="full").fit(Z[d.train])
    ratio = values / values.sum()
    projected = (Z - mean) @ vectors                  # 5. projection
    cov = np.cov(projected[d.train].T, bias=True)
    off = np.abs(cov - np.diag(np.diag(cov))).max() / cov.max()
    p80, p90 = n_components(values, 0.8), n_components(values, 0.9)
    save_results(pd.DataFrame({"component": np.arange(1, len(values) + 1), "eigenvalue": values,
                               "explained_variance": ratio, "cumulative_variance": np.cumsum(ratio)}), "wp2_pca")
    top = pd.DataFrame(vectors[:, :3], columns=["pc1", "pc2", "pc3"]).assign(feature=d.hc.columns)
    save_results(top[["feature", "pc1", "pc2", "pc3"]], "wp2_pca_loadings")
    save_results(pd.DataFrame([{
        "n_features": len(values), "p_80": p80, "p_90": p90, "pc1_share": ratio[0], "pc2_share": ratio[1],
        "max_offdiagonal_over_max_variance": off,
        "max_difference_with_sklearn": np.abs(ratio - reference.explained_variance_ratio_).max(),
        "min_abs_cosine_with_sklearn_first10": np.abs((vectors[:, :10] * reference.components_[:10].T).sum(axis=0)).min(),
    }]), "wp2_pca_summary")

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    k = np.arange(1, 61)
    axes[0].plot(k, np.cumsum(ratio)[:60], color=LAB_COLOR, lw=2)
    axes[0].bar(k, ratio[:60], color=LAB_COLOR, alpha=0.45, width=0.8)
    for p, share in ((p80, 0.8), (p90, 0.9)):
        axes[0].plot([p, p], [0, share], color="#555555", lw=0.8, ls=":")
        axes[0].annotate(f"p = {p}\n({share:.0%})", (p, share), xytext=(4, -22), textcoords="offset points", fontsize=7)
    axes[0].set(xlabel="component", ylabel="share of the variance", ylim=(0, 1), title="(a) Scree plot and cumulative variance")
    sub, rng = d.sub, np.random.default_rng(SEED)
    shown = rng.permutation(sub)
    crops = {"Orange": "#eda100", "Soybean": "#2a78d6", "Strawberry": "#e34948"}  # 14 colours cannot be told apart
    colors = [crops.get(c, "#d9d9d9") for c in CROP_OF[d.y[shown]]]
    back = np.argsort([c != "#d9d9d9" for c in colors], kind="stable")
    axes[1].scatter(*projected[shown[back], :2].T, c=np.array(colors)[back], s=2, alpha=0.6, lw=0, rasterized=True)
    axes[1].legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (*crops.values(), "#d9d9d9")],
                   [*crops, "11 other crops"], frameon=False, fontsize=7, loc="upper left")
    axes[2].scatter(*projected[shown, :2].T, c=np.where(HEALTHY[d.y[shown]], HEALTHY_COLOR, DISEASED_COLOR), s=2, alpha=0.5, lw=0, rasterized=True)
    axes[2].legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (HEALTHY_COLOR, DISEASED_COLOR)],
                   ["healthy", "diseased"], frameon=False, fontsize=7)
    for ax, title in zip(axes[1:], ("(b) Crop", "(c) Healthy or diseased")):
        ax.set(xlabel=f"PC1 ({ratio[0]:.0%})", ylabel=f"PC2 ({ratio[1]:.0%})", title=title)
    fig.tight_layout()
    plotting.savefig(fig, "fig25_pca")
    return top


def run_eigenleaves(d: Data, k: int = 100, n_test: int = 2000) -> pd.DataFrame:
    """PCA of 64 x 64 x 3 images. d = 12,288 is large, so the eigenvectors come from an SVD (DM3)."""
    pixels = np.load(config.FEATURES / "pixels64.npy", mmap_mode="r")
    X = pixels[d.sub].astype(np.float32)
    held = np.sort(np.random.default_rng(SEED).choice(d.test, min(n_test, len(d.test)), replace=False))
    mean = X.mean(axis=0)
    centered = X - mean
    total = float((centered.astype(np.float64) ** 2).sum())
    _, s, Vt = svds(centered, k=k, random_state=SEED)
    order = np.argsort(s)[::-1]
    s, Vt = s[order], Vt[order]
    T = pixels[held].astype(np.float32) - mean
    n, dim = X.shape
    rows = []
    for p in (5, 20, 50, 100):
        V = Vt[:p]
        rmse = {name: float(np.sqrt(np.mean((A - (A @ V.T) @ V) ** 2))) for name, A in (("sub", centered), ("test", T))}
        rows.append({"p": p, "explained_variance": float((s[:p] ** 2).sum() / total), "rmse_pv_sub": rmse["sub"],
                     "rmse_test": rmse["test"], "n_images": n, "n_values_per_image": dim,
                     "compression_ratio": n * dim / (n * p + p * dim + dim),  # scores + eigenvectors + mean
                     "compression_ratio_scores_only": dim / p})
    out = pd.DataFrame(rows)
    save_results(out, "wp2_eigenleaves")

    fig, axes = plt.subplots(4, 9, figsize=(9, 4.6))
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(mean.reshape(64, 64, 3).round().astype(np.uint8))
    axes[0, 0].set_title("mean leaf", fontsize=7)
    for i in range(8):
        v = Vt[i].reshape(64, 64, 3)
        axes[0, i + 1].imshow(np.clip(0.5 + v / (2 * np.abs(v).max()), 0, 1))
        axes[0, i + 1].set_title(f"PC{i + 1} ({s[i] ** 2 / total:.0%})", fontsize=7)
    examples = [held[np.flatnonzero(CROP_OF[d.y[held]] == c)[0]] for c in ("Tomato", "Grape", "Corn_(maize)")]
    for line, row in enumerate(examples, start=1):
        image = pixels[row].astype(np.float32)
        shown = [(image, "original")] + [(mean + (image - mean) @ Vt[:p].T @ Vt[:p], f"p = {p}") for p in (5, 20, 50, 100)]
        for column, (values, title) in enumerate(shown):
            ax = axes[line, column + 2]
            ax.imshow(np.clip(values, 0, 255).reshape(64, 64, 3).astype(np.uint8))
            if line == 1:
                ax.set_title(title, fontsize=7)
        axes[line, 1].text(1, 0.5, class_name(CLASSES[d.y[row]]).replace(": ", "\n"), fontsize=6.5, ha="right", va="center",
                           transform=axes[line, 1].transAxes)
    plotting.savefig(fig, "fig29_eigenleaves")
    return out


def neighbour_agreement(X: np.ndarray, labels: np.ndarray, groups: np.ndarray, k: int = 10) -> float:
    """Mean share of the k nearest neighbours with the same label, without near-duplicates of the image."""
    index = NearestNeighbors(n_neighbors=min(k * 5 + 1, len(X))).fit(X).kneighbors(X, return_distance=False)
    shares = []
    for i, near in enumerate(index):
        near = near[(near != i) & (groups[near] != groups[i])][:k]
        if len(near):
            shares.append(np.mean(labels[near] == labels[i]))
    return float(np.mean(shares))


def _embedding(X: np.ndarray, n_pcs: int = 50) -> tuple[np.ndarray, np.ndarray]:
    mean, _, vectors = pca_fit(X.astype(float))
    Z = (X - mean) @ vectors[:, :n_pcs]
    return Z, TSNE(perplexity=30, init="pca", random_state=SEED, n_jobs=-1).fit_transform(Z.astype(np.float32))


def densest_point(E: np.ndarray, k: int = 50) -> np.ndarray:
    """The point with the closest k-th neighbour: a crop can have several clusters, so its median can be empty."""
    k = min(k, len(E))
    distance = NearestNeighbors(n_neighbors=k).fit(E).kneighbors(E)[0][:, -1]
    return E[np.argmin(distance)]


def run_tsne(d: Data) -> pd.DataFrame:
    spaces = {"handcrafted": scaled(d.hc.to_numpy(dtype=float), d.train)[d.sub],
              "VGG16": np.load(config.FEATURES / "vgg16_color.npy", mmap_mode="r")[d.sub].astype(float)}
    y = d.y[d.sub]
    targets = {"crop": CROP_OF[y], "class": y, "health": HEALTHY[y]}
    rows, fig = [], plt.figure(figsize=(7.6, 7.2))
    axes = fig.subplots(2, 2)
    shown = np.random.default_rng(SEED).permutation(len(y))
    for line, (name, X) in enumerate(spaces.items()):
        Z, E = _embedding(X)
        for target, labels in targets.items():
            share = pd.Series(labels).value_counts(normalize=True)
            rows.append({"space": name, "target": target, "same_label_share_10nn": neighbour_agreement(Z, labels, d.groups[d.sub]),
                         "same_label_share_random": float((share ** 2).sum()), "n_images": len(y)})
        for column, colors in enumerate(([CROP_COLORS[c] for c in CROP_OF[y[shown]]],
                                         np.where(HEALTHY[y[shown]], HEALTHY_COLOR, DISEASED_COLOR))):
            ax = axes[line, column]
            ax.scatter(*E[shown].T, c=colors, s=2, lw=0, alpha=0.6, rasterized=True)
            ax.set(xticks=[], yticks=[], title=f"({'abcd'[2 * line + column]}) {name}: {('crop', 'healthy or diseased')[column]}")
        for crop in CROPS:
            at = densest_point(E[CROP_OF[y] == crop])
            axes[line, 0].text(*at, crop_name(crop), fontsize=6.5, ha="center", weight="bold",
                               bbox={"fc": "white", "ec": "none", "alpha": 0.6, "pad": 0.5})
    axes[0, 1].legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (HEALTHY_COLOR, DISEASED_COLOR)],
                      ["healthy", "diseased"], frameon=False)
    fig.tight_layout()
    plotting.savefig(fig, "fig26_tsne")
    out = pd.DataFrame(rows)
    save_results(out, "wp2_neighbours")
    return out


# --- T2.6 background -----------------------------------------------------------------------------

def background_colour(rgb: np.ndarray) -> pd.DataFrame:
    """Brightness (V), saturation and hue in degrees of mean RGB colours."""
    hsv = cv2.cvtColor((np.asarray(rgb, dtype=np.float32) / 255)[None], cv2.COLOR_RGB2HSV)[0]
    return pd.DataFrame({"brightness": hsv[:, 2] * 255, "saturation": hsv[:, 1], "hue": hsv[:, 0]})


def kruskal(values: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """H, p-value and effect size epsilon squared = H / (n - 1), between 0 and 1."""
    h, p = stats.kruskal(*(values[labels == c] for c in np.unique(labels)))
    return float(h), float(p), float(h / (len(values) - 1))


def run_background(d: Data) -> pd.DataFrame:
    B = pd.read_parquet(config.FEATURES / "background.parquet")
    border = B[[f"bg_border_{i:02d}" for i in range(24)]].to_numpy().reshape(-1, 8, 3).mean(axis=1)
    regions = {"8 border pixels": background_colour(border), "10-pixel frame": background_colour(B.iloc[:, 24:27].to_numpy())}
    rows, y = d.one_per_group, d.y[d.one_per_group]
    records = []
    for region, table in regions.items():
        for name in table:
            v = table[name].to_numpy(dtype=float)
            if name == "hue":  # an angle: cut the circle opposite to the mean, so that ranks have a meaning
                angle = np.deg2rad(v[rows])
                mean = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()))
                v = (v - mean + 180) % 360
            for scope in ("all classes", *[c for c in CROPS if (CROP_OF == c).sum() > 1]):
                use = np.ones(len(rows), bool) if scope == "all classes" else CROP_OF[y] == scope
                h, p, e2 = kruskal(v[rows][use], y[use])
                records.append({"region": region, "measure": name, "scope": scope, "n_classes": len(np.unique(y[use])),
                                "n_images": int(use.sum()), "kruskal_h": h, "p_value": p, "epsilon_squared": e2})
    out = pd.DataFrame(records)
    out.insert(out.columns.get_loc("p_value") + 1, "holm_p", multipletests(out["p_value"], method="holm")[1])
    save_results(out, "wp2_background_tests")

    frame = regions["10-pixel frame"].iloc[rows].assign(label=y)
    order = frame.groupby("label")["brightness"].median().sort_values().index.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 6.6), sharey=True)
    for ax, name, label in zip(axes, ("brightness", "saturation"), ("brightness of the frame (V, 0-255)", "saturation of the frame (0-1)")):
        boxes = ax.boxplot([frame.loc[frame.label == c, name] for c in order], orientation="horizontal", widths=0.65, patch_artist=True,
                           flierprops={"markersize": 1, "markeredgecolor": "#999999"}, medianprops={"color": "black"})
        for box, c in zip(boxes["boxes"], order):
            box.set(facecolor=HEALTHY_COLOR if HEALTHY[c] else "#b9b2e3", linewidth=0.6)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(1, len(order) + 1), [class_name(CLASSES[c]) for c in order], fontsize=6.5)
    fig.tight_layout()
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (HEALTHY_COLOR, "#b9b2e3")], ["healthy", "diseased"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    plotting.savefig(fig, "fig27_background")
    return out


# --- T2.7 lab to field ---------------------------------------------------------------------------

def balanced_rows(y_lab: np.ndarray, y_field: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """The same number of images per class in both domains, so that the class shares cannot look like a shift."""
    rng = np.random.default_rng(seed)
    lab, field = [], []
    for c in np.intersect1d(y_lab, y_field[y_field >= 0]):
        a, b = np.flatnonzero(y_lab == c), np.flatnonzero(y_field == c)
        n = min(len(a), len(b))
        lab.append(rng.choice(a, n, replace=False))
        field.append(rng.choice(b, n, replace=False))
    return np.sort(np.concatenate(lab)), np.sort(np.concatenate(field))


def shift_table(lab: pd.DataFrame, field: pd.DataFrame) -> pd.DataFrame:
    """KS statistic and standardised mean difference (field - lab, divided by the pooled standard deviation)."""
    records = []
    for name in lab:
        a, b = lab[name].to_numpy(dtype=float), field[name].to_numpy(dtype=float)
        ks = stats.ks_2samp(a, b)
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        records.append({"feature": name, "family": FAMILIES[name[:4]], "mean_lab": a.mean(), "mean_field": b.mean(),
                        "smd": (b.mean() - a.mean()) / pooled if pooled else 0.0, "ks": ks.statistic, "ks_p": ks.pvalue})
    out = pd.DataFrame(records)
    out["ks_holm_p"] = multipletests(out["ks_p"], method="holm")[1]
    return out.sort_values("ks", ascending=False, ignore_index=True)


def domain_scores(X: np.ndarray, domain: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold decision values of a linear SVM, 5 folds, near-duplicate groups on one side."""
    scores = np.empty(len(X))
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, domain, groups):
        model = make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000, random_state=SEED))
        scores[test] = model.fit(X[train], domain[train]).decision_function(X[test])
    return scores


def plantdoc_copies(meta: pd.DataFrame, hashes) -> pd.DataFrame:
    """PlantDoc files with exactly the same bytes, one row per set, and whether their classes differ."""
    table = meta.assign(md5=list(hashes))
    table = table[table.duplicated("md5", keep=False)]
    return pd.DataFrame([{"image_ids": " ".join(map(str, g["image_id"])), "classes": "; ".join(sorted(set(g["plantdoc_class"]))),
                          "label_conflict": g["plantdoc_class"].nunique() > 1} for _, g in table.groupby("md5", sort=False)],
                        columns=["image_ids", "classes", "label_conflict"])


def shift_by_size(lab: pd.DataFrame, field: pd.DataFrame, short_side: np.ndarray, features) -> pd.DataFrame:
    """KS statistic against the lab in each quartile of the field image size: is the shift only a resizing effect?"""
    quartile = pd.qcut(short_side, 4, labels=False)
    return pd.DataFrame([{"feature": f, "size_quartile": q + 1, "median_short_side_px": np.median(short_side[quartile == q]),
                          "median_lab": lab[f].median(), "median_field": field[f][quartile == q].median(),
                          "ks": stats.ks_2samp(lab[f], field[f][quartile == q]).statistic} for f in features for q in range(4)])


def run_shift(d: Data) -> pd.DataFrame:
    from src.wp3_lab_to_field import plantdoc_labels

    y_field, state = plantdoc_labels()
    pool = d.one_per_group  # photos of one leaf count once
    lab, field = balanced_rows(d.y[pool], y_field)
    lab = pool[lab]
    X_lab = d.hc.iloc[lab]
    X_field = pd.read_parquet(config.FEATURES / "hc_leaf_plantdoc.parquet")[d.hc.columns].iloc[field]
    vgg_lab = np.load(config.FEATURES / "vgg16_color.npy", mmap_mode="r")[lab]
    vgg_field = np.load(config.FEATURES / "vgg16_plantdoc.npy")[field]
    out = shift_table(X_lab, X_field).assign(n_per_domain=len(lab), mapping=state)
    save_results(out, "wp2_shift")
    meta = pd.read_csv(config.DATA / "plantdoc_metadata.csv", usecols=["image_id", "path", "plantdoc_class", "width", "height"])
    save_results(plantdoc_copies(meta, [md5_file(config.ROOT / p) for p in meta["path"]]), "wp2_plantdoc_copies")
    short_side = meta[["width", "height"]].min(axis=1).to_numpy()[field]
    save_results(shift_by_size(X_lab, X_field, short_side, out["feature"].head(5)), "wp2_shift_by_size")

    domain = np.r_[np.zeros(len(lab), int), np.ones(len(field), int)]
    groups = np.r_[d.groups[lab], d.groups.max() + 1 + np.arange(len(field))]
    hc = np.vstack([X_lab, X_field]).astype(float)
    families = np.array([FAMILIES[c[:4]] for c in d.hc])
    sets = {"handcrafted": hc, "VGG16": np.vstack([vgg_lab, vgg_field]).astype(float)}
    sets |= {f: hc[:, families == f] for f in FAMILIES.values()}
    rows, curves = [], {}
    for name, X in sets.items():
        scores = domain_scores(X, domain, groups)
        curves[name] = roc_curve(domain, scores)[:2], roc_auc_score(domain, scores)
        rows.append({"feature_set": name, "n_features": X.shape[1], "auc": curves[name][1],
                     "accuracy": float(((scores > 0) == domain).mean()), "n_per_domain": len(lab), "mapping": state})
    save_results(pd.DataFrame(rows), "wp2_domain_classifier")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    top = out.groupby("family").head(3).sort_values("ks")  # the 3 largest of each family
    axes[0].barh([f.replace("col_", "").replace("tex_", "").replace("les_", "").replace("shp_", "").replace("_", " ") + f" ({family})" for f, family in zip(top.feature, top.family)],
                 top["ks"], color=[LAB_COLOR if s < 0 else FIELD_COLOR for s in top["smd"]], height=0.7)
    axes[0].set(xlabel="KS statistic", xlim=(0, 1), title="(a) Largest shifts of each family")
    axes[0].tick_params(axis="y", labelsize=6.5)
    axes[0].grid(axis="y", visible=False)
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (FIELD_COLOR, LAB_COLOR)], ["higher in the field", "lower in the field"],
                   fontsize=6.5, loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=2, frameon=False)
    clipped = scaled(hc, np.flatnonzero(domain == 0))
    _, E = _embedding(clipped)
    shown = np.random.default_rng(SEED).permutation(len(E))
    axes[1].scatter(*E[shown].T, c=np.where(domain[shown] == 1, FIELD_COLOR, LAB_COLOR), s=4, lw=0, alpha=0.6, rasterized=True)
    axes[1].set(xticks=[], yticks=[], title="(b) Joint t-SNE, handcrafted")
    axes[1].legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (LAB_COLOR, FIELD_COLOR)],
                   ["PlantVillage (lab)", "PlantDoc (field)"], fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    styles = {"handcrafted": ("#333333", "-"), "VGG16": ("#eda100", "-"), "shape": ("#e87ba4", "--"), "lesion": ("#008300", ":")}
    for name, (color, style) in styles.items():
        (fpr, tpr), auc = curves[name]
        axes[2].plot(fpr, tpr, color=color, ls=style, lw=2, label=f"{name} (AUC {auc:.3f})")
    axes[2].plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8)
    axes[2].set(xlabel="false positive rate", ylabel="true positive rate", title="(c) Domain classifier, ROC")
    axes[2].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    plotting.savefig(fig, "fig28_shift")
    return out


TASKS = {"classes": run_classes, "pixels": run_pixels, "tests": run_tests, "features": run_features, "pca": run_pca,
         "eigenleaves": run_eigenleaves, "tsne": run_tsne, "background": run_background, "shift": run_shift}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="WP2: statistics, PCA and exploratory analysis.")
    parser.add_argument("tasks", nargs="+", choices=[*TASKS, "all"])
    args = parser.parse_args(argv)
    d = Data()
    for name in TASKS if "all" in args.tasks else args.tasks:
        print(f"--- {name}")
        print(TASKS[name](d).head(12).to_string())


if __name__ == "__main__":
    main()
