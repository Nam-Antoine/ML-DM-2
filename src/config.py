"""Shared paths, seed, class order and colour palette (README §2.3, T0.4)."""
from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PV_ROOT = RAW / "plantvillage"          # contains raw/{color,grayscale,segmented}/<class>/<file>
PV_HF = PV_ROOT / "hf"                  # files of the Hugging Face repo mohanty/PlantVillage
PD_ROOT = RAW / "plantdoc" / "PlantDoc-Dataset"   # contains train/<class>/, test/<class>/
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CONFIGS = ROOT / "configs"
DOCS = ROOT / "docs"

METADATA_CSV = DATA / "metadata.csv"
CLEAN_INDEX_CSV = DATA / "clean_index.csv"
SUBSET_INDEX_CSV = DATA / "subset_index.csv"
PLANTDOC_METADATA_CSV = DATA / "plantdoc_metadata.csv"
PLANTDOC_MAPPING_CSV = CONFIGS / "plantdoc_mapping.csv"

VERSIONS = ("color", "grayscale", "segmented")

# Alphabetical label order (README §2.3, rule 4). Index in this list = integer class id.
CLASSES = sorted([
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
])
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
CROPS = sorted({c.split("___")[0] for c in CLASSES})

# One colour per crop (14), from matplotlib's tab20 so it prints well.
_TAB20 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
    "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
]
CROP_COLORS = dict(zip(CROPS, _TAB20))


def class_colors() -> dict[str, str]:
    """One colour per class: the crop colour, lightened for healthy classes."""
    import matplotlib.colors as mc

    out = {}
    for c in CLASSES:
        crop, disease = c.split("___")
        rgb = mc.to_rgb(CROP_COLORS[crop])
        if disease == "healthy":
            rgb = tuple(1 - 0.45 * (1 - v) for v in rgb)
        out[c] = mc.to_hex(rgb)
    return out


def split_label(label: str) -> tuple[str, str]:
    """'Tomato___Early_blight' -> ('Tomato', 'Early_blight')."""
    crop, disease = label.split("___")
    return crop, disease
