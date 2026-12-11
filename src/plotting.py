"""Shared figure style (README §8.3): 300 dpi PNG, English labels, readable at column width."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src.config import FIGURES

STYLE = {
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


def use_style() -> None:
    plt.rcParams.update(STYLE)


def savefig(fig, name: str) -> Path:
    """Save to figures/<name>.png at 300 dpi and close the figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def short_label(label: str) -> str:
    """Compact class name for axes: 'Tomato___Early_blight' -> 'Tomato: Early blight'."""
    crop, disease = label.split("___")
    crop = crop.replace("_(including_sour)", "").replace("_(maize)", "").replace(",_bell", "")
    disease = disease.replace("_", " ").strip()
    return f"{crop}: {disease}"


use_style()
