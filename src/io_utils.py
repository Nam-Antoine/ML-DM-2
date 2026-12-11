"""Small I/O helpers shared by the notebooks: image loading, hashing, parallel maps."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from src.config import ROOT


def abspath(rel: str | Path) -> Path:
    """Paths in data/*.csv are stored relative to the repo root (portable across machines)."""
    return ROOT / rel


def relpath(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def load_rgb(rel: str | Path, size: int | None = None) -> np.ndarray:
    img = Image.open(abspath(rel)).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img)


def md5_file(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def pmap(func: Callable, items: Iterable, n_jobs: int = -1, batch_size: int = 64, desc: str = ""):
    """Parallel map with joblib (processes). Returns a list in input order."""
    items = list(items)
    if desc:
        print(f"{desc}: {len(items)} items")
    return Parallel(n_jobs=n_jobs, batch_size=batch_size)(delayed(func)(x) for x in items)


def save_results(df: pd.DataFrame, name: str, float_format: str = "%.6g") -> Path:
    """Write results/<name>.csv (README §8.3: one CSV per result, raw numbers)."""
    from src.config import RESULTS

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.csv"
    df.to_csv(path, index=False, float_format=float_format)
    return path
