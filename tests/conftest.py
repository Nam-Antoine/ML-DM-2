"""Shared fixtures for the WP5 tests: a small synthetic feature set in Minh's file formats."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # tests draw figures without a display

import numpy as np
import pandas as pd
import pytest

from src.config import CLASSES

N_CLASSES = len(CLASSES)
N_PER_CLASS = 20
N_ROWS = N_CLASSES * N_PER_CLASS


@dataclass
class SyntheticDirs:
    features: Path
    data: Path


@dataclass
class OutDirs:
    results: Path
    figures: Path

    @property
    def unofficial(self) -> Path:
        """results/provisional/: outputs of the provisional split or of quick mode, never cited."""
        return self.results / "provisional"

    @property
    def unofficial_figures(self) -> Path:
        return self.figures / "provisional"


def _noisy_signal(y: np.ndarray, n_cols: int, rng: np.random.Generator, scale: float = 0.3) -> np.ndarray:
    """Columns equal to the class id plus Gaussian noise, so that classes are separable."""
    return y[:, None] * (1 + np.arange(n_cols))[None, :] / 10 + rng.normal(0, scale, (len(y), n_cols))


def write_synthetic(root: Path) -> SyntheticDirs:
    rng = np.random.default_rng(0)
    features, data = root / "features", root / "data"
    features.mkdir(parents=True)
    data.mkdir(parents=True)
    y = np.repeat(np.arange(N_CLASSES), N_PER_CLASS)

    np.save(features / "class_labels.npy", np.asarray([CLASSES[i] for i in y], dtype=np.str_))

    leaf = {f"{p}f{j}": _noisy_signal(y, 1, rng, scale=0.02)[:, 0] for p in ("col_", "tex_", "shp_", "les_") for j in range(2)}
    pd.DataFrame(leaf).to_parquet(features / "hc_leaf.parquet", index=False)
    full = {f"{p}f{j}": _noisy_signal(y, 1, rng, scale=0.02)[:, 0] for p in ("col_", "tex_") for j in range(2)}
    pd.DataFrame(full).to_parquet(features / "hc_full.parquet", index=False)
    bg_cols = [f"bg_border_{i:02d}" for i in range(24)] + [f"bg_frame_{i:02d}" for i in range(12)]
    pd.DataFrame(_noisy_signal(y, 36, rng, scale=2.0), columns=bg_cols).to_parquet(
        features / "background.parquet", index=False
    )
    np.save(features / "hog.npy", _noisy_signal(y, 50, rng).astype(np.float16))
    np.save(features / "hog_index.npy", np.arange(N_ROWS, dtype=np.int64))
    np.save(features / "pixels64.npy", rng.integers(0, 256, (N_ROWS, 64 * 64 * 3), dtype=np.uint8))
    for version in ("color", "gray", "segmented"):
        np.save(features / f"vgg16_{version}.npy", _noisy_signal(y, 16, rng).astype(np.float32))
        np.save(features / f"vgg16_{version}_index.npy", np.arange(N_ROWS, dtype=np.int64))

    # Groups of 2 consecutive images of the same class; the first 2 groups of each class are test (20 %).
    group_id = np.arange(N_ROWS) // 2
    position_in_class = np.arange(N_ROWS) % N_PER_CLASS
    split = np.where(position_in_class < 4, "test", "train")
    pd.DataFrame({"image_id": np.arange(N_ROWS), "split": split, "group_id": group_id}).to_csv(
        data / "split.csv", index=False
    )
    return SyntheticDirs(features, data)


@pytest.fixture
def synthetic_dir(tmp_path: Path) -> SyntheticDirs:
    return write_synthetic(tmp_path / "synthetic")


@pytest.fixture
def out_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OutDirs:
    """Redirect results/ and figures/ to tmp_path.

    save_results reads src.config.RESULTS at call time, but src.plotting imports FIGURES when it loads,
    so both are patched.
    """
    import src.config
    import src.plotting

    out = OutDirs(tmp_path / "results", tmp_path / "figures")
    monkeypatch.setattr(src.config, "RESULTS", out.results)
    monkeypatch.setattr(src.plotting, "FIGURES", out.figures)
    return out


@pytest.fixture(scope="session")
def classified(tmp_path_factory: pytest.TempPathFactory):
    """run_classifiers(quick=True) once on the synthetic set; later tasks reuse its results files.

    Returns (SyntheticDirs, OutDirs, DataFrame of wp5_classifiers.csv).
    """
    import src.config
    import src.plotting
    from src.wp5_experiments import RunConfig, run_classifiers

    root = tmp_path_factory.mktemp("classified")
    dirs = write_synthetic(root / "synthetic")
    out = OutDirs(root / "results", root / "figures")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(src.config, "RESULTS", out.results)
        mp.setattr(src.plotting, "FIGURES", out.figures)
        df = run_classifiers(RunConfig(dirs.features, dirs.data, quick=True))
    return dirs, out, df


@pytest.fixture
def classified_env(classified, synthetic_dir: SyntheticDirs, out_dirs: OutDirs) -> tuple[SyntheticDirs, OutDirs]:
    """A fresh synthetic set and output dirs that already hold the T5.3 results of `classified`."""
    import shutil

    _, out, _ = classified
    shutil.copytree(out.results, out_dirs.results, dirs_exist_ok=True)
    return synthetic_dir, out_dirs
