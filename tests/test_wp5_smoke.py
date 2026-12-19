import numpy as np
import pandas as pd
import pytest
from PIL import Image

import src.build_features
from src.wp5_data import load_features, load_labels
from src.wp5_smoke import build_smoke


@pytest.fixture
def tiny_plantvillage(tmp_path, monkeypatch):
    """2 classes x 3 synthetic 256 x 256 leaf images under <tmp>/raw/color/<class>/."""
    rng = np.random.default_rng(0)
    for label in ("Apple___healthy", "Tomato___healthy"):
        folder = tmp_path / "raw" / "color" / label
        folder.mkdir(parents=True)
        for i in range(3):
            image = np.zeros((256, 256, 3), np.uint8)
            image[64:192, 64:192] = (40, 160 + 10 * i, 40)  # a green square "leaf" on black
            image = np.clip(image + rng.integers(0, 20, image.shape), 0, 255).astype(np.uint8)
            Image.fromarray(image).save(folder / f"leaf_{i}.jpg")
    monkeypatch.setattr(src.build_features, "PV_ROOT", tmp_path)
    return tmp_path


def test_build_smoke_writes_minh_formats(tiny_plantvillage, tmp_path):
    out = build_smoke(per_class=2, out_dir=tmp_path / "smoke", n_jobs=1)
    y = load_labels(out)
    assert len(y) == 4 and np.bincount(y).max() == 2
    X, cols = load_features("hc_leaf", out)
    assert X.shape[0] == 4 and all(c[:4] in {"col_", "tex_", "shp_", "les_"} for c in cols)
    for name in ("hc_full", "background", "hog", "pixels64"):
        assert load_features(name, out)[0].shape[0] == 4
    assert np.isfinite(X).all()
