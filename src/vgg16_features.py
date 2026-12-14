"""Extract fixed VGG16 global-average-pooled features for WP3.

No VGG16 layer is trained or fine-tuned.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import models
from torchvision.models import VGG16_Weights

from src.config import FEATURES, PV_ROOT


class VGG16Extractor:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = VGG16_Weights.DEFAULT
        model = models.vgg16(weights=weights)
        self.transform = weights.transforms()
        self.backbone = model.features
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.backbone.to(self.device).eval()
        self.pool.to(self.device).eval()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> np.ndarray:
        image = torch.as_tensor(rgb).permute(2, 0, 1).float() / 255.0
        image = self.transform(image).unsqueeze(0).to(self.device)
        output = self.backbone(image)
        output = self.pool(output).flatten(1)
        return output.cpu().numpy().astype(np.float32).ravel()


def extract_folder(root: Path, output_name: str, batch: int = 64) -> tuple[Path, Path]:
    paths = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")

    extractor = VGG16Extractor()
    features = []
    ids = []
    for i in range(0, len(paths), batch):
        for path in paths[i:i + batch]:
            rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if rgb is None:
                continue
            features.append(extractor.extract(rgb))
            ids.append(path.as_posix())

    FEATURES.mkdir(parents=True, exist_ok=True)
    feature_path = FEATURES / f"{output_name}.npy"
    index_path = FEATURES / f"{output_name}_index.npy"
    np.save(feature_path, np.stack(features).astype(np.float32))
    np.save(index_path, np.asarray(ids, dtype=np.str_))
    return feature_path, index_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["color", "grayscale", "segmented"], default="color")
    args = parser.parse_args()
    root = PV_ROOT / "raw" / args.version
    name = "vgg16_gray" if args.version == "grayscale" else f"vgg16_{args.version}"
    print(*extract_folder(root, name), sep="\n")


if __name__ == "__main__":
    main()
