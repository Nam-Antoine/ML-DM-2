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

from src.config import (
    FEATURES,
    PD_ROOT,
    PV_ROOT,
)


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
        images = torch.as_tensor(rgb).permute(2, 0, 1).float() / 255.0
        images = self.transform(images).unsqueeze(0).to(self.device)
        output = self.backbone(images)
        output = self.pool(output).flatten(1)
        return output.cpu().numpy().astype(np.float32).ravel()

    @torch.inference_mode()
    def extract_batch(self, rgb_images: list[np.ndarray]) -> np.ndarray:
        if not rgb_images:
            return np.empty((0, 512), dtype=np.float32)
        tensors = []
        for rgb in rgb_images:
            tensor = torch.as_tensor(rgb).permute(2, 0, 1).float() / 255.0
            tensors.append(self.transform(tensor))
        batch = torch.stack(tensors).to(self.device)
        output = self.backbone(batch)
        output = self.pool(output).flatten(1)
        return output.cpu().numpy().astype(np.float32)


def extract_folder(root: Path, output_name: str, batch: int = 64) -> tuple[Path, Path]:
    paths = sorted(
        (
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")

    extractor = VGG16Extractor()
    features = []
    ids = []
    for i in range(0, len(paths), batch):
        rgb_batch = []
        for offset, path in enumerate(paths[i:i + batch]):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if "_gray" in output_name:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            rgb_batch.append(rgb)
            ids.append(i + offset)
        if rgb_batch:
            features.append(extractor.extract_batch(rgb_batch))

    FEATURES.mkdir(parents=True, exist_ok=True)
    feature_path = FEATURES / f"{output_name}.npy"
    index_path = FEATURES / f"{output_name}_index.npy"
    if not features:
        raise RuntimeError("No readable images were found; no VGG16 features were written")
    np.save(feature_path, np.concatenate(features, axis=0).astype(np.float32))
    np.save(index_path, np.asarray(ids, dtype=np.int64))
    return feature_path, index_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["color", "grayscale", "segmented"], default="color")
    parser.add_argument("--source", choices=["plantvillage", "plantdoc"], default="plantvillage")
    args = parser.parse_args()
    if args.source == "plantvillage":
        root = PV_ROOT / "raw" / args.version
        name = "vgg16_gray" if args.version == "grayscale" else f"vgg16_{args.version}"
    else:
        root = PD_ROOT
        name = "vgg16_plantdoc"
    print(*extract_folder(root, name), sep="\n")


if __name__ == "__main__":
    main()
