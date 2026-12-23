"""Extract fixed VGG16 global-average-pooled features for WP3.

No VGG16 layer is trained or fine-tuned.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import models
from torchvision.models import VGG16_Weights

from src.config import DATA, FEATURES, ROOT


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


def index_paths(source: str, version: str = "color") -> list[Path]:
    """Image files in the row order of the index (T1.1 or T1.7): row i of the features is image i.

    The folders cannot give this order: segmented/ holds one file more than color/ and other file names,
    and the PlantDoc folder holds an example picture.
    """
    name, column = (("metadata.csv", f"{version}_path") if source == "plantvillage"
                    else ("plantdoc_metadata.csv", "path"))
    index = pd.read_csv(DATA / name, usecols=["image_id", column])
    if not np.array_equal(index["image_id"], np.arange(len(index))):
        raise ValueError(f"{name}: image_id must be the row number 0, 1, 2, ...")
    return [ROOT / path for path in index[column]]


def read_rgb(path: Path, gray: bool = False) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"could not read {path}")
    if gray:
        bgr = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_paths(paths: list[Path], output_name: str, batch: int = 64) -> tuple[Path, Path]:
    """Write features/<output_name>.npy, one row per path, and its index file."""
    if not paths:
        raise ValueError("no image to extract")
    extractor = VGG16Extractor()
    features = [extractor.extract_batch([read_rgb(path, gray="_gray" in output_name) for path in paths[i:i + batch]])
                for i in range(0, len(paths), batch)]
    FEATURES.mkdir(parents=True, exist_ok=True)
    feature_path = FEATURES / f"{output_name}.npy"
    index_path = FEATURES / f"{output_name}_index.npy"
    np.save(feature_path, np.concatenate(features, axis=0).astype(np.float32))
    np.save(index_path, np.arange(len(paths), dtype=np.int64))
    return feature_path, index_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["color", "grayscale", "segmented"], default="color")
    parser.add_argument("--source", choices=["plantvillage", "plantdoc"], default="plantvillage")
    args = parser.parse_args()
    if args.source == "plantvillage":
        name = "vgg16_gray" if args.version == "grayscale" else f"vgg16_{args.version}"
    else:
        name = "vgg16_plantdoc"
    print(*extract_paths(index_paths(args.source, args.version), name), sep="\n")


if __name__ == "__main__":
    main()
