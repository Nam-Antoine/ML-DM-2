"""Download PlantVillage (color, grayscale, segmented) and PlantDoc into data/raw/.

Usage:  python -m src.download_data

PlantVillage comes from the Hugging Face repo mohanty/PlantVillage. Its loader script
does not run on datasets>=4, so we fetch the files directly: data.zip (the GitHub
raw/ folders), the leaf map and the official split lists. PlantDoc is a shallow clone
of github.com/pratikkayal/PlantDoc-Dataset (classification version).
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

from src.config import PD_ROOT, PV_HF, PV_ROOT

HF_REPO = "mohanty/PlantVillage"
HF_FILES = [
    "README.md",
    "plant_village.py",
    "leaf_grouping/leaf-map.json",
    *[f"splits/{v}_{s}.txt" for v in ("color", "grayscale", "segmented") for s in ("train", "test")],
    "data.zip",
]
PLANTDOC_URL = "https://github.com/pratikkayal/PlantDoc-Dataset.git"


def _safe_zip_target(destination: Path, name: str) -> Path:
    """Resolve an archive member while refusing paths outside the destination."""
    normalized = name.replace("\\", "/")
    if (not normalized or normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized)
            or ".." in PurePosixPath(normalized).parts or "\0" in normalized):
        raise ValueError(f"unsafe path in PlantVillage archive: {name!r}")
    root = destination.resolve()
    target = (root / normalized).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"unsafe path in PlantVillage archive: {name!r}")
    return target


def _plantvillage_archive_is_extracted(archive_path: Path, destination: Path) -> bool:
    """Detect incomplete extractions so a rerun can safely fill in missing files."""
    versions = {"color", "grayscale", "segmented"}
    raw = destination / "raw"
    if not all((raw / version).is_dir() for version in versions):
        return False
    extracted_versions = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            target = _safe_zip_target(destination, info.filename)
            if not info.is_dir() and (not target.is_file() or target.stat().st_size != info.file_size):
                return False
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if not info.is_dir() and len(parts) > 2 and parts[:1] == ("raw",) and parts[1] in versions:
                extracted_versions.add(parts[1])
    return extracted_versions == versions


def _extract_plantvillage_archive(archive_path: Path, destination: Path) -> None:
    """Validate every member before extraction to prevent path traversal."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            _safe_zip_target(destination, info.filename)
        archive.extractall(destination)


def download_plantvillage() -> None:
    PV_HF.mkdir(parents=True, exist_ok=True)
    for f in HF_FILES:
        path = hf_hub_download(HF_REPO, f, repo_type="dataset", local_dir=PV_HF)
        print("ok", path)
    archive_path = PV_HF / "data.zip"
    if not _plantvillage_archive_is_extracted(archive_path, PV_ROOT):
        print("extracting data.zip ...")
        _extract_plantvillage_archive(archive_path, PV_ROOT)
        if not _plantvillage_archive_is_extracted(archive_path, PV_ROOT):
            raise RuntimeError("PlantVillage archive extraction is incomplete or missing a raw version")
    print("PlantVillage ready in", PV_ROOT / "raw")


_BAD_CHARS = re.compile(r'[<>:"|?*\\]')


def safe_name(name: str) -> str:
    """File name that Windows accepts: replace reserved characters, strip trailing dots/spaces."""
    return _BAD_CHARS.sub("_", name).rstrip(" .")


def download_plantdoc() -> None:
    """Clone without checkout, then write every blob under a Windows-safe name.

    Some PlantDoc file names contain '?', '<', '>' or ':' (they were scraped from URLs),
    so a plain checkout fails on Windows. The original names are kept in
    PD_ROOT/original_names.csv and later in data/plantdoc_metadata.csv.
    """
    if (PD_ROOT / "original_names.csv").exists() and (PD_ROOT / "COMMIT").exists():
        print("PlantDoc already present in", PD_ROOT)
        return
    PD_ROOT.parent.mkdir(parents=True, exist_ok=True)
    if not (PD_ROOT / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--no-checkout", PLANTDOC_URL, str(PD_ROOT)],
                       check=True)
    commit = subprocess.run(["git", "-C", str(PD_ROOT), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    tree = subprocess.run(["git", "-C", str(PD_ROOT), "ls-tree", "-r", "-z", "HEAD"], check=True,
                          capture_output=True).stdout.decode("utf-8").split("\0")
    rows = []
    taken: set[str] = set()   # Windows/macOS file systems are case-insensitive: CAR1.jpg == car1.jpg
    for entry in filter(None, tree):
        meta, path = entry.split("\t", 1)
        sha = meta.split()[2]
        parts = path.split("/")
        safe = "/".join(safe_name(p) for p in parts)
        base, ext = os.path.splitext(safe)
        k = 2
        while safe.lower() in taken:
            safe = f"{base}__{k}{ext}"
            k += 1
        taken.add(safe.lower())
        blob = subprocess.run(["git", "-C", str(PD_ROOT), "cat-file", "blob", sha], check=True,
                              capture_output=True).stdout
        out = PD_ROOT / safe
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
        rows.append({"path": safe, "original_path": path, "git_sha": sha})
    with open(PD_ROOT / "original_names.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "original_path", "git_sha"])
        w.writeheader()
        w.writerows(rows)
    (PD_ROOT / "COMMIT").write_text(commit + "\n")
    print(f"PlantDoc ready in {PD_ROOT} ({len(rows)} files, commit {commit[:10]})")


if __name__ == "__main__":
    download_plantvillage()
    download_plantdoc()
