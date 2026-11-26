"""COCO 2017: annotations and single images, fetched on demand into data/coco (gitignored).

The official host serves plain HTTP and its HTTPS certificate does not match the name, so this
uses the same S3 bucket through the path-style HTTPS address.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from agentic_synth.config import REPO_ROOT

COCO_DIR = REPO_ROOT / "data" / "coco"
S3 = "https://s3.amazonaws.com/images.cocodataset.org"
ANN_ZIP = "annotations/annotations_trainval2017.zip"


@dataclass(frozen=True)
class Instance:
    image_id: int
    file_name: str
    width: int
    height: int
    bbox: list[float]  # COCO [x, y, w, h]

    @property
    def area_frac(self) -> float:
        return self.bbox[2] * self.bbox[3] / (self.width * self.height)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.rename(dest)
    return dest


def instances_path(split: str, root: Path = COCO_DIR) -> Path:
    """Path to instances_<split>.json, downloading and extracting the archive if needed."""
    path = root / "annotations" / f"instances_{split}.json"
    if not path.exists():
        archive = root / "annotations_trainval2017.zip"
        if not archive.exists():
            _download(f"{S3}/{ANN_ZIP}", archive)
        with zipfile.ZipFile(archive) as z:
            z.extract(f"annotations/instances_{split}.json", root)
    return path


def load_instances(split: str, root: Path = COCO_DIR) -> dict:
    with instances_path(split, root).open() as f:
        return json.load(f)


def single_instances(coco: dict, category: str) -> list[Instance]:
    """Images with exactly one non-crowd instance of `category` (and no crowd box of it)."""
    cat_id = next(c["id"] for c in coco["categories"] if c["name"] == category)
    anns = [a for a in coco["annotations"] if a["category_id"] == cat_id]
    per_image = Counter(a["image_id"] for a in anns)
    images = {i["id"]: i for i in coco["images"]}
    out = []
    for a in anns:
        if per_image[a["image_id"]] != 1 or a["iscrowd"]:
            continue
        im = images[a["image_id"]]
        out.append(Instance(im["id"], im["file_name"], im["width"], im["height"], a["bbox"]))
    return sorted(out, key=lambda i: i.image_id)


def image_path(split: str, file_name: str, root: Path = COCO_DIR) -> Path:
    """Local path of one image, downloaded if missing.

    The layout is images/<split>/<file>, which is what YOLO expects.
    """
    path = root / "images" / split / file_name
    if not path.exists():
        _download(f"{S3}/{split}/{file_name}", path)
    return path


def download_images(split: str, file_names: list[str], workers: int = 32) -> int:
    """Fetch missing images in parallel; returns how many were downloaded."""
    missing = [f for f in file_names if not (COCO_DIR / "images" / split / f).exists()]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda f: image_path(split, f), missing))
    return len(missing)


def ensure_val_images(root: Path = COCO_DIR) -> Path:
    """All 5000 val2017 images (one 778 MB archive, faster than single files)."""
    out = root / "images" / "val2017"
    if len(list(out.glob("*.jpg"))) < 5000:
        archive = root / "val2017.zip"
        if not archive.exists():
            _download(f"{S3}/zips/val2017.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root / "images")
    return out
