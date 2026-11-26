"""Experiment B: a new two-class detector (bear, panda) from Open Images V7, in YOLO format.

The few-shot experiment improves rare classes the detector already has. This one teaches it a
label set it does not have: a 2-class head on top of the base detector.

Open Images puts Panda and Teddy bear under Bear in its class hierarchy, so a "Bear" box can be a
panda or a teddy bear annotated at the parent level. A Bear box that overlaps a child box
(Brown bear, Polar bear, Panda, Teddy bear) with IoU >= 0.5 is a duplicate and is dropped.
Images with a group-of or depiction (drawing, statue) bear or panda box are left out.

Sets, all disjoint:
- test: D_test, official OI test images first, filled up from OI train.
- dev: D_dev, official OI validation first, filled up from OI train. The agent sees this.
- real_n{N}_s{seed}: D_real, N images per class from OI train, nested over N.
- negatives: images with none of the bear classes but a look-alike (teddy bear, red panda,
  raccoon, skunk, cattle, dog, cat), spread over those classes. Every set gets some, and every
  training arm gets the same NEG_TRAIN of them, so arms differ only in their bear/panda images.

Usage: uv run asd-build-bears            (CSV files in data/oi/csv, see the README)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from agentic_synth.data.splits import YOLO_DIR

OI_DIR = YOLO_DIR.parent / "oi"
CSV_DIR = OI_DIR / "csv"
IMAGES_DIR = OI_DIR / "images"
LABELS_DIR = OI_DIR / "labels"
BEARS_DIR = YOLO_DIR.parent / "yolo_bears"
URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
CSV_FOR = {
    "train": "train-annotations-bbox-subset.csv",
    "validation": "validation-annotations-bbox.csv",
    "test": "test-annotations-bbox.csv",
}

NAMES = ("bear", "panda")
MIDS = {
    "/m/01dws": "Bear",
    "/m/01dxs": "Brown bear",
    "/m/0633h": "Polar bear",
    "/m/03bj1": "Panda",
    "/m/0kmg4": "Teddy bear",
    "/m/06l9r": "Red panda",
    "/m/0dq75": "Raccoon",
    "/m/0km7z": "Skunk",
    "/m/01xq0k1": "Cattle",
    "/m/0bt9lr": "Dog",
    "/m/01yrx": "Cat",
}
CLASS_OF = {"Bear": 0, "Brown bear": 0, "Polar bear": 0, "Panda": 1}
CHILDREN = ("Brown bear", "Polar bear", "Panda", "Teddy bear")
NEGATIVES = ("Teddy bear", "Red panda", "Raccoon", "Skunk", "Cattle", "Dog", "Cat")  # hard first
DUP_IOU = 0.5

TEST_PER_CLASS = 150
DEV_PER_CLASS = 50
NEG_TEST = 300
NEG_DEV = 100
NEG_TRAIN = 200
SHOTS = (10, 50)
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Box:
    name: str
    xyxy: tuple[float, float, float, float]  # normalised
    group: bool = False
    depiction: bool = False


@dataclass
class Image:
    image_id: str
    split: str  # OI split: train / validation / test
    boxes: list[Box] = field(default_factory=list)


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def resolve(boxes: list[Box]) -> tuple[list[tuple[int, tuple[float, ...]]] | None, int]:
    """(YOLO-class boxes, Bear duplicates dropped); None if a bear or panda box is unusable."""
    targets = [b for b in boxes if b.name in CLASS_OF]
    if any(b.group or b.depiction for b in targets):
        return None, 0
    children = [b for b in boxes if b.name in CHILDREN]
    out, dropped = [], 0
    for b in targets:
        if b.name == "Bear" and any(iou(b.xyxy, c.xyxy) >= DUP_IOU for c in children):
            dropped += 1
            continue
        out.append((CLASS_OF[b.name], b.xyxy))
    return out, dropped


def read_csv(path: Path, split: str) -> dict[str, Image]:
    images: dict[str, Image] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            name = MIDS.get(r["LabelName"])
            if name is None:
                continue
            im = images.setdefault(r["ImageID"], Image(r["ImageID"], split))
            xyxy = (float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"]))
            im.boxes.append(Box(name, xyxy, r["IsGroupOf"] == "1", r["IsDepiction"] == "1"))
    return images


@dataclass
class Pools:
    """Usable images by class (bear / panda / one negative class), with their labels."""

    by_class: dict[str, list[Image]]
    labels: dict[str, list[tuple[int, tuple[float, ...]]]]
    excluded: int = 0
    dup_dropped: int = 0


def build_pools(images: dict[str, Image]) -> Pools:
    by_class: dict[str, list[Image]] = defaultdict(list)
    labels: dict[str, list] = {}
    excluded = dup = 0
    for im in sorted(images.values(), key=lambda i: i.image_id):
        names = {b.name for b in im.boxes}
        if names & CLASS_OF.keys():
            lab, d = resolve(im.boxes)
            dup += d
            if lab is None or not lab:
                excluded += 1
                continue
            labels[im.image_id] = lab
            # an image with both goes to the rarer class
            by_class["panda" if any(c == 1 for c, _ in lab) else "bear"].append(im)
        else:
            neg = next(n for n in NEGATIVES if n in names)
            labels[im.image_id] = []
            by_class[neg].append(im)
    return Pools(dict(by_class), labels, excluded, dup)


def _ordered(images: list[Image], first: str, rng: random.Random) -> list[Image]:
    """Images of OI split `first` (shuffled), then OI train (shuffled)."""
    a = [i for i in images if i.split == first]
    b = [i for i in images if i.split == "train"]
    rng.shuffle(a)
    rng.shuffle(b)
    return a + b


def _take(pool: list[Image], n: int, used: set[str]) -> list[Image]:
    out = [i for i in pool if i.image_id not in used][:n]
    used.update(i.image_id for i in out)
    return out


def _take_negatives(pools: Pools, n: int, first: str, used: set[str], rng) -> list[Image]:
    """Round-robin over the negative classes, hardest first, until n images."""
    queues = {c: [i for i in _ordered(pools.by_class.get(c, []), first, rng)
                  if i.image_id not in used] for c in NEGATIVES}  # fmt: skip
    out: list[Image] = []
    while len(out) < n and any(queues.values()):
        for c in NEGATIVES:
            if queues[c] and len(out) < n:
                out.append(queues[c].pop(0))
    used.update(i.image_id for i in out)
    return out


def make_sets(pools: Pools, seed: int = 0) -> dict[str, list[Image]]:
    """test / dev / real pools per class / negatives; deterministic for a seed."""
    rng = random.Random(seed)
    used: set[str] = set()
    sets: dict[str, list[Image]] = {"test": [], "dev": []}
    for cls in NAMES:
        sets["test"] += _take(_ordered(pools.by_class[cls], "test", rng), TEST_PER_CLASS, used)
    sets["test"] += _take_negatives(pools, NEG_TEST, "test", used, rng)
    for cls in NAMES:
        sets["dev"] += _take(_ordered(pools.by_class[cls], "validation", rng), DEV_PER_CLASS, used)
    sets["dev"] += _take_negatives(pools, NEG_DEV, "validation", used, rng)
    for cls in NAMES:
        sets[f"pool_{cls}"] = [i for i in pools.by_class[cls]
                               if i.split == "train" and i.image_id not in used]  # fmt: skip
    sets["pool_neg"] = [i for c in NEGATIVES for i in pools.by_class.get(c, [])
                        if i.split == "train" and i.image_id not in used]  # fmt: skip
    return sets


def real_sets(sets: dict[str, list[Image]]) -> dict[str, list[Image]]:
    """real_n{N}_s{seed} (nested over N) and neg_s{seed} (NEG_TRAIN images)."""
    out = {}
    for s in SEEDS:
        rng = random.Random(1000 + s)
        picks = {c: rng.sample(sets[f"pool_{c}"], max(SHOTS)) for c in NAMES}
        for n in SHOTS:
            out[f"real_n{n}_s{s}"] = [i for c in NAMES for i in picks[c][:n]]
        out[f"neg_s{s}"] = rng.sample(sets["pool_neg"], NEG_TRAIN)
    return out


FIXES = BEARS_DIR / "label_fixes.json"


def apply_fixes(sets: dict[str, list[Image]], labels: dict, fixes: dict) -> dict[str, int]:
    """Reviewed corrections of the Open Images labels (scripts/bears_label_check.py).

    fixes = {"relabel": [[image_id, box, "bear" | "panda"]], "drop_box": [[image_id, box]],
             "drop_image": [image_id]}. Box indices are positions in the resolved label list.
    drop_box: not a bear or panda (red panda, wolverine, ...); the animal stays in the image as
    background. drop_image: toy, costume, statue or unclear; the image leaves its set.
    """
    for image_id, k, name in fixes.get("relabel", []):
        _, box = labels[image_id][k]
        labels[image_id][k] = (NAMES.index(name), box)
    drop: dict[str, set[int]] = defaultdict(set)
    for image_id, k in fixes.get("drop_box", []):
        drop[image_id].add(k)
    for image_id, ks in drop.items():
        labels[image_id] = [b for k, b in enumerate(labels[image_id]) if k not in ks]
    gone = set(fixes.get("drop_image", []))
    for name in sets:
        if not name.startswith("pool_"):
            sets[name] = [i for i in sets[name] if i.image_id not in gone]
    return {"relabel": len(fixes.get("relabel", [])), "drop_box": len(fixes.get("drop_box", [])),
            "drop_image": len(gone)}  # fmt: skip


# ---- IO -----------------------------------------------------------------------------------


def image_path(image_id: str) -> Path:
    return IMAGES_DIR / f"{image_id}.jpg"


def download(im: Image, retries: int = 3) -> str:
    """'ok' / 'cached' / 'rotated' (EXIF orientation, dropped) / 'failed'."""
    from PIL import Image as PILImage

    out = image_path(im.image_id)
    if not out.exists():
        for k in range(retries):
            try:
                with urllib.request.urlopen(URL.format(split=im.split, image_id=im.image_id),
                                            timeout=30) as r:  # fmt: skip
                    data = r.read()
                tmp = out.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(out)
                break
            except OSError:
                time.sleep(2 * (k + 1))
        else:
            return "failed"
        status = "ok"
    else:
        status = "cached"
    try:
        with PILImage.open(out) as pil:
            pil.verify()
        with PILImage.open(out) as pil:
            # boxes are relative to the upright image; skip the few with an EXIF rotation
            if pil.getexif().get(0x0112, 1) != 1:
                return "rotated"
    except Exception:
        out.unlink(missing_ok=True)
        return "failed"
    return status


def write_label(image_id: str, boxes: list[tuple[int, tuple[float, ...]]]) -> None:
    lines = []
    for c, (x0, y0, x1, y1) in boxes:
        x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1))
        if x1 > x0 and y1 > y0:
            lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
    (LABELS_DIR / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def write_list(name: str, images: list[Image]) -> Path:
    out = BEARS_DIR / f"{name}.txt"
    out.write_text("\n".join(str(image_path(i.image_id)) for i in images) + "\n")
    return out


def write_yaml(name: str, train: Path, val: Path) -> Path:
    out = BEARS_DIR / f"{name}.yaml"
    out.write_text(
        json.dumps({"train": str(train), "val": str(val), "names": dict(enumerate(NAMES))})
    )
    return out


def _count(images: list[Image], labels: dict) -> dict[str, int]:
    n = {"images": len(images), "negative_images": 0} | {f"{c}_boxes": 0 for c in NAMES}
    for c in NAMES:
        n[f"{c}_images"] = 0
    for im in images:
        lab = labels[im.image_id]
        if not lab:
            n["negative_images"] += 1
        for c in {c for c, _ in lab}:
            n[f"{NAMES[c]}_images"] += 1
        for c, _ in lab:
            n[f"{NAMES[c]}_boxes"] += 1
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bear/panda sets from Open Images V7.")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)
    for d in (IMAGES_DIR, LABELS_DIR, BEARS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    images: dict[str, Image] = {}
    for split, name in CSV_FOR.items():
        images |= read_csv(CSV_DIR / name, split)
    pools = build_pools(images)
    print("[bears] usable: " + ", ".join(f"{k} {len(v)}" for k, v in pools.by_class.items()))
    print(f"[bears] excluded {pools.excluded} images (group-of / depiction), "
          f"dropped {pools.dup_dropped} duplicate Bear boxes")  # fmt: skip

    # Draw the sets, download, then redraw without the images that failed, so sizes hold.
    bad: set[str] = set()
    status: dict[str, str] = {}
    for _ in range(3):
        for c in pools.by_class:
            pools.by_class[c] = [i for i in pools.by_class[c] if i.image_id not in bad]
        sets = make_sets(pools)
        sets |= real_sets(sets)
        need = {i.image_id: i for k, v in sets.items() if not k.startswith("pool_") for i in v}
        todo = [i for i in need.values() if i.image_id not in status]
        t0 = time.time()
        with ThreadPoolExecutor(args.workers) as ex:
            for im, st in zip(todo, ex.map(download, todo), strict=True):
                status[im.image_id] = st
        new_bad = {k for k in need if status[k] in ("failed", "rotated")}
        print(f"[bears] {len(todo)} images fetched in {time.time() - t0:.0f} s, "
              f"{len(new_bad)} unusable", flush=True)  # fmt: skip
        if not new_bad:
            break
        bad |= new_bad
    else:
        raise SystemExit(f"[bears] still {len(new_bad)} unusable images after 3 rounds")

    fixed = apply_fixes(sets, pools.labels, json.loads(FIXES.read_text())) if FIXES.exists() else {}
    if fixed:
        print(f"[bears] label fixes applied: {fixed}")
    for image_id in need:
        write_label(image_id, pools.labels[image_id])
    test, dev = write_list("test", sets["test"]), write_list("dev", sets["dev"])
    write_yaml("test", dev, test)
    write_yaml("dev", dev, dev)
    for s in SEEDS:
        for n in SHOTS:
            name = f"ft_real_n{n}_s{s}"
            write_yaml(name, write_list(name, sets[f"real_n{n}_s{s}"] + sets[f"neg_s{s}"]), dev)
        write_list(f"neg_s{s}", sets[f"neg_s{s}"])

    counts = {k: _count(v, pools.labels) for k, v in sets.items() if not k.startswith("pool_")}
    manifest = {
        "source": "Open Images V7 (boxes CC BY 4.0; images CC BY 2.0 per image, not redistributed)",
        "names": list(NAMES),
        "excluded_group_or_depiction": pools.excluded,
        "duplicate_bear_boxes_dropped": pools.dup_dropped,
        "label_fixes": fixed,
        "unusable": {
            st: sum(1 for v in status.values() if v == st) for st in ("failed", "rotated")
        },
        "pool_sizes": {k: len(v) for k, v in sets.items() if k.startswith("pool_")},
        "sets": counts,
        "oi_split_of_test": {s: sum(1 for i in sets["test"] if i.split == s) for s in CSV_FOR},
        "oi_split_of_dev": {s: sum(1 for i in sets["dev"] if i.split == s) for s in CSV_FOR},
    }
    (BEARS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for k in ("test", "dev", "real_n50_s0", "neg_s0"):
        print(f"[bears] {k}: {counts[k]}")
    print(f"[bears] wrote {BEARS_DIR}")
