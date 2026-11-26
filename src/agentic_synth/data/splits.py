"""The few-shot experiment's datasets, built from COCO 2017 into YOLO format.

- base_train / base_val: train2017 images with none of the target classes. The base detector
  learns the other 77 classes from these and never sees a target object.
- real_N_s<seed>: D_real, N images per target class (nested: 20 within 50 within 100).
- replay_N_s<seed>: base_train images mixed into every fine-tune, so the detector keeps the base
  classes and sees backgrounds without targets.
- dev: D_dev, 100 other images per target class plus 300 without targets. The agent sees this.
- test: D_test, all of val2017. Used once at the end.

Labels keep the 80 COCO classes (contiguous ids, the usual YOLO order), so one label file per image
serves every split. Split lists are text files of absolute image paths.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from agentic_synth.data.coco import COCO_DIR

TARGETS = ("fire hydrant", "stop sign", "parking meter")
YOLO_DIR = COCO_DIR.parent / "yolo"


@dataclass
class Index:
    """What the split logic needs from a COCO instances file."""

    names: list[str]  # contiguous class id -> name
    cat_to_cls: dict[int, int]  # COCO category id -> contiguous class id
    images: dict[int, dict]  # image id -> COCO image record
    anns: dict[int, list[dict]] = field(default_factory=dict)  # image id -> annotations

    @classmethod
    def from_coco(cls, coco: dict) -> Index:
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        anns: dict[int, list[dict]] = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        return cls(
            names=[c["name"] for c in cats],
            cat_to_cls={c["id"]: i for i, c in enumerate(cats)},
            images={im["id"]: im for im in coco["images"]},
            anns=dict(anns),
        )

    def classes_in(self, image_id: int) -> set[str]:
        return {self.names[self.cat_to_cls[a["category_id"]]] for a in self.anns.get(image_id, [])}


def yolo_lines(anns: list[dict], width: int, height: int, cat_to_cls: dict[int, int]) -> list[str]:
    """COCO annotations -> YOLO 'cls cx cy w h' lines (normalised).

    Crowd and empty boxes are dropped.
    """
    lines = []
    for a in anns:
        x, y, w, h = a["bbox"]
        if a.get("iscrowd") or w <= 0 or h <= 0:
            continue
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        lines.append(
            f"{cat_to_cls[a['category_id']]} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}"
        )
    return lines


def has_target(index: Index, image_id: int, targets: tuple[str, ...] = TARGETS) -> bool:
    """True if the image has any target annotation.

    Crowd boxes count: they are still targets.
    """
    return bool(index.classes_in(image_id) & set(targets))


@dataclass
class Splits:
    base_train: list[int]
    base_val: list[int]
    dev: list[int]
    real: dict[tuple[int, int], list[int]]  # (N, seed) -> image ids
    replay: dict[tuple[int, int], list[int]]
    per_class: dict[str, list[int]]  # target -> shuffled candidate pool (dev removed), seed 0


def make_splits(
    index: Index,
    base_size: int,
    shots: tuple[int, ...] = (20, 50, 100),
    seeds: tuple[int, ...] = (0, 1, 2),
    dev_pos: int = 100,
    dev_neg: int = 300,
    base_val_size: int = 500,
    replay_factor: int = 2,
    targets: tuple[str, ...] = TARGETS,
) -> Splits:
    """Deterministic splits. Dev and base sets use seed 0; only D_real and replay vary with seed."""
    rng = random.Random(0)
    with_target = {t: sorted(i for i in index.images if t in index.classes_in(i)) for t in targets}
    negatives = sorted(i for i in index.images if not has_target(index, i, targets))
    rng.shuffle(negatives)

    dev: set[int] = set()
    pools: dict[str, list[int]] = {}
    for t in targets:
        ids = with_target[t][:]
        rng.shuffle(ids)
        picked = [i for i in ids if i not in dev][:dev_pos]
        dev.update(picked)
        pools[t] = ids
    dev_negs = negatives[:dev_neg]
    base_val = negatives[dev_neg : dev_neg + base_val_size]
    base_train = negatives[dev_neg + base_val_size : dev_neg + base_val_size + base_size]

    real: dict[tuple[int, int], list[int]] = {}
    replay: dict[tuple[int, int], list[int]] = {}
    for seed in seeds:
        srng = random.Random(1000 + seed)
        order = {t: [i for i in pools[t] if i not in dev] for t in targets}
        for t in targets:
            srng.shuffle(order[t])
        replay_order = base_train[:]
        srng.shuffle(replay_order)
        for n in sorted(shots):
            ids = sorted({i for t in targets for i in order[t][:n]})
            real[(n, seed)] = ids
            replay[(n, seed)] = sorted(replay_order[: replay_factor * len(ids)])
    return Splits(
        base_train=sorted(base_train),
        base_val=sorted(base_val),
        dev=sorted(dev | set(dev_negs)),
        real=real,
        replay=replay,
        per_class={t: [i for i in pools[t] if i not in dev] for t in targets},
    )


def write_labels(index: Index, image_ids: list[int], split: str, root: Path = COCO_DIR) -> None:
    out = root / "labels" / split
    out.mkdir(parents=True, exist_ok=True)
    for i in image_ids:
        im = index.images[i]
        lines = yolo_lines(index.anns.get(i, []), im["width"], im["height"], index.cat_to_cls)
        (out / f"{Path(im['file_name']).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else "")
        )


def write_list(index: Index, image_ids: list[int], split: str, name: str, repeat: int = 1) -> Path:
    paths = [str(COCO_DIR / "images" / split / index.images[i]["file_name"]) for i in image_ids]
    out = YOLO_DIR / f"{name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(paths * repeat) + "\n")
    return out


def write_dataset_yaml(name: str, train: Path, val: Path, names: list[str]) -> Path:
    """Ultralytics dataset file. JSON is valid YAML, so no YAML library is needed."""
    out = YOLO_DIR / f"{name}.yaml"
    out.write_text(
        json.dumps({"train": str(train), "val": str(val), "names": dict(enumerate(names))})
    )
    return out
