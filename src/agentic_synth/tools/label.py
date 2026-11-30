"""pseudo_label: YOLO labels for a folder of generated images.

Target classes come from OWLv2. In layout and insert mode the requested object must be where it
was asked for: the best OWLv2 box of its class with IoU >= KEEP_IOU against the requested box
(small requests: by centre and size, see NEAR_SIDE) is the label, not the request itself
(decision of 2026-11-10, reports/box_source*.md). In free mode
there is no request, and every confident box of the class counts. Further confident boxes of any
target class are added too.

The other 77 classes come from BASE_LABELER (reports/labeler_check.md), so the cars and people a
generator adds next to a hydrant are labelled, not learned as background.

Writes, next to the images: images/<id>.png (symlink), labels/<id>.txt (YOLO, 80 COCO classes)
and labels.json (every decision), plus one DuckDB row per image (synth_labels).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from PIL import Image

from agentic_synth import config, db
from agentic_synth.boxes import Box, containment, iou, nms
from agentic_synth.data.splits import TARGETS

KEEP_IOU = 0.5  # requested box vs the OWLv2 box of the requested class
# Small requests (side under NEAR_SIDE px): FLUX draws the object 1.3-2.3x larger than asked and
# a little off (day 6, 16 small hydrants), so IoU is 0.2-0.44 even when the object is right there
# and OWLv2 finds it at 0.7-0.9. Such a box counts as found when its centre is within one side
# of the request's and its side is 0.5-3x as long.
NEAR_SIDE = 48
NEAR_RATIO = (0.5, 3.0)
FIND_SCORE = 0.1  # OWLv2 may go this low to find the requested object near its box
EXTRA_SCORE = 0.3  # further target boxes, and every box in free mode
NMS_IOU = 0.5
CONTAIN = 0.8  # a target box mostly inside a better one of its class (meter head vs head + pole)
DUP_IOU = 0.7  # two target boxes of different classes on one object: keep the better one
# Chosen on base_val ground truth (reports/labeler_check.md): both reach F1 0.47 at their best
# threshold; the base detector is a little more precise (0.59 vs 0.53) and 25x faster.
BASE_LABELER = {"kind": "yolo", "threshold": 0.2}
# OWLv2 query per class where the plain name boxes something else than COCO does: COCO boxes only
# the meter head, "parking meter" also gets the pole (IoU with COCO 0.58 -> 0.84 on 18 images).
OWL_QUERY = {"parking meter": "parking meter head"}
# Even for "parking meter head" OWLv2 gives a head box (h/w ~2) and a head + pole box (h/w ~4-5) on
# 74 of 81 day-4 images, with close scores (e.g. 0.33 vs 0.40), so the better score was the pole box
# about as often as the head; 13 of 15 head + pole labels were rejected by a person. For these
# classes a nested pair keeps the inner box, unless it is a small part (a display window) or much
# less sure than the outer one.
PREFER_INNER = set(OWL_QUERY)
INNER_AREA, INNER_SCORE = 0.25, 0.5  # inner box vs outer box: area ratio, score ratio

Hit = tuple[float, int, Box]  # (score, COCO class id 0-79, pixel xyxy)


class Labeler(Protocol):
    def label(self, paths: list[Path]) -> dict[Path, tuple[list[Hit], list[Hit]]]:
        """{image: (target-class hits, base-class hits)}"""
        ...


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def prefer_inner(hits: list[Hit], classes: set[int]) -> list[Hit]:
    """For these classes, drop a box that holds a smaller, similarly sure box of its class. The
    inner box takes the higher of the two scores: both found the same object."""
    score = [h[0] for h in hits]
    drop = set()
    for k, outer in enumerate(hits):
        if outer[1] not in classes:
            continue
        for n, inner in enumerate(hits):
            if (
                n != k
                and inner[1] == outer[1]
                and area(inner[2]) < area(outer[2])
                and containment(inner[2], outer[2]) >= CONTAIN
                and area(inner[2]) >= INNER_AREA * area(outer[2])
                and inner[0] >= INNER_SCORE * outer[0]
            ):
                drop.add(k)
                score[n] = max(score[n], outer[0])
                break
    return [(score[n], c, b) for n, (_, c, b) in enumerate(hits) if n not in drop]


def side(b: Box) -> float:
    return area(b) ** 0.5


def at_request(box: Box, req: Box) -> bool:
    if iou(box, req) >= KEEP_IOU:
        return True
    s = side(req)
    if s >= NEAR_SIDE or s <= 0:
        return False
    dx = (box[0] + box[2] - req[0] - req[2]) / 2
    dy = (box[1] + box[3] - req[1] - req[3]) / 2
    return (dx * dx + dy * dy) ** 0.5 <= s and NEAR_RATIO[0] <= side(box) / s <= NEAR_RATIO[1]


def decide(meta: dict, targets: list[Hit], base: list[Hit], names: list[str]) -> dict:
    """Keep or drop one generated image, and its boxes. Pure, so it is easy to test."""
    cls = names.index(meta["class_name"])
    own = [h for h in targets if h[1] == cls]
    req = meta.get("box")
    best_iou = max((iou(h[2], req) for h in own), default=0.0) if req else None
    out = {
        "image_id": meta["image_id"],
        "class_name": meta["class_name"],
        "mode": meta["mode"],
        "iou_req": best_iou,
        "main": None,
        "boxes": [],
    }
    if req:
        near = [h for h in own if at_request(h[2], req)]
        if not near:
            reason = "not at the requested box" if own else "not found"
            return out | {"kept": False, "reason": reason}
        main = max(near, key=lambda h: h[0])
    else:
        sure = [h for h in own if h[0] >= EXTRA_SCORE]
        if not sure:
            return out | {"kept": False, "reason": "not found"}
        main = sure[0]
    kept_targets = [main]
    for h in sorted(targets, key=lambda h: h[0], reverse=True):
        if h is main or h[0] < EXTRA_SCORE:
            continue
        # same class: NMS and nested boxes; another target class on the same object: keep one
        if all(
            (iou(h[2], k[2]) < NMS_IOU and containment(h[2], k[2]) < CONTAIN)
            if k[1] == h[1]
            else iou(h[2], k[2]) < DUP_IOU
            for k in kept_targets
        ):
            kept_targets.append(h)
    kept_base = nms([h for h in base if h[0] >= BASE_LABELER["threshold"]])
    boxes = [
        {
            "class_name": names[c],
            "score": round(s, 3),
            "box": [round(v, 1) for v in b],
            "source": "owlv2",
        }
        for s, c, b in kept_targets
    ]
    boxes += [
        {
            "class_name": names[c],
            "score": round(s, 3),
            "box": [round(v, 1) for v in b],
            "source": BASE_LABELER["kind"],
        }
        for s, c, b in kept_base
    ]
    return out | {"kept": True, "reason": "ok", "main": boxes[0]["box"], "boxes": boxes}


def yolo_line(cls: int, box: Box, width: int, height: int) -> str:
    x0, y0 = max(0.0, box[0]) / width, max(0.0, box[1]) / height
    x1, y1 = min(width, box[2]) / width, min(height, box[3]) / height
    return f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"


def sidecars(folder: Path) -> list[dict]:
    """The generator's per-image JSON files (they carry a prompt), in image order."""
    out = []
    for p in sorted(folder.glob("*.json")):
        meta = json.loads(p.read_text())
        if isinstance(meta, dict) and "prompt" in meta and "image_id" in meta:
            out.append(meta)
    return out


def pseudo_label(
    folder: Path, labeler: Labeler, names: list[str], con=None, run_id: str | None = None
) -> list[dict]:
    metas = sidecars(folder)
    paths = [Path(m["path"]) for m in metas]
    hits = labeler.label(paths)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "labels").mkdir(exist_ok=True)
    decisions = []
    for meta, path in zip(metas, paths, strict=True):
        d = decide(meta, *hits[path], names)
        link = folder / "images" / path.name
        label = folder / "labels" / f"{path.stem}.txt"
        if d["kept"]:
            if not link.exists():
                link.symlink_to(path.resolve())
            w, h = Image.open(path).size
            lines = [yolo_line(names.index(b["class_name"]), b["box"], w, h) for b in d["boxes"]]
            label.write_text("\n".join(lines) + "\n")
        else:
            link.unlink(missing_ok=True)
            label.unlink(missing_ok=True)
        decisions.append(d | {"path": str(link if d["kept"] else path)})
        if con is not None and run_id is not None:
            db.insert_synth_label(con, run_id, str(folder), d)
    (folder / "labels.json").write_text(json.dumps(decisions, indent=1))
    return decisions


class ModelLabeler:
    """OWLv2 for the target classes (and the base classes if BASE_LABELER says so), else the
    base detector for the base classes. One model in memory at a time."""

    def __init__(self, names: list[str], base_labeler: dict | None = None):
        self.names = names
        self.base = base_labeler or BASE_LABELER
        self.target_ids = [names.index(t) for t in TARGETS]
        self.base_ids = [i for i in range(len(names)) if i not in self.target_ids]
        self.inner_ids = {names.index(c) for c in PREFER_INNER}

    def label(self, paths: list[Path]) -> dict[Path, tuple[list[Hit], list[Hit]]]:
        from agentic_synth.models.owlv2 import Owlv2

        ids = self.target_ids + (self.base_ids if self.base["kind"] == "owlv2" else [])
        queries = [OWL_QUERY.get(self.names[i], self.names[i]) for i in ids]
        owl = Owlv2()
        out: dict[Path, tuple[list[Hit], list[Hit]]] = {}
        for p in paths:
            hits = [(s, ids[q], b) for s, q, b in owl.detect_many(p, queries, FIND_SCORE)]
            targets = [h for h in hits if h[1] in self.target_ids]
            targets = nms(prefer_inner(targets, self.inner_ids), NMS_IOU, CONTAIN)
            out[p] = (targets, [h for h in hits if h[1] not in self.target_ids])
        owl.close()
        if self.base["kind"] == "yolo":
            from ultralytics import YOLO

            from agentic_synth.detector.yolo import PROJECT

            model = YOLO(str(PROJECT / "base" / "weights" / "last.pt"))
            for k in range(0, len(paths), 32):
                batch = paths[k : k + 32]
                res = model.predict(
                    [str(p) for p in batch],
                    conf=self.base["threshold"],
                    max_det=300,
                    device=config.DEVICE,
                    verbose=False,
                )
                for p, r in zip(batch, res, strict=True):
                    base = [
                        (s, int(c), b)
                        for s, c, b in zip(
                            r.boxes.conf.tolist(),
                            r.boxes.cls.tolist(),
                            r.boxes.xyxy.tolist(),
                            strict=True,
                        )
                        if int(c) in self.base_ids
                    ]
                    out[p] = (out[p][0], base)
            del model
        return out
