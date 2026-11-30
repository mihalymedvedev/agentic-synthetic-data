"""judge_images: the VLM (Qwen3.5-9B) checks every pseudo-labelled image.

VQAScore-style: each question is answered with P(yes) / (P(yes) + P(no)) of the first answer
token, a number in [0, 1], not a hard yes or no. This is version 2, chosen against 187 human
labels on day 4 (scripts/archive/judge_probe.py, reports/judge_probe.md): version 1 agreed with
the person no better than chance (Cohen's kappa -0.03).
- present:  "Is there a <class> in this image?"
- real:     a real photograph, not a drawing, a painting, a 3D render or a toy
- crop:     "Is this a <class>?" on a crop around the main label box, with some context
- place:    nothing strange or impossible about where the object is or how big it is (insert mode
            put stop signs on plane wings and a giant hydrant in a canal)
- extra:    one class-specific check where generation or labelling typically fails.
            stop sign: the lettering is not misspelled or garbled; parking meter: every meter box
            shows the head with little or no pole (COCO boxes only the head), on a tight crop
- complete: every object of the class has a box (the boxes are drawn on the image)
- ground:   the VLM's own box for the class overlaps a label box of that class, IoU >= GROUND_IOU
"place" and the stop sign check are asked the other way round ("is anything wrong?"), so that a
sign seen from the back, which has no text, is not a failure.

Before that, every further target box (not the main one) gets the crop question, and boxes below
BOX_MIN are removed from labels/<id>.txt and labels.json: on day 4 these were mostly red blobs,
traffic lights and other signs a few pixels wide.
score = product of the six checks. An image passes with score >= THRESHOLD and box agreement.
Writes judge.json and one DuckDB row per image.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from agentic_synth import db
from agentic_synth.boxes import Box, iou
from agentic_synth.data.splits import TARGETS

# On the product of six checks: best kappa on the 122 dev images (0.42); on the 65 held-out
# images precision 87%, recall 87%, kappa 0.57 in the probe (reports/judge_probe.md), and 85%,
# 89%, 0.55 when judge_images itself ran on the pool (same split).
THRESHOLD = 0.15
GROUND_IOU = 0.7
BOX_MIN = 0.5  # crop check of a further target box
PAD = 0.2  # context around the label box in the crop
REAL_Q = "Is this a real photograph, not a drawing, a painting, a 3D render or a toy?"
CROP_Q = "Is this a {c}?"
# asked the other way round: a "yes" is the bad answer
PLACE_Q = "Is anything strange or impossible about where the {c} is or how big it is?"
TEXT_Q = "Is the lettering on the sign misspelled or garbled?"
HEAD_Q = "Does this picture show the head of a parking meter with little or no pole below it?"
COMPLETE_Q = "Does every {c} in this image have a yellow box around it?"
EXTRA_CLASSES = ("stop sign", "parking meter")
PARTS = ("p_present", "p_real", "p_crop", "p_place", "p_extra", "p_complete")


class Judge(Protocol):
    def p_yes(self, image: str | Path, question: str) -> float: ...

    def ground(self, image: str | Path, label: str, width: int, height: int) -> Box | None: ...


def crop(path: Path, box: Box, out: Path, pad: float = PAD) -> Path:
    img = Image.open(path).convert("RGB")
    w, h = box[2] - box[0], box[3] - box[1]
    region = (
        max(0, box[0] - pad * w),
        max(0, box[1] - pad * h),
        min(img.width, box[2] + pad * w),
        min(img.height, box[3] + pad * h),
    )
    c = img.crop(region)
    scale = 448 / max(c.size)
    size = (max(1, round(c.width * scale)), max(1, round(c.height * scale)))
    c.resize(size).save(out, quality=90)
    return out


def draw_boxes(path: Path, boxes: list[Box], out: Path) -> Path:
    img = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(img)
    for b in boxes:
        d.rectangle(b, outline=(255, 210, 0), width=max(3, img.width // 200))
    img.save(out, quality=90)
    return out


def agrees(a: Box, b: Box) -> bool:
    # v1 also accepted one box inside the other (IoU >= 0.3); that let meter boxes with the pole
    # through, and the strict rule agreed better with the person on the dev split
    return iou(a, b) >= GROUND_IOU


def combine(parts: dict[str, float], ground_ok: bool) -> dict:
    """Overall score, pass flag, and the weakest check (what to fix in the next prompts)."""
    score = 1.0
    for k in PARTS:
        score *= parts[k]
    weakest = min(PARTS, key=lambda k: parts[k])
    if not ground_ok and score >= THRESHOLD:
        weakest = "ground"
    passed = score >= THRESHOLD and ground_ok
    return {"score": round(score, 4), "passed": passed, "weakest": weakest}


def check_boxes(judge: Judge, d: dict, crops: Path) -> tuple[list[dict], list[dict]]:
    """Ask the crop question on every further target box: (boxes kept, boxes dropped)."""
    path, kept, dropped = Path(d["path"]), [], []
    for k, b in enumerate(d["boxes"]):
        if k == 0 or b["class_name"] not in TARGETS:
            kept.append(b)
            continue
        c = crop(path, b["box"], crops / f"{d['image_id']}_extra{k}.jpg")
        p = judge.p_yes(c, CROP_Q.format(c=b["class_name"]))
        (kept if p >= BOX_MIN else dropped).append(b | {"p_crop": round(p, 4)})
    return kept, dropped


def class_check(judge: Judge, d: dict, boxes: list[dict], crops: Path) -> float:
    cls, path = d["class_name"], Path(d["path"])
    if cls == "stop sign":
        return 1 - judge.p_yes(path, TEXT_Q)
    if cls == "parking meter":
        heads = [
            judge.p_yes(crop(path, b["box"], crops / f"{d['image_id']}_tight{k}.jpg", 0.0), HEAD_Q)
            for k, b in enumerate(boxes)
            if b["class_name"] == "parking meter"
        ]
        return min(heads, default=1.0)
    return 1.0


def judge_one(judge: Judge, d: dict, crops: Path) -> dict:
    cls, path, main = d["class_name"], Path(d["path"]), d["main"]
    w, h = Image.open(path).size
    boxes, dropped = check_boxes(judge, d, crops)
    targets = [b["box"] for b in boxes if b["class_name"] in TARGETS]
    boxed = draw_boxes(path, targets, crops / f"{d['image_id']}_boxed.jpg")
    parts = {
        "p_present": judge.p_yes(path, f"Is there a {cls} in this image?"),
        "p_real": judge.p_yes(path, REAL_Q),
        "p_crop": judge.p_yes(
            crop(path, main, crops / f"{d['image_id']}.jpg"), CROP_Q.format(c=cls)
        ),
        "p_place": 1 - judge.p_yes(path, PLACE_Q.format(c=cls)),
        "p_extra": class_check(judge, d, boxes, crops),
        "p_complete": judge.p_yes(boxed, COMPLETE_Q.format(c=cls)),
    }
    vlm_box = judge.ground(path, cls, w, h)
    # several instances: the VLM may box another one than the main label, so take the best match
    own = [b["box"] for b in boxes if b["class_name"] == cls] or [main]
    iou_ground = max(iou(vlm_box, b) for b in own) if vlm_box else 0.0
    ground_ok = bool(vlm_box) and any(agrees(vlm_box, b) for b in own)
    parts = {k: round(v, 4) for k, v in parts.items()}
    return (
        {"image_id": d["image_id"], "class_name": cls, "path": str(path)}
        | parts
        | {
            "iou_ground": round(iou_ground, 3),
            "ground_ok": ground_ok,
            "n_dropped": len(dropped),
            "dropped": dropped,
            "boxes": boxes,
        }
        | combine(parts, ground_ok)
    )


def drop_lines(folder: Path, d: dict, boxes: list[dict]) -> None:
    """Rewrite labels/<id>.txt with only the kept boxes (its lines follow d["boxes"])."""
    label = folder / "labels" / f"{Path(d['path']).stem}.txt"
    lines = label.read_text().splitlines()
    keep = {json.dumps(b["box"]) for b in boxes}
    lines = [ln for ln, b in zip(lines, d["boxes"], strict=True) if json.dumps(b["box"]) in keep]
    label.write_text("\n".join(lines) + "\n")


def judge_images(folder: Path, judge: Judge, con=None, run_id: str | None = None) -> list[dict]:
    """Judge every image pseudo_label kept; images it dropped are not judged."""
    labels = json.loads((folder / "labels.json").read_text())
    crops = folder / "crops"
    crops.mkdir(exist_ok=True)
    out = []
    for d in labels:
        if not d["kept"]:
            continue
        j = judge_one(judge, d, crops)
        boxes = j.pop("boxes")
        if j["dropped"]:
            drop_lines(folder, d, boxes)
            d["dropped"] = d.get("dropped", []) + j["dropped"]
            d["boxes"] = [{k: v for k, v in b.items() if k != "p_crop"} for b in boxes]
        out.append(j)
        if con is not None and run_id is not None:
            db.insert_judge_score(con, run_id, str(folder), j)
    (folder / "labels.json").write_text(json.dumps(labels, indent=1))
    (folder / "judge.json").write_text(json.dumps(out, indent=1))
    return out
