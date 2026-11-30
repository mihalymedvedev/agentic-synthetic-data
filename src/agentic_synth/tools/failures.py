"""analyze_failures: where a trained detector misses on D_dev, and what to generate next.

Every target object in D_dev gets tags once (scripts/dev_tags.py, cached in runs/dev_tags.json):
from its box (small / medium / large by COCO's pixel areas, cut off by the image edge, one of
several in the image) and from the VLM. Night and bad weather are clear-cut (most answers are near
0, P(yes) >= 0.5 is the tag). Partly hidden, blurry, unusual look and steep angle are not: the
median answer is 0.6-0.8, so 0.5 would tag nearly everything (114 of 119 hydrants "at an angle").
Their ranking looked right at the top and bottom of each (an informal look, not a measurement),
so these tags go to the top quarter of each class. The tags do not depend on the detector, so an
analysis only runs the detector on D_dev and counts: recall per tag shows the conditions it
misses most, and each tag maps to a phrase the planner can put into the next scenes. Missed
objects that another class covers are counted as confusions, and the VLM names what the false
alarms really are. Detections count from CONF, and match a ground-truth box of the class at
IoU >= MATCH_IOU.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Protocol

from PIL import Image

from agentic_synth import config
from agentic_synth.boxes import Box, iou
from agentic_synth.config import RUNS_DIR
from agentic_synth.data.splits import TARGETS, YOLO_DIR
from agentic_synth.tools import generate as gen
from agentic_synth.tools import judge as jd

TAGS_PATH = RUNS_DIR / "dev_tags.json"
CROPS = RUNS_DIR / "dev_crops"
CONF = 0.25
MATCH_IOU = 0.5
MIN_SLICE = 5  # a tag needs this many objects before its recall is reported
SMALL, LARGE = 32**2, 96**2  # COCO area thresholds, in pixels of the original image
VLM_TAGS = {  # tag: (question, asked on: the image, a crop with context, a tight crop)
    "night": ("Was this photo taken at night or in the dark?", "image"),
    "weather": ("Is there snow, rain or fog in this photo?", "image"),
    "occluded": ("Is the {c} partly hidden behind something?", "context"),
    "blurry": ("Is the {c} blurry or out of focus?", "crop"),
    "unusual": ("Does this {c} look unusual, with an uncommon color, shape or design?", "crop"),
    "angle": ("Is the {c} seen from the side, from behind or at a steep angle?", "crop"),
}
HINTS = {  # tag -> words for the next scenes
    "small": "far away and small in the frame",
    "medium": "at a medium distance",
    "large": "close up, filling much of the frame",
    "truncated": "partly cut off by the edge of the photo",
    "crowd": "several of them in one scene",
    "night": "at night, lit by street lights",
    "weather": "in snow, rain or fog",
    "occluded": "partly hidden behind a car, a person or a bush",
    "blurry": "slightly blurred, as in a quick phone snapshot",
    "unusual": "with an uncommon color or design",
    "angle": "seen from the side or from behind",
}
ABSOLUTE = ("night", "weather")  # P(yes) >= 0.5; the other VLM tags: the top TOP_SHARE per class
TOP_SHARE = 0.25
NAME_Q = "What is the object in the middle of this picture? Answer with two or three words."
DESCRIBE_Q = (
    "Describe this photo in one short sentence: the place, the light, and how the {c} looks in it."
)


class Vlm(Protocol):
    def p_yes(self, image: str | Path, question: str) -> float: ...

    def ask(self, image: str | Path, question: str, max_tokens: int = 200) -> str: ...


class Predictor(Protocol):
    def predict(self, paths: list[Path]) -> dict[Path, list[tuple[float, int, Box]]]:
        """{image: [(confidence, class id, pixel xyxy)]}"""
        ...


def dev_objects(names: list[str], dev_list: Path = YOLO_DIR / "dev.txt") -> list[dict]:
    """Every target object in D_dev, with its pixel box and box-based tags."""
    out = []
    for line in dev_list.read_text().split():
        path = Path(line)
        gt = gen.read_yolo(gen.label_path(path))
        targets = [(names[c], b) for c, b in gt if names[c] in TARGETS]
        if not targets:
            continue
        w, h = Image.open(path).size
        for cls in sorted({c for c, _ in targets}):
            boxes = [b for c, b in targets if c == cls]
            for k, b in enumerate(boxes):
                px = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
                area = (px[2] - px[0]) * (px[3] - px[1])
                size = "small" if area < SMALL else "large" if area >= LARGE else "medium"
                edge = min(px[0], px[1], w - px[2], h - px[3]) <= 2
                tags = [size] + ["truncated"] * edge + ["crowd"] * (len(boxes) > 1)
                out.append(
                    {
                        "key": f"{path.stem}|{cls}|{k}",
                        "path": str(path),
                        "tags": tags,
                        "class_name": cls,
                        "box": [round(v, 1) for v in px],
                    }
                )
    return out


def tag_objects(vlm: Vlm, objects: list[dict], cache: Path = TAGS_PATH, every: int = 20) -> dict:
    """{key: {tag: P(yes)}} for the VLM tags, cached; only new objects are asked."""
    done = json.loads(cache.read_text()) if cache.exists() else {}
    CROPS.mkdir(parents=True, exist_ok=True)
    todo = [o for o in objects if o["key"] not in done]
    for n, o in enumerate(todo, 1):
        path, cls, stem = Path(o["path"]), o["class_name"], o["key"].replace("|", "_")
        on = {
            "image": path,
            "context": jd.crop(path, o["box"], CROPS / f"{stem}_ctx.jpg", pad=0.5),
            "crop": jd.crop(path, o["box"], CROPS / f"{stem}.jpg"),
        }
        done[o["key"]] = {
            t: round(vlm.p_yes(on[where], q.format(c=cls)), 4) for t, (q, where) in VLM_TAGS.items()
        }
        if n % every == 0 or n == len(todo):
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(done, indent=0))
            print(f"[tags] {n}/{len(todo)}", flush=True)
    return done


def vlm_tag_sets(objects: list[dict], vlm_tags: dict) -> dict[str, list[str]]:
    """{key: VLM tags} for objects of one class: ABSOLUTE tags at P >= 0.5, the others when P is
    also in the top TOP_SHARE of the class."""
    cut = {}
    for t in VLM_TAGS:
        ps = sorted(vlm_tags[o["key"]].get(t, 0.0) for o in objects if o["key"] in vlm_tags)
        cut[t] = 0.5 if t in ABSOLUTE or not ps else max(0.5, ps[int(len(ps) * (1 - TOP_SHARE))])
    return {
        o["key"]: [t for t, p in vlm_tags[o["key"]].items() if p >= cut[t]]
        for o in objects
        if o["key"] in vlm_tags
    }


def analyze(
    predictor: Predictor,
    class_name: str,
    names: list[str],
    objects: list[dict],
    vlm_tags: dict,
    dev_list: Path = YOLO_DIR / "dev.txt",
) -> dict:
    """Recall per tag, confusions and false alarms of one class on D_dev, without the VLM."""
    cls = names.index(class_name)
    paths = [Path(p) for p in dev_list.read_text().split()]
    preds = predictor.predict(paths)
    objs = [o for o in objects if o["class_name"] == class_name]
    extra = vlm_tag_sets(objs, vlm_tags)

    def tags_of(o: dict) -> list[str]:
        return o["tags"] + extra.get(o["key"], [])

    gt_by_path: dict[str, list[dict]] = {}
    for o in objs:
        gt_by_path.setdefault(o["path"], []).append(o)
    found, false_alarms, confused = set(), [], Counter()
    for path in paths:
        mine = sorted(
            [p for p in preds.get(path, []) if p[1] == cls and p[0] >= CONF], key=lambda p: -p[0]
        )
        gts = gt_by_path.get(str(path), [])
        free = {o["key"] for o in gts}
        for conf, _, box in mine:  # greedy, most confident first
            best = max(
                (o for o in gts if o["key"] in free), default=None, key=lambda o: iou(box, o["box"])
            )
            if best and iou(box, best["box"]) >= MATCH_IOU:
                free.discard(best["key"])
                found.add(best["key"])
            else:
                false_alarms.append({"path": str(path), "box": box, "conf": round(conf, 3)})
        for o in gts:
            if o["key"] in found:
                continue
            others = [
                p
                for p in preds.get(path, [])
                if p[1] != cls and p[0] >= CONF and iou(p[2], o["box"]) >= MATCH_IOU
            ]
            if others:
                confused[names[max(others, key=lambda p: p[0])[1]]] += 1
    n = len(objs)
    recall = len(found) / n if n else 0.0
    slices = []
    for tag in HINTS:
        sel = [o for o in objs if tag in tags_of(o)]
        if len(sel) >= MIN_SLICE:
            r = sum(o["key"] in found for o in sel) / len(sel)
            slices.append({"tag": tag, "n": len(sel), "recall": round(r, 3), "hint": HINTS[tag]})
    slices.sort(key=lambda s: s["recall"])
    missed = [o | {"tags": tags_of(o)} for o in objs if o["key"] not in found]
    missed.sort(key=lambda o: -(o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
    false_alarms.sort(key=lambda f: -f["conf"])
    return {
        "class_name": class_name,
        "n_objects": n,
        "n_found": len(found),
        "recall": round(recall, 3),
        "n_false_alarms": len(false_alarms),
        "slices": slices,
        "weakest": [s["hint"] for s in slices if s["recall"] < recall - 0.05][:3],
        "confused_with": dict(confused.most_common()),
        "missed": missed,
        "false_alarms": false_alarms,
    }


def explain(vlm: Vlm, report: dict, n_examples: int = 5, n_alarms: int = 15) -> dict:
    """Name what the most confident false alarms show, and describe the largest misses."""
    CROPS.mkdir(parents=True, exist_ok=True)
    names = Counter()
    for k, f in enumerate(report["false_alarms"][:n_alarms]):
        c = jd.crop(Path(f["path"]), f["box"], CROPS / f"fa_{k}.jpg")
        names[vlm.ask(c, NAME_Q, max_tokens=12).strip().strip(".").lower()] += 1
    examples = []
    for o in report["missed"][:n_examples]:
        text = vlm.ask(o["path"], DESCRIBE_Q.format(c=report["class_name"]), max_tokens=60)
        examples.append(
            {"image": o["path"], "box": o["box"], "tags": o["tags"], "description": text.strip()}
        )
    return report | {"false_alarms_on": dict(names.most_common()), "examples": examples}


class YoloPredictor:
    def __init__(self, weights: Path):
        self.weights = weights

    def predict(self, paths: list[Path]) -> dict[Path, list[tuple[float, int, Box]]]:
        from ultralytics import YOLO

        model, out = YOLO(str(self.weights)), {}
        for k in range(0, len(paths), 32):
            batch = paths[k : k + 32]
            res = model.predict(
                [str(p) for p in batch], conf=0.05, max_det=300, device=config.DEVICE, verbose=False
            )
            for p, r in zip(batch, res, strict=True):
                out[p] = list(
                    zip(
                        r.boxes.conf.tolist(),
                        [int(c) for c in r.boxes.cls.tolist()],
                        r.boxes.xyxy.tolist(),
                        strict=True,
                    )
                )
        return out
