"""Which labeller should box the other 77 classes on synthetic images, and at what threshold?

Generated hydrants come with cars, people and bicycles. Left unlabelled they become background
and the fine-tune learns to ignore them, which adds to the forgetting. Two candidates, measured
against the ground truth of base_val (500 COCO images, 77 classes, never trained on):
- the base detector (YOLO26n, trained on these 77 classes), and
- OWLv2 with the 77 class names as text queries.
Precision, recall and F1 at IoU 0.5 (class-aware) over a grid of score thresholds.

Usage: uv run python scripts/archive/labeler_check.py   (predictions cached in runs/labeler_check)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

from agentic_synth.boxes import match, nms
from agentic_synth.config import DEVICE, REPORTS_DIR, RUNS_DIR
from agentic_synth.data.splits import TARGETS
from agentic_synth.detector.yolo import PROJECT
from agentic_synth.tools.generate import class_names, label_path, list_images, read_yolo

OUT = RUNS_DIR / "labeler_check"
THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)
FLOOR = min(THRESHOLDS)


def ground_truth(images: list[Path], base: set[int]) -> dict[str, list[tuple[int, list[float]]]]:
    gt = {}
    for p in images:
        w, h = Image.open(p).size
        gt[p.stem] = [
            (c, [b[0] * w, b[1] * h, b[2] * w, b[3] * h])
            for c, b in read_yolo(label_path(p))
            if c in base
        ]
    return gt


def yolo_preds(images: list[Path], base: set[int]) -> tuple[dict, float]:
    from ultralytics import YOLO

    model = YOLO(str(PROJECT / "base" / "weights" / "last.pt"))
    out, t0 = {}, time.time()
    for k in range(0, len(images), 32):
        batch = images[k : k + 32]
        res = model.predict(
            [str(p) for p in batch], conf=FLOOR, max_det=300, device=DEVICE, verbose=False
        )
        for p, r in zip(batch, res, strict=True):
            out[p.stem] = [
                (s, int(c), b)
                for s, c, b in zip(
                    r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), strict=True
                )
                if int(c) in base
            ]
    return out, (time.time() - t0) / len(images)


def owl_preds(images: list[Path], names: list[str], base_ids: list[int]) -> tuple[dict, float]:
    from agentic_synth.models.owlv2 import Owlv2

    owl = Owlv2()
    queries = [names[c] for c in base_ids]
    out, t0 = {}, time.time()
    for i, p in enumerate(images):
        hits = owl.detect_many(p, queries, threshold=FLOOR)
        out[p.stem] = nms([(s, base_ids[q], b) for s, q, b in hits])
        if i % 100 == 0:
            print(f"[owl] {i}/{len(images)} {time.time() - t0:.0f} s", flush=True)
    owl.close()
    return out, (time.time() - t0) / len(images)


def scores(preds: dict, gt: dict, threshold: float) -> dict[str, float]:
    tp = fp = fn = 0
    for img, gts in gt.items():
        a, b, c = match([p for p in preds.get(img, []) if p[0] >= threshold], gts)
        tp, fp, fn = tp + a, fp + b, fn + c
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "boxes_per_image": (tp + fp) / len(gt)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = class_names()
    base_ids = [i for i, n in enumerate(names) if n not in TARGETS]
    base = set(base_ids)
    images = list_images("base_val")
    gt = ground_truth(images, base)
    preds, secs = {}, {}
    for name, fn in (
        ("base detector", lambda: yolo_preds(images, base)),
        ("OWLv2", lambda: owl_preds(images, names, base_ids)),
    ):
        cache = OUT / f"{name.split()[0].lower()}.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            preds[name], secs[name] = d["preds"], d["s_per_image"]
        else:
            preds[name], secs[name] = fn()
            cache.write_text(json.dumps({"preds": preds[name], "s_per_image": secs[name]}))
        print(f"[check] {name}: {secs[name]:.2f} s/image", flush=True)

    n_gt = sum(len(v) for v in gt.values())
    lines = [
        "# Labeller for the other 77 classes on synthetic images",
        "",
        f"base_val: {len(images)} images, {n_gt} ground-truth boxes of the 77 base classes. "
        "Class-aware matching at IoU 0.5.",
        "",
        "| Labeller | s/image | threshold | precision | recall | F1 | boxes/image |",
        "|---|---|---|---|---|---|---|",
    ]
    best = {}
    for name in preds:
        rows = [(t, scores(preds[name], gt, t)) for t in THRESHOLDS]
        best[name] = max(rows, key=lambda r: r[1]["f1"])
        for t, s in rows:
            mark = " **(best F1)**" if t == best[name][0] else ""
            cells = [f"{s[k]:.2f}" for k in ("precision", "recall", "f1")]
            lines.append(
                f"| {name} | {secs[name]:.2f} | {t}{mark} | "
                + " | ".join(cells)
                + f" | {s['boxes_per_image']:.1f} |"
            )
    gt_per_image = n_gt / len(images)
    lines += ["", f"Ground truth: {gt_per_image:.1f} boxes per image."]
    for name, (t, s) in best.items():
        lines.append(
            f"- {name}: best F1 {s['f1']:.2f} at {t} "
            f"(precision {s['precision']:.2f}, recall {s['recall']:.2f})"
        )
    (REPORTS_DIR / "labeler_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
