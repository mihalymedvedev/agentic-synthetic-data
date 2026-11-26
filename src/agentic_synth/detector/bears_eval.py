"""Experiment B's operating-point counts: what each true bear or panda is detected as, and how
many images without one get any detection (look-alike false alarms)."""

from __future__ import annotations

from pathlib import Path

from agentic_synth.boxes import iou
from agentic_synth.data.bears import BEARS_DIR, NAMES

CONF, MATCH_IOU = 0.25, 0.5
COCO_BEAR = 21


def confusion(weights: Path, split: str, base: bool = False, device: str = "mps") -> dict:
    """At conf 0.25 / IoU 0.5: what each true bear or panda is detected as, and how many
    negative images get any detection. For the base detector, its COCO 'bear' counts as bear.
    device "cpu" keeps an ONNX model on ONNX Runtime's CPU provider (mps would pick CoreML)."""
    from ultralytics import YOLO

    from agentic_synth.tools.generate import label_path, read_yolo

    model = YOLO(str(weights))
    images = [Path(p) for p in (BEARS_DIR / f"{split}.txt").read_text().split()]
    out = {f"{t}_as_{p}": 0 for t in NAMES for p in (*NAMES, "missed")}
    out |= {"neg_images": 0, "neg_images_with_detection": 0}
    for k in range(0, len(images), 32):
        batch = images[k : k + 32]
        results = model.predict([str(p) for p in batch], conf=CONF, device=device,
                                verbose=False)  # fmt: skip
        for img, res in zip(batch, results, strict=True):
            preds = []
            for c, b in zip(res.boxes.cls.tolist(), res.boxes.xyxyn.tolist(), strict=True):
                if base:
                    if int(c) == COCO_BEAR:
                        preds.append((0, b))
                else:
                    preds.append((int(c), b))
            gt = read_yolo(label_path(img))
            if not gt:
                out["neg_images"] += 1
                out["neg_images_with_detection"] += bool(preds)
            for c, b in gt:
                best = max(preds, key=lambda p: iou(p[1], b), default=None)
                hit = best is not None and iou(best[1], b) >= MATCH_IOU
                out[f"{NAMES[c]}_as_{NAMES[best[0]] if hit else 'missed'}"] += 1
    return out


def rates(c: dict) -> dict:
    """Percentages from confusion(): look-alike images with a detection, bears and pandas missed,
    pandas called bear."""
    nb = sum(c[f"bear_as_{p}"] for p in (*NAMES, "missed"))
    npd = sum(c[f"panda_as_{p}"] for p in (*NAMES, "missed"))
    return {
        "fa": 100 * c["neg_images_with_detection"] / max(1, c["neg_images"]),
        "missed": 100 * (c["bear_as_missed"] + c["panda_as_missed"]) / max(1, nb + npd),
        "p2b": 100 * c["panda_as_bear"] / max(1, npd),
    }
