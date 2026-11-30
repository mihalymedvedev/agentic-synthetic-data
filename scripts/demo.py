"""Demo: the bear/panda detector on a few images, with boxes, in about a minute.

By default it runs the edge model (ONNX INT8, on the CPU): weights/bears_panda_yolo26n_int8.onnx,
which is not distributed in this version (weights/README.md), else the newest export under
runs/edge/. It runs on six D_test images picked with a fixed seed: four with bears or pandas,
two look-alikes without one. Without the bear data, pass --images: any folder of photos.
--weights takes any of this repo's detectors (.pt or .onnx).
Writes runs/demo/demo.jpg and prints each image's detections and inference time.

Usage: make demo [IMAGES=~/Pictures/bears]
       uv run python scripts/demo.py [--weights runs/edge/bears_fp32.onnx] [--images DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from agentic_synth import config
from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, NAMES

OUT = RUNS_DIR / "demo" / "demo.jpg"
SHIPPED = Path(__file__).resolve().parents[1] / "weights" / "bears_panda_yolo26n_int8.onnx"
EDGE = RUNS_DIR / "edge"
CANDIDATES = (SHIPPED, *(EDGE / f"bears_{k}.onnx" for k in ("int8_head_fp32", "int8", "fp32")))
COLORS = {0: (214, 120, 42), 1: (43, 130, 217)}  # BGR: bear blue-ish, panda orange-ish
CONF = 0.25


def default_weights() -> Path | None:
    for p in CANDIDATES:
        if p.exists():
            return p
    f = RUNS_DIR / "tune" / "final" / "agent_d0" / "result.json"
    return Path(json.loads(f.read_text())["weights"]) if f.exists() else None


def default_images(n_pos: int = 4, n_neg: int = 2, seed: int = 0) -> list[tuple[Path, str]]:
    """D_test images with a fixed seed: (path, what is in it)."""
    from agentic_synth.tools.generate import label_path, read_yolo

    pos, neg = [], []
    for p in (BEARS_DIR / "test.txt").read_text().split():
        gt = read_yolo(label_path(Path(p)))
        if gt:
            pos.append((Path(p), " + ".join(sorted({NAMES[c] for c, _ in gt}))))
        else:
            neg.append((Path(p), "no bear or panda"))
    rng = random.Random(seed)
    return rng.sample(pos, n_pos) + rng.sample(neg, n_neg)


def tile(
    img,
    dets: list[tuple[int, float, list[float]]],
    caption: str,
    w_out: int = 420,
    h_out: int = 315,
):
    """The photo fitted into a w_out x h_out cell (centred), its boxes, and a caption below."""
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    s = min(w_out / w, h_out / h)
    img = cv2.resize(img, (round(w * s), round(h * s)))
    ox, oy = (w_out - img.shape[1]) // 2, (h_out - img.shape[0]) // 2
    canvas = np.full((h_out + 34, w_out, 3), (251, 252, 252), dtype=np.uint8)
    canvas[oy : oy + img.shape[0], ox : ox + img.shape[1]] = img
    for c, conf, (x1, y1, x2, y2) in dets:
        p1 = (ox + round(x1 * s), oy + round(y1 * s))
        p2 = (ox + round(x2 * s), oy + round(y2 * s))
        cv2.rectangle(canvas, p1, p2, COLORS[c], 3)
        label = f"{NAMES[c]} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = p1[1] - th - 8 if p1[1] - th - 8 >= 0 else p1[1]  # inside the box at the top edge
        cv2.rectangle(canvas, (p1[0], top), (p1[0] + tw + 6, top + th + 8), COLORS[c], -1)
        cv2.putText(
            canvas,
            label,
            (p1[0] + 3, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        caption,
        (6, h_out + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--images", type=Path, default=None, help="a folder of photos")
    args = p.parse_args()
    weights = args.weights or default_weights()
    if weights is None or not weights.exists():
        sys.exit(
            "No detector found. Train one (scripts/tune_run.py or scripts/bears_run.py) and "
            "export it (scripts/edge_export.py), or pass --weights."
        )
    if args.images:
        exts = {".jpg", ".jpeg", ".png"}
        items = [(q, q.name) for q in sorted(args.images.iterdir()) if q.suffix.lower() in exts]
    elif (BEARS_DIR / "test.txt").exists():
        items = default_images()
    else:
        sys.exit(
            "No images: pass a folder of photos (make demo IMAGES=<folder>) or build the "
            "bear data (uv run asd-build-bears)."
        )

    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(weights), task="detect")
    device = config.DEVICE if weights.suffix == ".pt" else "cpu"
    print(f"model: {weights} ({device})")
    tiles = []
    for path, what in items:
        r = model.predict(str(path), conf=CONF, imgsz=640, device=device, verbose=False)[0]
        dets = [
            (int(c), float(f), b)
            for c, f, b in zip(
                r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), strict=True
            )
        ]
        found = ", ".join(f"{NAMES[c]} {f:.2f}" for c, f, _ in dets) or "nothing"
        name = path.name if what == path.name else f"{path.name}: {what}"
        print(f"{name} -> {found}  ({r.speed['inference']:.0f} ms)")
        tiles.append(tile(r.orig_img, dets, what))
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 251))
    rows = [np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), np.vstack(rows))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
