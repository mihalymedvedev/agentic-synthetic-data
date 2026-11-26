"""Experiment B's models on D_test again, at a low confidence threshold, for matched-recall numbers.

The stored test results count detections at conf 0.25 only, so two models are compared at
whatever recall each happens to reach there. This predicts D_test again at conf 0.01, keeps every
detection, and stores for each model the false-alarm rate and the share of missed bears and
pandas at every threshold from 0.01 to 0.95 (the same counting as detector/bears_eval.py).
scripts/matched_recall.py then compares the models at the same recall.

It checks itself on every model: counted at 0.25, the curve must give the stored false alarms
and misses. Models: the hand-made arms (runs/bears), the data agents' submitted and retrained
models (runs/improve/final, runs/rounds/final), the reference trainings, and the training
supervisor's final models.

Writes runs/reinfer/<group>/<name>.json (curve and every detection) and
runs/reinfer/curves.json (curves and the check only; with --only, the other models' entries
stay). Usage:
  uv run python scripts/reinfer_test.py [--only PATTERN]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from agentic_synth.boxes import iou
from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR
from agentic_synth.detector.bears_eval import MATCH_IOU, rates

OUT = RUNS_DIR / "reinfer"
FLOOR = 0.01
GRID = [round(0.01 + 0.005 * i, 3) for i in range(189)]  # 0.010 ... 0.950
TOL = 0.2  # percentage points: one image of D_test's negatives is about 0.3


def models() -> list[tuple[str, Path, dict | None]]:
    """(name, weights, stored {'fa', 'missed'} at 0.25 or None)."""
    out = []
    for f in sorted((RUNS_DIR / "bears").glob("bears_*_s[0-9].json")):
        r = json.loads(f.read_text())
        w = RUNS_DIR / "yolo" / f.stem / "weights" / "last.pt"
        stored = rates(r["test_confusion"]) if "test_confusion" in r else None
        out.append((f"bears/{f.stem.removeprefix('bears_')}", w, stored))
    for exp in ("improve", "rounds", "tune"):
        for sub in ("final", "reference"):
            for f in sorted((RUNS_DIR / exp / sub).glob("*/result.json")):
                r = json.loads(f.read_text())
                if "weights" not in r:
                    continue
                t = r.get("test") or {}
                stored = {"fa": t["fa"], "missed": t["missed"]} if "fa" in t else None
                out.append((f"{exp}/{sub}/{f.parent.name}", Path(r["weights"]), stored))
    return out


def predict(weights: Path, images: list[Path]) -> list[list]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    dets = []
    for k in range(0, len(images), 32):
        batch = images[k : k + 32]
        res = model.predict([str(p) for p in batch], conf=FLOOR, max_det=300, device="mps",
                            verbose=False)  # fmt: skip
        for r in res:
            dets.append([[int(c), round(s, 4), [round(x, 5) for x in b]]
                         for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                            r.boxes.xyxyn.tolist(), strict=True)])  # fmt: skip
    return dets


def curve(gts: list[list], dets: list[list]) -> list[dict]:
    """At each threshold: false alarms (negative images with any detection) and missed objects,
    counted as detector/bears_eval.py does (best-IoU prediction, matched at IoU 0.5)."""
    out = []
    n_neg = sum(1 for g in gts if not g)
    n_obj = sum(len(g) for g in gts)
    for t in GRID:
        neg_hit = missed = 0
        for g, d in zip(gts, dets, strict=True):
            preds = [(c, b) for c, s, b in d if s >= t]
            if not g:
                neg_hit += bool(preds)
            for _, b in g:
                best = max(preds, key=lambda p: iou(p[1], b), default=None)
                missed += not (best is not None and iou(best[1], b) >= MATCH_IOU)
        out.append({"t": t, "fa": 100 * neg_hit / n_neg, "missed": 100 * missed / n_obj})
    return out


def main() -> None:
    from agentic_synth.tools.generate import label_path, read_yolo

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", help="regex on the model name")
    args = ap.parse_args()
    images = [Path(p) for p in (BEARS_DIR / "test.txt").read_text().split()]
    gts = [[[c, b] for c, b in read_yolo(label_path(p))] for p in images]
    todo = [m for m in models() if not args.only or re.search(args.only, m[0])]
    summary, problems = {}, []
    for name, w, stored in todo:
        if not w.exists():
            problems.append(f"{name}: no weights at {w}")
            continue
        t0 = time.time()
        dets = predict(w, images)
        c = curve(gts, dets)
        at = next(p for p in c if p["t"] == 0.25)
        check = None
        if stored:
            check = {k: [round(stored[k], 2), round(at[k], 2)] for k in ("fa", "missed")}
            if any(abs(a - b) > TOL for a, b in check.values()):
                problems.append(f"{name}: at 0.25 stored vs now {check}")
        rec = {"name": name, "weights": str(w.relative_to(RUNS_DIR.parent)), "floor": FLOOR,
               "check_at_0.25": check, "curve": c}  # fmt: skip
        p = OUT / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec | {"images": [str(i.name) for i in images], "dets": dets}))
        summary[name] = rec
        print(f"{name:34s} {time.time() - t0:5.1f}s  check {check}", flush=True)
    done = len(summary)
    path = OUT / "curves.json"
    if args.only and path.exists():  # a partial run keeps the other models' curves
        summary = json.loads(path.read_text()) | summary
    path.write_text(json.dumps(summary, indent=1))
    print(f"{done} models; curves.json holds {len(summary)}; problems: {len(problems)}")
    for q in problems:
        print("  " + q)


if __name__ == "__main__":
    main()
