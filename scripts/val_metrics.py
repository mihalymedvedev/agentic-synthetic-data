"""Experiment B's models with Ultralytics' standard validation on D_test, plus a confusion matrix.

For every model in the README's table: precision (P), recall (R), mAP50 and mAP50-95, overall and
per class, from Ultralytics' validation. P and R are its summary values: the mean over bear and
panda, at the confidence that maximises F1.

The confusion matrix is counted at the deployment threshold, conf 0.25, from the detections that
scripts/reinfer_test.py stored. Ultralytics' own matrix uses the validation threshold (0.001),
where hundreds of low-confidence boxes count as false positives. Matching is Ultralytics' rule:
one-to-one, by IoU of at least 0.45, highest IoU first. Rows are what the detector said (bear,
panda, nothing); columns are what was there (bear, panda, nothing). A box on a photo with no bear
or panda lands in the last column.

It checks itself: each model's mAP50-95 per class must equal its stored test AP, which the
experiment scripts computed with the same Ultralytics validation.

The free-mode Qwen runs' own model files were overwritten by the rounds-mode Qwen runs, which
used the same run names. Run 2 is here with its image sets trained again at training seed 0
(improve/final/q2_t0_d*, `scripts/improve_run.py seed0 q2`); run 1 submitted the start model.

Writes runs/val_metrics/<group>/<name>.json and runs/val_metrics/summary.json (with --only,
the other models' entries stay).
Usage: uv run python scripts/val_metrics.py [--only PATTERN]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, NAMES
from agentic_synth.detector.yolo import COMMON

OUT = RUNS_DIR / "val_metrics"
PATTERNS = [
    "bears/real50_s{k}",
    "bears/real50_synth_s{k}",
    "bears/real50_pos_s{k}",
    "bears/real50_neg_s{k}",
    "improve/final/a1_t0_d{k}",
    "improve/final/a2_t0_d{k}",
    "improve/final/q2_t0_d{k}",
    "rounds/final/c1_d{k}",
    "rounds/final/c2_d{k}",
    "rounds/final/q1_d{k}",
    "rounds/final/q2_d{k}",
    "rounds/final/q3_d{k}",
    "rounds/final/q4_d{k}",
    "rounds/final/q5_d{k}",
    "rounds/final/w1_d{k}",
    "rounds/final/w2_d{k}",
    "rounds/final/w3_d{k}",
    "rounds/final/w4_d{k}",
]


def weights_and_stored(name: str) -> tuple[Path, dict[str, float]]:
    """The model file and its stored D_test AP50-95 per class (0-1)."""
    if name.startswith("bears/"):
        stem = f"bears_{name.removeprefix('bears/')}"
        r = json.loads((RUNS_DIR / "bears" / f"{stem}.json").read_text())
        return RUNS_DIR / "yolo" / stem / "weights" / "last.pt", r["test"]
    exp, sub, run = name.split("/")
    r = json.loads((RUNS_DIR / exp / sub / run / "result.json").read_text())
    t = r.get("test") or {}
    stored = {c: t[c] / 100 if t.get(c, 0) > 1 else t.get(c) for c in NAMES if c in t}
    return Path(r["weights"]), stored


def confusion(name: str, conf: float = 0.25, iou_min: float = 0.45) -> list[list[int]]:
    """3 x 3 counts, rows predicted (bear, panda, background), columns true (same order)."""
    from agentic_synth.boxes import iou
    from agentic_synth.tools.generate import label_path, read_yolo

    rec = json.loads((RUNS_DIR / "reinfer" / f"{name}.json").read_text())
    images = [Path(p) for p in (BEARS_DIR / "test.txt").read_text().split()]
    assert [p.name for p in images] == rec["images"], name
    bg = len(NAMES)
    m = [[0] * (bg + 1) for _ in range(bg + 1)]
    for img, dets in zip(images, rec["dets"], strict=True):
        gts = read_yolo(label_path(img))
        preds = [(c, b) for c, s, b in dets if s >= conf]
        pairs = sorted(
            (
                (iou(pb, gb), i, j)
                for i, (_, gb) in enumerate(gts)
                for j, (_, pb) in enumerate(preds)
            ),
            reverse=True,
        )
        used_g, used_p = set(), set()
        for v, i, j in pairs:
            if v < iou_min:
                break
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            m[preds[j][0]][gts[i][0]] += 1
        for i, (c, _) in enumerate(gts):
            if i not in used_g:
                m[bg][c] += 1
        for j, (c, _) in enumerate(preds):
            if j not in used_p:
                m[c][bg] += 1
    return m


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", help="regex on the model name")
    args = ap.parse_args()
    names = [p.format(k=k) for p in PATTERNS for k in range(3)]
    names = [n for n in names if not args.only or re.search(args.only, n)]
    summary, problems = {}, []
    for name in names:
        w, stored = weights_and_stored(name)
        t0 = time.time()
        common = {k: v for k, v in COMMON.items() if k not in ("workers", "plots", "verbose")}
        r = YOLO(str(w)).val(data=str(BEARS_DIR / "test.yaml"), plots=False, verbose=False,
                             project=str(OUT / "_ultralytics"), name=name.replace("/", "_"),
                             exist_ok=True, **common)  # fmt: skip
        idx = [int(i) for i in r.box.ap_class_index]
        per_class = {
            NAMES[c]: {
                "p": float(r.box.p[j]),
                "r": float(r.box.r[j]),
                "map50": float(r.box.ap50[j]),
                "map50_95": float(r.box.ap[j]),
            }  # fmt: skip
            for j, c in enumerate(idx)
        }
        check = {c: [round(stored[c], 4), round(per_class[c]["map50_95"], 4)]
                 for c in NAMES if c in stored and stored[c] is not None}  # fmt: skip
        if any(abs(a - b) > 0.002 for a, b in check.values()):
            problems.append(f"{name}: stored vs now {check}")
        rec = {
            "name": name,
            "weights": str(w.relative_to(RUNS_DIR.parent)) if w.is_absolute() else str(w),
            "p": float(r.box.mp), "r": float(r.box.mr),
            "map50": float(r.box.map50), "map50_95": float(r.box.map),
            "per_class": per_class,
            "confusion_at_0.25": confusion(name),
            "confusion_labels": [*NAMES, "background"],
            "check_map50_95": check,
        }  # fmt: skip
        p = OUT / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1))
        summary[name] = rec
        print(f"{name:28s} {time.time() - t0:5.1f}s  P {rec['p']:.3f} R {rec['r']:.3f} "
              f"mAP50 {rec['map50']:.3f} mAP50-95 {rec['map50_95']:.3f}  check {check}",
              flush=True)  # fmt: skip
    done = len(summary)
    path = OUT / "summary.json"
    if args.only and path.exists():  # a partial run keeps the other models' entries
        summary = json.loads(path.read_text()) | summary
    path.write_text(json.dumps(summary, indent=1))
    print(f"{done} models; summary.json holds {len(summary)}; problems: {len(problems)}")
    for q in problems:
        print("  " + q)


if __name__ == "__main__":
    main()
