"""Precision, recall and false alarms of trained models on D_dev and D_test, beyond AP.

AP folds two things into one number: how many objects a model finds (recall) and how many of its
detections are right (precision). D_dev and D_test differ in what they punish: D_dev has 600
images, half of them with a target object; D_test has 5000, of which fewer than 200 have one. A
false alarm on an image without the class therefore weighs about ten times more on D_test. This
script reports, per model, split and target class, at a fixed confidence (CONF):

- P, R and F1, with detections matched greedily to ground truth at IoU >= MATCH_IOU;
- recall by COCO size (small < 32^2, large >= 96^2 pixels of the original image);
- the false alarms, by what they cover: the same class (a duplicate or a bad box), another
  target class, another COCO object (with its name), or nothing labelled; and the false alarms
  per 1000 images without the class, which is comparable across the two splits.

COCO misses some objects, so a "nothing labelled" false alarm can be a real, unlabelled object;
contact sheets of the most confident ones are written for a look by eye. Predictions are cached
(runs/pr/), so the report can be rebuilt without the GPU.

Usage: uv run python scripts/archive/pr_report.py [--models tag ...]
                                                  [--sheets claude_final static_57]
Output: reports/pr_dev_test.md, runs/pr/fp_<tag>_<split>_<class>.jpg
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import duckdb
from PIL import Image, ImageDraw

from agentic_synth.boxes import iou
from agentic_synth.config import DB_PATH, REPORTS_DIR, RUNS_DIR
from agentic_synth.data.splits import TARGETS, YOLO_DIR
from agentic_synth.tools import generate as gen
from agentic_synth.tools import train as tr
from agentic_synth.tools.failures import YoloPredictor

OUT = RUNS_DIR / "pr"
CONF, MATCH_IOU, NEAR_IOU, COVER_IOU = 0.25, 0.5, 0.1, 0.3
SMALL, LARGE = 32**2, 96**2
SPLITS = {  # dev_neg5000: D_dev + 5000 negatives (scripts/dev_negatives.py)
    "dev": YOLO_DIR / "dev.txt",
    "dev_neg5000": YOLO_DIR / "dev_neg5000.txt",
    "test": YOLO_DIR / "test.txt",
}
MODELS = {  # tag -> model name; the order of the report
    "baseline": "baseline_r2_n20_s0",
    "static_32": "synth_n20_s0_cb9561", "static_48": "synth_n20_s0_a4e002",
    "static_57": "synth_n20_s0_ad19aa", "all_136": "synth_n20_s0_a2bf57",
    "mode_free": "synth_n20_s0_386098", "mode_layout": "synth_n20_s0_a597c4",
    "mode_insert": "synth_n20_s0_a272ae",
    "qwen_1": "synth_n20_s0_58291d", "qwen_2": "synth_n20_s0_2222da",
    "claude_round1": "synth_n20_s0_364b3e", "claude_round2": "synth_n20_s0_6e2668",
    "claude_final": "synth_n20_s0_e2a6ab",
}  # fmt: skip
SHORT = {"fire hydrant": "FH", "stop sign": "SS", "parking meter": "PM"}


def names() -> list[str]:
    n = json.loads((YOLO_DIR / "dev.yaml").read_text())["names"]
    return [n[str(i)] for i in range(len(n))]


def ground_truth(split: str) -> dict[str, dict]:
    """{path: {"size": (w, h), "gt": [(class id, pixel box)]}}, cached."""
    cache = OUT / f"gt_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for line in SPLITS[split].read_text().split():
        path = Path(line)
        w, h = Image.open(path).size
        gt = [
            (c, [b[0] * w, b[1] * h, b[2] * w, b[3] * h])
            for c, b in gen.read_yolo(gen.label_path(path))
        ]
        out[line] = {"size": (w, h), "gt": gt}
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def predictions(model: str, split: str, target_ids: set[int]) -> dict[str, list]:
    """{path: [(conf, class id, pixel box)]} of the target classes at conf >= 0.05, cached."""
    cache = OUT / f"pred_{model}_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        weights = Path(tr.model_row(con, model)["weights"])
    finally:
        con.close()
    paths = [Path(p) for p in SPLITS[split].read_text().split()]
    raw = YoloPredictor(weights).predict(paths)
    out = {
        str(p): [
            (round(c, 4), k, [round(v, 1) for v in b]) for c, k, b in raw[p] if k in target_ids
        ]
        for p in paths
    }
    cache.write_text(json.dumps(out))
    return out


def size_of(box: list[float]) -> str:
    a = (box[2] - box[0]) * (box[3] - box[1])
    return "small" if a < SMALL else "large" if a >= LARGE else "medium"


def score(gt: dict, preds: dict, cls: int, nm: list[str]) -> dict:
    """P, R, recall by size and false alarms of one class, at CONF."""
    tp = fn = 0
    by_size = {s: [0, 0] for s in ("small", "medium", "large")}  # found, total
    kinds, covered, alarms = Counter(), Counter(), []
    neg_images = neg_alarms = 0
    for path, g in gt.items():
        mine = sorted(
            (p for p in preds.get(path, []) if p[1] == cls and p[0] >= CONF), key=lambda p: -p[0]
        )
        gts = [b for c, b in g["gt"] if c == cls]
        free = set(range(len(gts)))
        if not gts:
            neg_images += 1
            neg_alarms += len(mine)
        for conf, _, box in mine:
            best = max(free, default=None, key=lambda i: iou(box, gts[i]))
            if best is not None and iou(box, gts[best]) >= MATCH_IOU:
                free.discard(best)
                tp += 1
                continue
            if any(iou(box, b) >= NEAR_IOU for b in gts):
                kind = "same class (duplicate or bad box)"
            else:
                over = [(iou(box, b), c) for c, b in g["gt"] if c != cls]
                o_iou, o_cls = max(over, default=(0.0, -1))
                if o_iou >= COVER_IOU and nm[o_cls] in TARGETS:
                    kind = f"another target ({nm[o_cls]})"
                elif o_iou >= COVER_IOU:
                    kind = "another COCO object"
                    covered[nm[o_cls]] += 1
                else:
                    kind = "nothing labelled"
            kinds[kind] += 1
            alarms.append({"path": path, "box": box, "conf": conf, "kind": kind})
        for i, b in enumerate(gts):
            s = size_of(b)
            by_size[s][1] += 1
            if i not in free:
                by_size[s][0] += 1
        fn += len(free)
    fp = sum(kinds.values())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "p": p,
        "r": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "by_size": by_size,
        "kinds": dict(kinds),
        "covered": dict(covered),
        "neg_images": neg_images,
        "fp_per_1000_neg": 1000 * neg_alarms / max(neg_images, 1),
        "alarms": sorted(alarms, key=lambda a: -a["conf"]),
    }


def sheet(alarms: list[dict], path: Path, n: int = 12, side: int = 220) -> None:
    """The most confident false alarms, each with some context around the box."""
    tiles = []
    for a in alarms[:n]:
        im = Image.open(a["path"]).convert("RGB")
        x1, y1, x2, y2 = a["box"]
        pad = max(x2 - x1, y2 - y1) * 1.5 + 20
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = (
            max(cx - pad, 0),
            max(cy - pad, 0),
            min(cx + pad, im.width),
            min(cy + pad, im.height),
        )
        d = ImageDraw.Draw(im)
        d.rectangle(a["box"], outline=(255, 210, 0), width=3)
        t = im.crop(crop)
        t.thumbnail((side, side))
        tile = Image.new("RGB", (side, side + 18), "white")
        tile.paste(t, ((side - t.width) // 2, 0))
        ImageDraw.Draw(tile).text((4, side + 3), f"{a['conf']:.2f} {a['kind'][:28]}", fill="black")
        tiles.append(tile)
    if not tiles:
        return
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * side, rows * (side + 18)), "white")
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * side, (k // cols) * (side + 18)))
    out.save(path, quality=88)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--sheets", nargs="*", default=["claude_final", "static_57"])
    args = p.parse_args()
    nm = names()
    target_ids = {nm.index(t) for t in TARGETS}
    res: dict[str, dict] = {}
    for split in SPLITS:
        gt = ground_truth(split)
        for tag in args.models:
            preds = predictions(MODELS[tag], split, target_ids)
            res.setdefault(tag, {})[split] = {t: score(gt, preds, nm.index(t), nm) for t in TARGETS}
            print(f"[pr] {tag} {split} done", flush=True)

    def pc(x: float) -> str:
        return f"{100 * x:.0f}"

    lines = [
        "# Precision, recall and false alarms on D_dev and D_test",
        "",
        f"Detections at confidence >= {CONF}, matched to ground truth at IoU >= "
        f"{MATCH_IOU}. P, R and F1 in %. FP/1k neg: false alarms per 1000 images without "
        "the class. D_dev: 600 images; D_dev_neg5000: 5600; D_test: 5000.",
        "",
    ]
    for split in SPLITS:
        lines += [
            f"## {split.replace('dev', 'D_dev', 1).replace('test', 'D_test')}",
            "",
            "| model | "
            + " | ".join(f"{SHORT[t]} P / R" for t in TARGETS)
            + " | mean P / R / F1 | "
            + " | ".join(f"{SHORT[t]} FP/1k neg" for t in TARGETS)
            + " |",
            "|---|" + "---|" * (2 * len(TARGETS) + 1),
        ]
        for tag in args.models:
            s = res[tag][split]
            mp = sum(s[t]["p"] for t in TARGETS) / 3
            mr = sum(s[t]["r"] for t in TARGETS) / 3
            mf = sum(s[t]["f1"] for t in TARGETS) / 3
            lines.append(
                f"| {tag} | "
                + " | ".join(f"{pc(s[t]['p'])} / {pc(s[t]['r'])}" for t in TARGETS)
                + f" | {pc(mp)} / {pc(mr)} / {pc(mf)} | "
                + " | ".join(f"{s[t]['fp_per_1000_neg']:.0f}" for t in TARGETS)
                + " |"
            )
        lines += [
            "",
            f"Recall by size ({split}), found / total:",
            "",
            "| model | "
            + " | ".join(f"{SHORT[t]} {z}" for t in TARGETS for z in ("small", "medium", "large"))
            + " |",
            "|---|" + "---|" * 9,
        ]
        for tag in args.models:
            s = res[tag][split]
            lines.append(
                f"| {tag} | "
                + " | ".join(
                    f"{s[t]['by_size'][z][0]}/{s[t]['by_size'][z][1]}"
                    for t in TARGETS
                    for z in ("small", "medium", "large")
                )
                + " |"
            )
        lines += [
            "",
            f"False alarms by what they cover ({split}):",
            "",
            "| model | class | TP | FP | same class | another target | another COCO object "
            "| nothing labelled | most common objects under them |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for tag in args.models:
            for t in TARGETS:
                s = res[tag][split][t]
                k = s["kinds"]
                other_t = sum(v for kk, v in k.items() if kk.startswith("another target"))
                top = ", ".join(f"{c} {n}" for c, n in Counter(s["covered"]).most_common(3))
                lines.append(
                    f"| {tag} | {SHORT[t]} | {s['tp']} | {s['fp']} | "
                    f"{k.get('same class (duplicate or bad box)', 0)} | {other_t} | "
                    f"{k.get('another COCO object', 0)} | {k.get('nothing labelled', 0)}"
                    f" | {top} |"
                )
        lines.append("")
    (REPORTS_DIR / "pr_dev_test.md").write_text("\n".join(lines) + "\n")
    summary = {
        tag: {
            split: {
                t: {k: v for k, v in res[tag][split][t].items() if k != "alarms"} for t in TARGETS
            }
            for split in SPLITS
        }
        for tag in args.models
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for tag in args.sheets or []:
        if tag in res:
            for t in TARGETS:
                sheet(
                    res[tag]["test"][t]["alarms"], OUT / f"fp_{tag}_test_{t.replace(' ', '_')}.jpg"
                )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
