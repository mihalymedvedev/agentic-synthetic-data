"""pseudo_label + judge_images on a folder of generated images, with a summary and a review sheet.

Usage: uv run python scripts/label_judge.py runs/gen/smoke
Output: <folder>/labels.json, judge.json, reports/label_judge_<folder>.md and .jpg
(label boxes: yellow = target class, blue = other classes; caption = judge score and verdict).
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth import db
from agentic_synth.config import REPORTS_DIR
from agentic_synth.data.splits import TARGETS
from agentic_synth.tools import generate as gen
from agentic_synth.tools import judge as jd
from agentic_synth.tools import label as lb


def sheet(labels: list[dict], judged: dict[str, dict], path: Path, tile: int = 300) -> None:
    cols = 6
    rows = -(-len(labels) // cols)
    out = Image.new("RGB", (cols * tile, rows * (tile + 30)), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for k, lab in enumerate(labels):
        img = Image.open(lab["path"]).convert("RGB")
        s = tile / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)))
        draw = ImageDraw.Draw(img)
        for b in lab["boxes"]:
            color = (255, 210, 0) if b["class_name"] in TARGETS else (60, 140, 255)
            draw.rectangle([v * s for v in b["box"]], outline=color, width=3)
        x, y = (k % cols) * tile, (k // cols) * (tile + 30)
        out.paste(img, (x, y))
        j = judged.get(lab["image_id"])
        if j:
            text = f"{j['score']:.2f} {'pass' if j['passed'] else 'fail: ' + j['weakest']}"
        else:
            text = f"dropped: {lab['reason']}"
        d.text((x + 4, y + tile + 2), f"#{k} {lab['mode']} {text}", fill="black")
        iou = f"IoU req {lab['iou_req']:.2f}" if lab["iou_req"] is not None else ""
        d.text((x + 4, y + tile + 15), iou, fill=(90, 90, 90))
    out.save(path, quality=85)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    folder = args.folder
    names = gen.class_names()
    con = db.connect()
    run = db.new_run(con, "label", {"folder": str(folder), "base": lb.BASE_LABELER})
    labels = lb.pseudo_label(folder, lb.ModelLabeler(names), names, con, run)
    from agentic_synth.models.vlm import Vlm

    vlm = Vlm()
    run = db.new_run(con, "judge", {"folder": str(folder), "threshold": jd.THRESHOLD})
    judged = {j["image_id"]: j for j in jd.judge_images(folder, vlm, con, run)}
    vlm.close()

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for lab in labels:
        groups[(lab["class_name"], lab["mode"])].append(lab)
    lines = [f"# pseudo_label + judge_images: `{folder}`", "",
             f"Base-class labeller: {lb.BASE_LABELER}. Judge threshold {jd.THRESHOLD}, "
             f"grounding IoU {jd.GROUND_IOU}.", "",
             "| class | mode | images | kept by pseudo_label | passed the judge | mean judge "
             "score | mean IoU with request | other-class boxes per kept image |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (cls, mode), labs in sorted(groups.items()):
        kept = [x for x in labs if x["kept"]]
        js = [judged[x["image_id"]] for x in kept]
        ious = [x["iou_req"] for x in labs if x["iou_req"] is not None]
        other = [sum(b["class_name"] not in TARGETS for b in x["boxes"]) for x in kept]
        cells = [
            str(len(labs)),
            str(len(kept)),
            str(sum(j["passed"] for j in js)),
            f"{statistics.mean(j['score'] for j in js):.2f}" if js else "-",
            f"{statistics.mean(ious):.2f}" if ious else "-",
            f"{statistics.mean(other):.1f}" if other else "-",
        ]
        lines.append(f"| {cls} | {mode} | " + " | ".join(cells) + " |")
    fails = defaultdict(int)
    for j in judged.values():
        if not j["passed"]:
            fails[j["weakest"]] += 1
    lines += ["", "Why images failed the judge (weakest check): "
              + (", ".join(f"{k} {v}" for k, v in sorted(fails.items())) or "none")]  # fmt: skip
    name = folder.name
    sheet(labels, judged, REPORTS_DIR / f"label_judge_{name}.jpg")
    lines += ["", f"Review sheet: `reports/label_judge_{name}.jpg`"]
    (REPORTS_DIR / f"label_judge_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
