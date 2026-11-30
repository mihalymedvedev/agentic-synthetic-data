"""Experiment B: check the Open Images bear/panda boxes with the VLM.

A first look at D_test showed red pandas and a wolverine labelled bear or panda, and a person in
a panda costume labelled panda. Every bear/panda box in D_test, D_dev and D_real (N = 50, all
seeds) is cropped with some context and Qwen3.5 picks one of six answers. Boxes where it disagrees
with Open Images go on a review sheet; the decisions go to data/yolo_bears/label_fixes.json.

Usage: uv run python scripts/archive/bears_label_check.py
Output: runs/bears_check/verdicts.csv, reports/bears_label_check.md, runs/bears_check/review_*.jpg
"""

from __future__ import annotations

import csv
import re
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR, LABELS_DIR, NAMES, SEEDS

OUT = RUNS_DIR / "bears_check"
SETS = ["test", "dev"] + [f"ft_real_n50_s{s}" for s in SEEDS]  # negatives have no boxes
QUESTION = (
    "What is inside this photo crop? Reply with one letter only.\n"
    "A) a giant panda (the black-and-white bear)\n"
    "B) a bear that is not a giant panda (brown bear, black bear, polar bear, ...)\n"
    "C) a red panda\n"
    "D) another animal (raccoon, wolverine, dog, ...)\n"
    "E) a toy, costume, statue, drawing or picture of an animal\n"
    "F) cannot tell"
)
ANSWER = {
    "A": "panda",
    "B": "bear",
    "C": "red panda",
    "D": "other animal",
    "E": "not real",
    "F": "unclear",
}
PAD = 0.2


def boxes(image_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in (LABELS_DIR / f"{image_path.stem}.txt").read_text().splitlines():
        c, cx, cy, w, h = line.split()
        rows.append((int(c), float(cx), float(cy), float(w), float(h)))
    return rows


def crop(image: Image.Image, cx: float, cy: float, w: float, h: float) -> Image.Image:
    W, H = image.size
    x0, x1 = (cx - w / 2 - PAD * w) * W, (cx + w / 2 + PAD * w) * W
    y0, y1 = (cy - h / 2 - PAD * h) * H, (cy + h / 2 + PAD * h) * H
    c = image.crop((max(0, x0), max(0, y0), min(W, x1), min(H, y1)))
    scale = 448 / max(c.size)
    return c.resize((max(1, round(c.width * scale)), max(1, round(c.height * scale))))


def parse(answer: str) -> str:
    m = re.search(r"\b([A-F])\b", answer.strip().upper())
    return ANSWER[m.group(1)] if m else "unparsed"


def review_sheet(rows: list[dict], path: Path, tile: int = 260, cols: int = 6) -> None:
    n = len(rows)
    sheet = Image.new("RGB", (cols * tile, ((n + cols - 1) // cols) * (tile + 34)), "white")
    d = ImageDraw.Draw(sheet)
    for k, r in enumerate(rows):
        im = Image.open(r["crop"]).convert("RGB")
        im.thumbnail((tile, tile))
        x, y = (k % cols) * tile, (k // cols) * (tile + 34)
        sheet.paste(im, (x, y))
        d.text((x + 4, y + tile + 2), f"#{k} OI: {r['oi']}  VLM: {r['vlm']}", fill="black")
        d.text((x + 4, y + tile + 16), f"{r['image_id']} box {r['box']}", fill=(90, 90, 90))
    sheet.save(path, quality=85)


def main() -> None:
    from agentic_synth.models.vlm import Vlm

    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    todo: dict[tuple[str, int], dict] = {}
    for s in SETS:
        for line in (BEARS_DIR / f"{s}.txt").read_text().split():
            p = Path(line)
            for k, (c, cx, cy, w, h) in enumerate(boxes(p)):
                key = (p.stem, k)
                if key in todo:
                    todo[key]["sets"] += f"+{s}"
                    continue
                todo[key] = {
                    "image_id": p.stem,
                    "box": k,
                    "sets": s,
                    "oi": NAMES[c],
                    "path": p,
                    "xywh": (cx, cy, w, h),
                }
    print(f"[check] {len(todo)} boxes", flush=True)

    vlm = Vlm()
    t0 = time.time()
    rows = []
    for i, r in enumerate(todo.values()):
        out = OUT / "crops" / f"{r['image_id']}_{r['box']}.jpg"
        if not out.exists():
            crop(Image.open(r["path"]).convert("RGB"), *r["xywh"]).save(out, quality=90)
        raw = vlm.ask(out, QUESTION, max_tokens=8)
        rows.append(
            {k: r[k] for k in ("image_id", "box", "sets", "oi")}
            | {"vlm": parse(raw), "raw": raw.strip()[:40], "crop": str(out)}
        )
        if i % 100 == 0:
            print(f"[check] {i}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    vlm.close()

    with (OUT / "verdicts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["vlm"] != r["oi"]]
    for k in range(0, len(bad), 48):
        review_sheet(bad[k : k + 48], OUT / f"review_{k // 48}.jpg")

    lines = [
        "# Bear/panda label check (Qwen3.5-9B on box crops)",
        "",
        f"{len(rows)} boxes, {time.time() - t0:.0f} s. Rows: Open Images label, "
        "columns: VLM answer.",
        "",
        "| OI \\ VLM | " + " | ".join(ANSWER.values()) + " | unparsed |",
        "|---" * (len(ANSWER) + 2) + "|",
    ]
    cnt = Counter((r["oi"], r["vlm"]) for r in rows)
    for oi in NAMES:
        cells = [str(cnt[(oi, v)]) for v in [*ANSWER.values(), "unparsed"]]
        lines.append(f"| {oi} | " + " | ".join(cells) + " |")
    by_set = Counter(r["sets"].split("+")[0] for r in bad)
    per_set = ", ".join(f"{k} {v}" for k, v in sorted(by_set.items()))
    share = 100 * len(bad) / len(rows)
    lines += ["", f"Disagreements: {len(bad)} ({share:.1f}%), by first set: {per_set}"]
    (REPORTS_DIR / "bears_label_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
