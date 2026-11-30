"""Which box should label a layout-mode image: the one we asked FLUX 3 for, or the one OWLv2 finds?

1. Real COCO train2017 images with one fire hydrant and a ground-truth (GT) box: how close do
   OWLv2 and the VLM (Qwen3.5-9B grounding) get to the GT? That is each labeller's own error.
2. The VLM captions each real image; the caption plus the GT box becomes a FLUX 3 Klein prompt,
   and FLUX 3 generates a "twin" with the hydrant requested in the same place.
3. On the twin, compare the requested box with the boxes OWLv2 and the VLM find. If both
   labellers agree with each other but not with the request, FLUX 3 missed the box, and the
   detected box is the better label.

Usage: uv run python scripts/archive/box_source_check.py --class "stop sign"
The fire hydrant run (day 0) lives in runs/box_source and reports/box_source.md; other classes in
runs/box_source/<class> and reports/box_source_<class>.md. A missing selection is drawn from
train2017 (exactly one instance of the class, 6 per size bucket, D_dev images excluded).
Resumable: generated twins are kept and skipped on the next run.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth.boxes import coco_to_xyxy, fit_size, grid_to_xyxy, iou, xyxy_to_grid
from agentic_synth.config import REPORTS_DIR, RUNS_DIR, generators
from agentic_synth.data.coco import COCO_DIR, download_images
from agentic_synth.data.splits import YOLO_DIR

COCO_IMG = COCO_DIR / "images" / "train2017"
BUCKETS = (("small (0.5-3%)", 0.005, 0.03), ("medium (3-10%)", 0.03, 0.10),
           ("large (>=10%)", 0.10, 1.01))  # fmt: skip
PER_BUCKET = 6
CAPTION_Q = (
    "Write one caption for this photo, to be used as a prompt for a text-to-image model. "
    "Two or three sentences: the setting, camera viewpoint, lighting, weather, and the main "
    "objects with their colors. Do not comment on image quality."
)


def object_question(label: str) -> str:
    return (
        f"Describe the {label} in this photo in one short sentence: color, shape and "
        "condition. Start with 'A'."
    )


def flux_prompt(caption: str, desc: str, grid: list[int], label: str = "fire hydrant") -> str:
    tag = "hydrant_1" if label == "fire hydrant" else f"{label.replace(' ', '_')}_1"
    tagged, n = re.subn(f"({re.escape(label)})", rf"\1 <{tag}>", caption, count=1, flags=re.I)
    if n == 0:
        tagged = f"{caption} A {label} <{tag}> is in the scene."
    element = [{"id": tag, "bbox": grid, "desc": desc}]
    return f"{tagged} Photograph. {json.dumps(element)}"


def select(label: str, seed: int = 0) -> list[dict]:
    """Train2017 images with exactly one non-crowd instance of `label`, PER_BUCKET per size."""
    coco = json.loads((COCO_DIR / "annotations" / "instances_train2017.json").read_text())
    cat = next(c["id"] for c in coco["categories"] if c["name"] == label)
    dev = {int(Path(p).stem) for p in (YOLO_DIR / "dev.txt").read_text().split()}
    per_image: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        if a["category_id"] == cat:
            per_image.setdefault(a["image_id"], []).append(a)
    images = {im["id"]: im for im in coco["images"]}
    rng = random.Random(f"{label}|{seed}")
    out = []
    for name, lo, hi in BUCKETS:
        cands = []
        for i, anns in sorted(per_image.items()):
            im = images[i]
            frac = anns[0]["bbox"][2] * anns[0]["bbox"][3] / (im["width"] * im["height"])
            if len(anns) == 1 and not anns[0]["iscrowd"] and i not in dev and lo <= frac < hi:
                cands.append(
                    {
                        "bucket": name,
                        "image_id": i,
                        "file_name": im["file_name"],
                        "width": im["width"],
                        "height": im["height"],
                        "bbox": anns[0]["bbox"],
                    }
                )
        out += rng.sample(cands, PER_BUCKET)
    return out


def generate_twin(prompt: str, width: int, height: int, path: Path) -> float:
    spec = generators()["flux3-klein"]
    cmd = [
        spec.cli, *spec.model_arg(), "--prompt", prompt,
        "--width", str(width), "--height", str(height),
        "--steps", str(spec.steps), "--seed", "0", "--output", str(path),
    ]  # fmt: skip
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return time.perf_counter() - t0


def score(a: list[float] | None, b: list[float] | None) -> float:
    return iou(a, b) if a is not None and b is not None else 0.0


def draw(path: Path, boxes: list[tuple[list[float] | None, str]], tile: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    s = tile / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)))
    d = ImageDraw.Draw(img)
    for box, color in boxes:
        if box is not None:
            d.rectangle([v * s for v in box], outline=color, width=3)
    canvas = Image.new("RGB", (tile, tile), (24, 24, 24))
    canvas.paste(img, ((tile - img.width) // 2, (tile - img.height) // 2))
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--class", dest="label", default="fire hydrant")
    args = p.parse_args()
    label = args.label
    hydrant = label == "fire hydrant"  # the day-0 run keeps its original paths
    out_dir = RUNS_DIR / "box_source" / ("" if hydrant else label.replace(" ", "_"))
    suffix = "" if hydrant else f"_{label.replace(' ', '_')}"
    sel_path = out_dir / "selection.json"
    if not sel_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        sel_path.write_text(json.dumps(select(label), indent=1))
    selection = json.loads(sel_path.read_text())
    download_images("train2017", [c["file_name"] for c in selection])  # COCO S3, ~150 KB each
    gen_dir = out_dir / "twins"
    gen_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in selection:
        gw, gh = fit_size(c["width"], c["height"])
        gt = coco_to_xyxy(c["bbox"])
        grid = xyxy_to_grid(gt, c["width"], c["height"])
        rows.append(
            {
                "image_id": c["image_id"],
                "bucket": c["bucket"],
                "real": COCO_IMG / c["file_name"],
                "w": c["width"],
                "h": c["height"],
                "gt": gt,
                "grid": grid,
                "twin": gen_dir / f"{c['image_id']}.png",
                "gw": gw,
                "gh": gh,
                "req": grid_to_xyxy(grid, gw, gh),
            }
        )

    # 1. VLM on the real images: grounding and captions
    from agentic_synth.models.vlm import Vlm

    vlm = Vlm()
    for r in rows:
        r["qwen_real"] = vlm.ground(r["real"], label, r["w"], r["h"])
        r["caption"] = vlm.ask(r["real"], CAPTION_Q, 160).replace("\n", " ")
        r["desc"] = vlm.ask(r["real"], object_question(label), 50).replace("\n", " ")
        r["prompt"] = flux_prompt(r["caption"], r["desc"], r["grid"], label)
    vlm.close()
    print("[vlm] captions and real-image grounding done", flush=True)

    # 2. FLUX 3 twins
    for r in rows:
        if not r["twin"].exists():
            secs = generate_twin(r["prompt"], r["gw"], r["gh"], r["twin"])
            print(f"[flux3] {r['image_id']} {r['gw']}x{r['gh']} in {secs:.0f} s", flush=True)

    # 3. OWLv2 on real images and twins
    from agentic_synth.models.owlv2 import Owlv2

    owl = Owlv2()
    for r in rows:
        r["owl_real"] = owl.best(r["real"], label)
        r["owl_twin"] = owl.best(r["twin"], label)
    owl.close()

    # 4. VLM grounding on the twins
    vlm = Vlm()
    for r in rows:
        r["qwen_twin"] = vlm.ground(r["twin"], label, r["gw"], r["gh"])
    vlm.close()

    for r in rows:
        r["iou_owl_real"] = score(r["owl_real"], r["gt"])
        r["iou_qwen_real"] = score(r["qwen_real"], r["gt"])
        r["iou_req_owl"] = score(r["req"], r["owl_twin"])
        r["iou_req_qwen"] = score(r["req"], r["qwen_twin"])
        r["iou_owl_qwen"] = score(r["owl_twin"], r["qwen_twin"])

    metrics = ["iou_owl_real", "iou_qwen_real", "iou_req_owl", "iou_req_qwen", "iou_owl_qwen"]
    with (out_dir / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "bucket", *metrics, "prompt"])
        for r in rows:
            w.writerow([r["image_id"], r["bucket"], *(f"{r[m]:.3f}" for m in metrics), r["prompt"]])

    # report
    buckets = sorted(
        {r["bucket"] for r in rows}, key=lambda b: ["small", "medium", "large"].index(b.split()[0])
    )
    head = (
        "| Size bucket (box / image area) | n | OWLv2 vs GT (real) | Qwen vs GT (real) "
        "| request vs OWLv2 (twin) | request vs Qwen (twin) | OWLv2 vs Qwen (twin) |\n"
        "|---|---|---|---|---|---|---|\n"
    )

    def cell(rs: list[dict], m: str) -> str:
        vals = [r[m] for r in rs]
        return f"{statistics.mean(vals):.2f} ({sum(v >= 0.7 for v in vals)}/{len(vals)} ≥ 0.7)"

    lines = [head]
    for b in [*buckets, "all"]:
        rs = rows if b == "all" else [r for r in rows if r["bucket"] == b]
        lines.append(f"| {b} | {len(rs)} | " + " | ".join(cell(rs, m) for m in metrics) + " |\n")
    per_image = [
        "\n| image | bucket | " + " | ".join(metrics) + " |\n",
        "|---|---|" + "---|" * len(metrics) + "\n",
    ]
    for r in rows:
        per_image.append(
            f"| {r['image_id']} | {r['bucket']} | "
            + " | ".join(f"{r[m]:.2f}" for m in metrics)
            + " |\n"
        )
    report = (
        "# Box source check: requested box vs. OWLv2 vs. Qwen3.5 grounding\n\n"
        f"{len(rows)} COCO train2017 images with one {label}; FLUX 3 Klein twins at seed 0. "
        "Mean IoU, and how many of the images reach IoU ≥ 0.7.\n\n"
        + "".join(lines)
        + "".join(per_image)
        + f"\nFigure: `reports/box_source{suffix}.jpg`. Green = GT (real) or requested box (twin), "
        "blue = OWLv2, orange = Qwen3.5.\n"
    )
    (REPORTS_DIR / f"box_source{suffix}.md").write_text(report)
    print(report)

    # contact sheet: real | twin pairs, three pairs per row
    tile, per_row = 240, 3
    n_rows = -(-len(rows) // per_row)
    sheet = Image.new("RGB", (tile * 2 * per_row, tile * n_rows), (255, 255, 255))
    green, blue, orange = (40, 220, 90), (60, 140, 255), (255, 150, 30)
    for i, r in enumerate(rows):
        x, y = (i % per_row) * tile * 2, (i // per_row) * tile
        sheet.paste(
            draw(
                r["real"], [(r["gt"], green), (r["owl_real"], blue), (r["qwen_real"], orange)], tile
            ),
            (x, y),
        )
        sheet.paste(
            draw(
                r["twin"],
                [(r["req"], green), (r["owl_twin"], blue), (r["qwen_twin"], orange)],
                tile,
            ),
            (x + tile, y),
        )
    sheet.save(REPORTS_DIR / f"box_source{suffix}.jpg", quality=85)


if __name__ == "__main__":
    main()
