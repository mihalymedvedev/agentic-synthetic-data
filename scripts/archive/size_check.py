"""Day 6: can the generators draw a small target object, and do the labeller and judge keep it?

For each mode, n images with size="small" through the MCP tools (generate_images, pseudo_label,
judge_images, in-process), then per mode: how many were kept and passed, the requested and the
labelled box size, how many labels are COCO-small (under 32 x 32 px), and a sheet with the
requested box (blue) and the label (yellow).

Usage: uv run python scripts/archive/size_check.py [--class "fire hydrant"] [--n 8] [--size small]
Output: reports/size_check_<class>_<size>.md / .jpg
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth.config import REPORTS_DIR
from agentic_synth.mcp_server import build_server
from agentic_synth.tools.generate import MODES, slug

COCO_SMALL = 32**2


def side(box: list[float] | None) -> float:
    """sqrt of the box area in px: the side of a square of the same area."""
    return ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5 if box else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--class", dest="cls", default="fire hydrant")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--size", default="small")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    server = build_server(20, 0)

    def call(tool: str, a: dict) -> dict:
        return asyncio.run(server.call_tool(tool, a)).structured_content

    rows, folders = [], {}
    for mode in MODES:
        g = call(
            "generate_images",
            {
                "class_name": args.cls,
                "mode": mode,
                "n": args.n,
                "seed": args.seed,
                "size": args.size,
            },
        )
        call("pseudo_label", {"run_id": g["run_id"]})
        call("judge_images", {"run_id": g["run_id"]})
        folder = Path(g["folder"])
        folders[mode] = folder
        labels = {d["image_id"]: d for d in json.loads((folder / "labels.json").read_text())}
        judged = {j["image_id"]: j for j in json.loads((folder / "judge.json").read_text())}
        for im in g["images"]:
            d, j = labels[im["image_id"]], judged.get(im["image_id"])
            rows.append(
                {
                    "mode": mode,
                    "image_id": im["image_id"],
                    "path": im["path"],
                    "req": im["requested_box"],
                    "label": d["main"],
                    "kept": d["kept"],
                    "reason": d["reason"],
                    "passed": bool(j and j["passed"]),
                    "score": j["score"] if j else None,
                    "weakest": j["weakest"] if j else None,
                }
            )
        print(f"[size] {mode}: {g['run_id']}, {g['seconds_per_image']} s/image", flush=True)

    lines = [
        f"# Size check: {args.size} {args.cls}",
        "",
        f'{args.n} images per mode, size="{args.size}", seed {args.seed}. Sizes as the side '
        "of a square of the same area, in px of the 640 px image; COCO small is under 32.",
        "",
        "| mode | run | kept | passed | requested side (median) | labelled side "
        "(median) | labels under 32 px | why dropped |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        req = [side(r["req"]) for r in rs if r["req"]]
        lab = [side(r["label"]) for r in rs if r["kept"]]
        small = sum(s * s < COCO_SMALL for s in lab)
        why = {}
        for r in rs:
            if not r["kept"]:
                why[r["reason"]] = why.get(r["reason"], 0) + 1
        med = lambda v: f"{statistics.median(v):.0f}" if v else "-"  # noqa: E731
        lines.append(
            f"| {mode} | `{folders[mode].name}` | {sum(r['kept'] for r in rs)}/{len(rs)} "
            f"| {sum(r['passed'] for r in rs)}/{len(rs)} | {med(req)} | {med(lab)} "
            f"| {small}/{len(lab)} | {why or '-'} |"
        )
    fails = {}
    for r in rows:
        if r["kept"] and not r["passed"]:
            fails[r["weakest"]] = fails.get(r["weakest"], 0) + 1
    lines += [
        "",
        f"Judge failures by weakest check: {fails or '-'}",
        "",
        f"Sheet: `reports/size_check_{slug(args.cls)}_{args.size}.jpg` (blue: requested box, "
        "yellow: label; caption: kept / passed, judge score).",
    ]

    tile, cols = 320, len(MODES)
    per = max(len([r for r in rows if r["mode"] == m]) for m in MODES)
    sheet = Image.new("RGB", (cols * tile, per * (tile + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for c, mode in enumerate(MODES):
        for k, r in enumerate([r for r in rows if r["mode"] == mode]):
            img = Image.open(r["path"]).convert("RGB")
            s = tile / max(img.size)
            img = img.resize((round(img.width * s), round(img.height * s)))
            draw = ImageDraw.Draw(img)
            if r["req"]:
                draw.rectangle([v * s for v in r["req"]], outline=(60, 120, 255), width=2)
            if r["label"]:
                draw.rectangle([v * s for v in r["label"]], outline=(255, 210, 0), width=2)
            x, y = c * tile, k * (tile + 18)
            sheet.paste(img, (x, y))
            tag = ("kept" if r["kept"] else r["reason"]) + (", passed" if r["passed"] else "")
            score = f" {r['score']:.2f}" if r["score"] is not None else ""
            d.text((x + 3, y + tile + 3), f"{mode}: {tag}{score}", fill="black")
    stem = f"size_check_{slug(args.cls)}_{args.size}"
    sheet.save(REPORTS_DIR / f"{stem}.jpg", quality=85)
    (REPORTS_DIR / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
