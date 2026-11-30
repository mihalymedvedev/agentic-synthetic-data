"""Tiles of the step-by-step figure (docs/how_it_works.md): one run, a1 (Opus 5.5), from its logs.

docs/how_it_works.md lays the tiles out in a table and explains each one in text, so no tile
carries any text. The boxes: red is the detector's bear, orange its panda, green the box OWLv2
drew on a generated image, which became that image's training label.

1. find the mistakes: two look-alike photos of D_dev that the start model (start0) boxes, and a
   giant panda it misses;
2. generate images: a raccoon and a skunk that the agent generated with no box (image set g01),
   and a giant panda (set g03);
3. check them: the panda, kept with OWLv2's box as its label; a Tasmanian devil, kept with no box;
   a red panda, dropped because OWLv2 saw a bear or giant panda in it. That was check v1, which
   a1 and the other seven early runs used. Check v2, which the seven later runs used and the
   code has now, keeps it (scripts/check_eval.py);
4. retrain: the photos of step 1 under the agent's first retrained model (t01, at the start
   model's training seed): no box on the look-alikes, and the panda found.

The script checks that each image still shows what its step says, and prints what the figure's
captions quote: the detector's scores, the agent's captions and the check's reasons. The three
photos are credited in reports/ATTRIBUTION.md.

Usage: uv run python scripts/agent_loop_figure.py   -> reports/figures/loop/*.jpg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from agentic_synth.config import REPORTS_DIR
from agentic_synth.data.bears import NAMES
from agentic_synth.improve import analysis
from agentic_synth.improve.jobs import IMPROVE_DIR
from agentic_synth.tools.generate import label_path, read_yolo

OUT = REPORTS_DIR / "figures" / "loop"
TW, TH = 600, 400  # tile pixels; the docs show them 240 px wide
LW = 6  # box line width, tile pixels
COLOUR = {"bear": "#e03131", "panda": "#f08c00", "owl": "#2b8a3e"}
ARM, START, RETRAINED = "a1", "start0", "t01"
# Steps 1 and 4: (tile name, D_dev photo by Open Images ID, the start model's mistake on it)
PHOTOS = [
    ("raccoon", "48f817aa9d64b0b8", "false alarm"),
    ("skunk", "7e8cce5c8452258a", "false alarm"),
    ("panda", "7d819a9b9a563e7b", "missed"),
]
# Step 2: (tile name, generated image, a word its caption must contain)
GENERATED = [("raccoon", "g01_012", "raccoon"), ("skunk", "g01_015", "skunk"),
             ("panda", "g03_000", "giant panda")]  # fmt: skip
# Step 3: (tile name, generated image, what the check did, a word its caption must contain)
CHECKED = [
    ("panda_kept", "g03_000", "kept", "giant panda"),
    ("devil_kept", "g01_022", "kept", "tasmanian devil"),
    ("red_panda_dropped", "g01_001", "OWLv2 sees a bear or giant panda", "red panda"),
]


def job_dir(job: str) -> Path:
    return IMPROVE_DIR / ("reference" if job.startswith("start") else ARM) / job


def preds(job: str) -> dict[str, dict]:
    """A model's D_dev predictions, by Open Images photo ID."""
    rows = json.loads((job_dir(job) / "preds_dev.json").read_text())
    return {Path(p["image"]).stem: p for p in rows}


def tile(path: str | Path, boxes: list[tuple[list[float], str]], name: str) -> None:
    """The image cut to the tile's shape around its centre, resized, with its boxes (0-1 of the
    original image, colour) drawn on it -> OUT/<name>.jpg"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h > TW / TH:
        cw = round(h * TW / TH)
        box = (round((w - cw) / 2), 0, round((w - cw) / 2) + cw, h)
    else:
        ch = round(w * TH / TW)
        box = (0, round((h - ch) / 2), w, round((h - ch) / 2) + ch)
    im = im.crop(box).resize((TW, TH), Image.LANCZOS)
    sx, sy = TW / (box[2] - box[0]), TH / (box[3] - box[1])
    draw = ImageDraw.Draw(im)
    for b, colour in boxes:
        x0, x1 = ((v * w - box[0]) * sx for v in (b[0], b[2]))
        y0, y1 = ((v * h - box[1]) * sy for v in (b[1], b[3]))
        half = LW / 2  # keep the whole line inside the tile
        draw.rectangle(
            (max(half, x0), max(half, y0), min(TW - half, x1), min(TH - half, y1)),
            outline=colour,
            width=LW,
        )
    im.save(OUT / f"{name}.jpg", quality=85, optimize=True, progressive=True)


def generated(image: str) -> tuple[dict, Path, bool, str | None]:
    """A generated image: its job's spec, its file, kept by the check, and why it was dropped."""
    d = job_dir(image.split("_")[0])
    spec = json.loads((d / "spec.json").read_text())
    kept = {Path(x).stem: Path(x) for x in (d / "kept.txt").read_text().split()}
    dropped = json.loads((d / "result.json").read_text())["dropped_images"]
    why = {Path(p).stem: reason for p, reason in dropped}
    return spec, kept.get(image, d / "raw" / f"{image}.png"), image in kept, why.get(image)


def caption(spec: dict, image: str) -> str:
    """The caption the agent wrote for the image: its prompt."""
    return spec["scenes"][int(image.split("_")[-1]) % len(spec["scenes"])]


def check_v2(image: str) -> tuple[bool, dict[str, float]]:
    """Whether check v2 keeps a generated look-alike, and OWLv2's best score for the queries the
    figure quotes, from scripts/check_eval.py's scores."""
    sys.path.insert(0, str(Path(__file__).parent))
    import check_eval as ce

    st = ce.Study()
    row = next(r for r in st.rows if Path(r["path"]).stem == image and f"/{ARM}/" in r["path"])
    queries = ("bear", "giant panda", row["subject"], ce.named_animal(row))
    best = {q: max(b[st.vocab[q]] for b in row["scores"]) for q in queries}
    return ce.outcome(st, "v2", "named", row) == "kept", best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    before, after = preds(START), preds(RETRAINED)

    def detector_boxes(p: dict) -> list[tuple[list[float], str]]:
        return [(b, COLOUR[NAMES[c]]) for c, _, b in p["dets"]]

    def scores(p: dict) -> str:
        return ", ".join(f"{NAMES[c]} {s:.2f}" for c, s, _ in p["dets"]) or "no box"

    for name, pid, mistake in PHOTOS:
        p, q = before[pid], after[pid]
        if mistake == "false alarm":  # start0 boxes a photo with no bear or panda; t01 does not
            assert not p["gt"] and p["dets"] and not q["dets"], pid
        else:  # start0 draws no box on a real panda; t01 finds it, and boxes nothing else
            assert p["gt"] and not p["dets"], pid
            assert all(m["as"] != "missed" for m in analysis.match(q)), pid
            assert len(q["dets"]) == len(p["gt"]), pid
        tile(p["image"], detector_boxes(p), f"1_{name}")
        tile(q["image"], detector_boxes(q), f"4_{name}")
        print(f"1_{name}, 4_{name}: {pid}; {START}: {scores(p)}; {RETRAINED}: {scores(q)}")

    for name, image, word in GENERATED:
        spec, path, kept, _ = generated(image)
        assert kept and word in caption(spec, image).lower(), image
        tile(path, [], f"2_{name}")
        print(f"2_{name}: {image}, subject {spec['subject']!r}: {caption(spec, image)!r}")

    for name, image, outcome, word in CHECKED:
        spec, path, kept, why = generated(image)
        assert word in caption(spec, image).lower(), image
        labels = read_yolo(label_path(path)) if kept else []
        if outcome == "kept":
            assert kept and bool(labels) == (spec["subject"] in NAMES), image
        else:
            v2, best = check_v2(image)
            assert not kept and why == outcome and v2, image
            print(f"  {image}: OWLv2's best box scores {best}; check v2 keeps it")
        tile(path, [(b, COLOUR["owl"]) for _, b in labels], f"3_{name}")
        print(
            f"3_{name}: {image}, subject {spec['subject']!r}, {outcome}; "
            f"OWLv2 boxes: {len(labels)}; {caption(spec, image)!r}"
        )

    files = sorted(OUT.glob("*.jpg"))
    print(f"{len(files)} tiles in {OUT}, {sum(f.stat().st_size for f in files) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
