"""generate_images: synthetic images of one target class, in three modes.

- free:   Z-Image-Turbo, text only. There is no box; pseudo-labelling finds the object later.
- layout: FLUX 3 Klein, the requested box goes into the prompt.
- insert: FLUX 3 Klein edit. A real COCO street photo without target classes is the reference,
          and the object is added at the requested box.

Frame shape and requested box copy a real D_real example of the class (aspect ratio, relative
size and position), with jitter. The requested box is a request, not a label: the label is the
box OWLv2 finds (day 3). Each image is saved as PNG with a JSON sidecar and logged to DuckDB.

Usage: uv run asd-generate --class "fire hydrant" --mode layout --n 6
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from agentic_synth import db
from agentic_synth.boxes import Box, fit_size, xyxy_to_grid
from agentic_synth.config import RUNS_DIR, generators
from agentic_synth.data.splits import TARGETS, YOLO_DIR
from agentic_synth.tools import prompts

MODES = ("free", "layout", "insert")
GENERATOR_FOR = {"free": "z-image-turbo", "layout": "flux3-klein", "insert": "flux3-klein"}
GEN_DIR = RUNS_DIR / "gen"
# Insert backgrounds: base images with street context, so a hydrant or a sign is plausible.
STREET_CLASSES = ("car", "motorcycle", "bus", "truck", "traffic light")
# BFL: boxes of about 40 x 25 px often fail to produce the element.
MIN_AREA_FRAC = 0.005
# size: box area as a share of the image, from COCO's small / medium / large limits (32^2 and
# 96^2 px) at COCO's 640 x 480. The generated images are 640 px on the long side too, so these
# are the same pixel sizes. Without size, a box keeps its prior's area, at least MIN_AREA_FRAC
# (about 39 x 39 px), so it is never small; on day 6 the detector missed 96 % of the small
# hydrants on D_dev, and no layout or insert request could make one.
# FLUX draws a small object about 1.6x larger (side, median of 16) than its box, so "small" asks
# for a quarter to half of COCO's small area: sides of about 11-22 px, drawn at about 18-35 px.
SIZES = {"small": (0.0004, 0.0016), "medium": (0.0033, 0.03), "large": (0.03, 0.25)}
MAX_SIDE_FRAC = 0.9


@dataclass(frozen=True)
class Prior:
    """One real instance: normalized xyxy box and the size of its image."""

    box: Box
    width: int
    height: int


@dataclass
class GenRequest:
    image_id: str
    mode: str
    class_name: str
    seed: int
    width: int
    height: int
    prompt: str  # the full prompt the model gets
    box: Box | None = None  # requested xyxy in output pixels (layout, insert)
    background: str | None = None  # reference photo (insert)

    @property
    def generator(self) -> str:
        return GENERATOR_FOR[self.mode]


# ---------------------------------------------------------------- priors and backgrounds


def class_names() -> list[str]:
    names = json.loads((YOLO_DIR / "base.yaml").read_text())["names"]
    return [names[str(i)] for i in range(len(names))]


def label_path(image_path: Path) -> Path:
    """YOLO convention: .../images/<split>/x.jpg -> .../labels/<split>/x.txt"""
    parts = list(image_path.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo(path: Path) -> list[tuple[int, Box]]:
    """[(class id, normalized xyxy)] from a YOLO label file."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            out.append((int(c), [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return out


def list_images(name: str) -> list[Path]:
    return [Path(p) for p in (YOLO_DIR / f"{name}.txt").read_text().split()]


def box_priors(class_name: str, n_shot: int, data_seed: int) -> list[Prior]:
    """Instances of the class in the few-shot set D_real (the replay images have none)."""
    cls = class_names().index(class_name)
    priors = []
    for img in list_images(f"ft_n{n_shot}_s{data_seed}"):
        boxes = [b for c, b in read_yolo(label_path(img)) if c == cls]
        if boxes:
            w, h = Image.open(img).size
            priors += [Prior(b, w, h) for b in boxes]
    return priors


def generic_priors(n: int = 500, seed: int = 0) -> list[Prior]:
    """Boxes for a class with no real example (N = 0): 1-50 % of a 3:2 frame (log-uniform),
    width/height 0.6-1.8, anywhere in the frame; a quarter of the frames are portrait."""
    rng = random.Random(f"generic|{seed}")
    priors = []
    for _ in range(n):
        width, height = (1024, 683) if rng.random() < 0.75 else (683, 1024)
        area = math.exp(rng.uniform(math.log(0.01), math.log(0.5)))
        aspect = rng.uniform(0.6, 1.8)  # w / h in px
        bw = min(math.sqrt(area * width * height * aspect), MAX_SIDE_FRAC * width) / width
        bh = min(bw * width / aspect, MAX_SIDE_FRAC * height) / height
        x0, y0 = rng.uniform(0, 1 - bw), rng.uniform(0, 1 - bh)
        priors.append(Prior([x0, y0, x0 + bw, y0 + bh], width, height))
    return priors


def street_backgrounds() -> list[Path]:
    names = class_names()
    street = {names.index(c) for c in STREET_CLASSES}
    return [
        p for p in list_images("base_train") if street & {c for c, _ in read_yolo(label_path(p))}
    ]


def place_box(
    prior: Prior, width: int, height: int, rng: random.Random, size: str | None = None
) -> Box:
    """A box in an image of `width` x `height` px, after `prior`: same relative area, pixel aspect
    ratio and centre, jittered (scale 0.8-1.25, centre +-5 %), at least MIN_AREA_FRAC. With a
    size, the area is drawn log-uniformly from that SIZES range instead (aspect and centre stay)."""
    x1, y1, x2, y2 = prior.box
    if size:
        lo, hi = SIZES[size]
        area = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    else:
        area = max((x2 - x1) * (y2 - y1) * rng.uniform(0.8, 1.25) ** 2, MIN_AREA_FRAC)
    aspect = (x2 - x1) * prior.width / max((y2 - y1) * prior.height, 1e-6)  # w / h in px
    bw = math.sqrt(area * width * height * aspect)
    bh = bw / aspect
    bw, bh = min(bw, MAX_SIDE_FRAC * width), min(bh, MAX_SIDE_FRAC * height)
    cx = ((x1 + x2) / 2 + rng.uniform(-0.05, 0.05)) * width
    cy = ((y1 + y2) / 2 + rng.uniform(-0.05, 0.05)) * height
    cx = min(max(cx, bw / 2), width - bw / 2)
    cy = min(max(cy, bh / 2), height - bh / 2)
    return [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]


# ---------------------------------------------------------------- planning


def slug(class_name: str) -> str:
    return class_name.replace(" ", "_")


def plan_requests(
    class_name: str,
    mode: str,
    n: int,
    seed: int = 0,
    scenes: list[str] | None = None,
    priors: list[Prior] | None = None,
    backgrounds: list[Path] | None = None,
    n_shot: int = 20,
    data_seed: int = 0,
    size: str | None = None,
) -> list[GenRequest]:
    """Deterministic: the same arguments give the same prompts, sizes, boxes and seeds.
    size (small / medium / large): the box area in layout and insert mode, words in free mode."""
    if class_name not in prompts.OBJECTS:
        raise ValueError(f"class_name must be one of {tuple(prompts.OBJECTS)}, got {class_name!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if size is not None and size not in SIZES:
        raise ValueError(f"size must be one of {tuple(SIZES)} or empty, got {size!r}")
    rng = random.Random(f"{class_name}|{mode}|{seed}" + (f"|{size}" if size else ""))
    priors = priors or box_priors(class_name, n_shot, data_seed)
    if mode == "insert":
        backgrounds = list(backgrounds or street_backgrounds())
        rng.shuffle(backgrounds)
    reqs = []
    for i in range(n):
        prior = rng.choice(priors)
        scene = scenes[i % len(scenes)] if scenes else None
        bg = None
        if mode == "insert":
            bg = backgrounds[i % len(backgrounds)]
            width, height = fit_size(*Image.open(bg).size)
        else:
            width, height = fit_size(prior.width, prior.height)
        box = None if mode == "free" else place_box(prior, width, height, rng, size)
        if mode == "free":
            prompt = prompts.free_prompt(class_name, rng, scene, size)
        elif mode == "layout":
            prompt = prompts.layout_prompt(class_name, xyxy_to_grid(box, width, height), rng, scene)
        else:
            prompt = prompts.insert_prompt(class_name, xyxy_to_grid(box, width, height), rng, scene)
        reqs.append(
            GenRequest(
                image_id=f"{slug(class_name)}_{mode}_s{seed}_{i:04d}",
                mode=mode,
                class_name=class_name,
                seed=seed * 10_000 + i,
                width=width,
                height=height,
                prompt=prompt,
                box=box,
                background=str(bg) if bg else None,
            )
        )
    return reqs


# ---------------------------------------------------------------- generation


class Backend(Protocol):
    def generate(self, req: GenRequest) -> Image.Image: ...

    def release(self) -> None: ...


class MfluxBackend:
    """Holds at most one mflux model; switching generator releases the previous one first."""

    def __init__(self) -> None:
        self._name: str | None = None
        self._model = None

    def _load(self, name: str) -> None:
        if self._name == name:
            return
        self.release()
        from mflux.models.common.config import ModelConfig

        spec = generators()[name]
        saved = spec.saved_dir.is_dir()
        kw = {
            "model_path": str(spec.saved_dir) if saved else None,
            "quantize": None if saved else spec.quantize,
        }
        if name == "z-image-turbo":
            from mflux.models.z_image.variants import ZImageTurbo

            self._model = ZImageTurbo(model_config=ModelConfig.z_image_turbo(), **kw)
        else:
            from mflux.models.flux3.variants import Flux3Klein, Flux3KleinEdit

            class Flux3Both(Flux3KleinEdit):  # one set of weights for text-to-image and edit
                text_to_image = Flux3Klein.generate_image

            self._model = Flux3Both(model_config=ModelConfig.flux3_image_klein(), **kw)
        self._name = name

    def generate(self, req: GenRequest) -> Image.Image:
        self._load(req.generator)
        steps = generators()[req.generator].steps
        common = {
            "seed": req.seed,
            "prompt": req.prompt,
            "num_inference_steps": steps,
            "width": req.width,
            "height": req.height,
        }
        if req.mode == "insert":
            out = self._model.generate_image(image_paths=[req.background], **common)
        elif req.mode == "layout":
            out = self._model.text_to_image(**common)
        else:
            out = self._model.generate_image(**common)
        return out.image

    def release(self) -> None:
        if self._model is None:
            return
        import mlx.core as mx

        self._model, self._name = None, None
        gc.collect()
        mx.clear_cache()


def generate_images(
    requests: list[GenRequest],
    out_dir: Path,
    backend: Backend,
    con=None,
    run_id: str | None = None,
) -> list[dict]:
    """Generate one model at a time; skip images already on disk. Returns one dict per image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for gen in sorted({r.generator for r in requests}):
        for r in (r for r in requests if r.generator == gen):
            png, meta = out_dir / f"{r.image_id}.png", out_dir / f"{r.image_id}.json"
            if png.exists() and meta.exists():
                row = json.loads(meta.read_text()) | {"resumed": True}
            else:
                t0 = time.perf_counter()
                backend.generate(r).convert("RGB").save(png)
                row = asdict(r) | {
                    "generator": gen,
                    "path": str(png),
                    "gen_s": round(time.perf_counter() - t0, 2),
                }
                meta.write_text(json.dumps(row, indent=1))
            if con is not None and run_id is not None:
                db.insert_gen_image(con, run_id, row)
            results.append(row)
        backend.release()
    return results


def contact_sheet(results: list[dict], path: Path, tile: int = 320, cols: int = 4) -> None:
    """Grid of the generated images with the requested box drawn in yellow."""
    rows = math.ceil(len(results) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    for k, r in enumerate(results):
        img = Image.open(r["path"]).convert("RGB")
        s = tile / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)))
        if r.get("box"):
            ImageDraw.Draw(img).rectangle([v * s for v in r["box"]], outline=(255, 210, 0), width=3)
        x, y = (k % cols) * tile, (k // cols) * tile
        sheet.paste(img, (x + (tile - img.width) // 2, y + (tile - img.height) // 2))
    sheet.save(path, quality=90)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--class", dest="class_name", default="fire hydrant", choices=TARGETS)
    p.add_argument("--mode", default="layout", choices=MODES)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-shot", type=int, default=20, help="D_real set for box priors")
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None, help="default runs/gen/<run id>")
    args = p.parse_args(argv)

    con = db.connect()
    run_id = db.new_run(con, "gen", vars(args) | {"out": str(args.out)})
    reqs = plan_requests(
        args.class_name, args.mode, args.n, args.seed, n_shot=args.n_shot, data_seed=args.data_seed
    )
    out = args.out or GEN_DIR / run_id
    t0 = time.perf_counter()
    results = generate_images(reqs, out, MfluxBackend(), con, run_id)
    contact_sheet(results, out / "contact_sheet.jpg")
    new = [r["gen_s"] for r in results if not r.get("resumed")]
    per = f", {sum(new) / len(new):.1f} s/image" if new else ""
    print(f"[gen] {len(results)} images in {time.perf_counter() - t0:.0f} s{per} -> {out}")


if __name__ == "__main__":
    main()
