"""Day-0 probe: does FLUX 3 Klein put the object where the bounding box in the prompt says?

For each target box it generates a few images with the box in the prompt, finds the object with
OWLv2 and reports the IoU between the requested and the detected box. Images from a generator
without layout control (Z-Image-Turbo, from the speed benchmark) are scored against the same
boxes as a baseline.

Usage: uv run python scripts/archive/layout_probe.py [--seeds 0 1 2] [--baseline-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from agentic_synth.boxes import grid_to_xyxy, iou
from agentic_synth.config import RUNS_DIR, generators
from agentic_synth.models.owlv2 import Owlv2

LABEL = "fire hydrant"
SCENE = (
    "A photo of a city sidewalk on an overcast day, parked cars and shop fronts in the "
    "background, 35mm street photograph. A red fire hydrant <hydrant_1> stands on the pavement."
)
# [top, left, bottom, right] on FLUX 3's 0-1000 grid
TARGETS = {
    "small-bottom-left": [620, 60, 940, 300],
    "right-third": [300, 650, 900, 930],
}


def bbox_prompt(box: list[int]) -> str:
    elements = [
        {"id": "hydrant_1", "bbox": box, "desc": "A red cast-iron fire hydrant, photographed."}
    ]
    return f"{SCENE} {json.dumps(elements)}"


def generate(seeds: list[int], size: int, out_root: Path) -> dict[str, list[Path]]:
    spec = generators()["flux3-klein"]
    images = {}
    for name, box in TARGETS.items():
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            spec.cli, *spec.model_arg(),
            "--prompt", bbox_prompt(box),
            "--width", str(size), "--height", str(size),
            "--steps", str(spec.steps),
            "--seed", *map(str, seeds),
            "--output", str(out_dir / "img.png"),
        ]  # fmt: skip
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"[gen] {name}: {len(seeds)} images in {time.perf_counter() - t0:.0f} s")
        images[name] = sorted(out_dir.glob("*.png"))
    return images


def detect(paths: list[Path]) -> dict[Path, tuple[float, list[float]] | None]:
    """Best OWLv2 box per image as (score, xyxy), or None."""
    owl = Owlv2()
    found = {}
    for path in paths:
        hits = owl.detect(path, LABEL, threshold=0.2)
        found[path] = hits[0] if hits else None
    owl.close()
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--out", type=Path, default=RUNS_DIR / "layout_probe")
    p.add_argument(
        "--baseline-dir", type=Path, default=RUNS_DIR / "bench_images" / "z-image-turbo" / "512"
    )
    p.add_argument("--skip-gen", action="store_true", help="score images already in --out")
    args = p.parse_args()

    if args.skip_gen:
        flux = {name: sorted((args.out / name).glob("*.png")) for name in TARGETS}
    else:
        flux = generate(args.seeds, args.size, args.out)
    baseline = sorted(args.baseline_dir.glob("*.png"))
    found = detect([q for paths in flux.values() for q in paths] + baseline)

    def score(path: Path, box: list[int]) -> str:
        hit = found[path]
        if hit is None:
            return "not found"
        target = grid_to_xyxy(box, args.size, args.size)
        return f"IoU {iou(target, hit[1]):.2f} (det {hit[0]:.2f})"

    print("\n| Target box | Generator | Image | Result |\n|---|---|---|---|")
    for name, box in TARGETS.items():
        for path in flux[name]:
            print(f"| {name} | flux3-klein + bbox | {path.name} | {score(path, box)} |")
        for path in baseline:
            print(f"| {name} | z-image-turbo (no layout) | {path.name} | {score(path, box)} |")


if __name__ == "__main__":
    main()
