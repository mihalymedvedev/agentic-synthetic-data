"""Generator speed on this Mac: seconds per image and peak memory, per model and image size.

Method: for each (model, size) the mflux CLI runs once with N + 1 seeds, so the model loads
once. The gaps between the output files' timestamps are the per-image times; the report gives
their median and minimum, and the load time is what comes before the first image.

Peak memory is the process's "peak memory footprint" from `/usr/bin/time -l`. On Apple Silicon
this includes the Metal (GPU) allocations in unified memory, unlike the plain RSS. Swap in use
after the run is recorded too: a run that swaps is slower and noisier.
"""

from __future__ import annotations

import argparse
import re
import shutil
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from agentic_synth import db
from agentic_synth.config import REPORTS_DIR, RUNS_DIR, GeneratorSpec, generators

PROMPTS = {
    "fire hydrant": "A photo of a red fire hydrant on a city sidewalk, overcast daylight, "
    "parked cars and shop fronts in the background, 35mm street photograph",
    "stop sign": "A photo of a red octagonal stop sign at a suburban intersection, late afternoon "
    "sun, trees and houses behind it, 35mm street photograph",
    "parking meter": "A photo of a coin parking meter on a downtown street, light rain, "
    "reflections on the wet pavement, 35mm street photograph",
}

_PEAK_RE = re.compile(r"^\s*(\d+)\s+peak memory footprint", re.MULTILINE)
_RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.MULTILINE)
_SWAP_RE = re.compile(r"used = ([\d.]+)M")

Runner = Callable[[list[str]], tuple[float, float | None]]


def parse_peak_gb(time_stderr: str) -> float | None:
    """Peak memory in GB from macOS `/usr/bin/time -l` output (footprint, else max RSS)."""
    m = _PEAK_RE.search(time_stderr) or _RSS_RE.search(time_stderr)
    return int(m.group(1)) / 1e9 if m else None


def parse_swap_gb(swapusage: str) -> float | None:
    """Swap in use (GB) from `sysctl vm.swapusage`."""
    m = _SWAP_RE.search(swapusage)
    return float(m.group(1)) / 1024 if m else None


def swap_used_gb() -> float | None:
    """macOS's swap in use; None where there is no `sysctl vm.swapusage`."""
    try:
        out = subprocess.run(
            ["sysctl", "vm.swapusage"], capture_output=True, text=True, check=False
        )
    except OSError:  # no sysctl at all: not a Mac
        return None
    return parse_swap_gb(out.stdout)


def machine_name() -> str:
    def sysctl(key: str) -> str:
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, check=False
        ).stdout.strip()

    mem = sysctl("hw.memsize")
    mem_gb = f", {int(mem) / 2**30:.0f} GB" if mem.isdigit() else ""
    return f"{sysctl('machdep.cpu.brand_string') or 'unknown'}{mem_gb}"


def build_cmd(
    spec: GeneratorSpec, prompt: str, size: int, seeds: list[int], out_dir: Path
) -> list[str]:
    return [
        spec.cli,
        *spec.model_arg(),
        "--prompt", prompt,
        "--width", str(size),
        "--height", str(size),
        "--steps", str(spec.steps),
        "--seed", *map(str, seeds),
        "--output", str(out_dir / "img.png"),  # mflux appends _seed_<n> for several seeds
    ]  # fmt: skip


def run_timed(cmd: list[str]) -> tuple[float, float | None]:
    """Run a command under `/usr/bin/time -l`; return (wall seconds, peak memory GB)."""
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-25:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd[:3])} ...\n{tail}")
    return elapsed, parse_peak_gb(proc.stderr)


def bench_one(
    spec: GeneratorSpec,
    size: int,
    n: int,
    prompt: str,
    out_root: Path,
    runner: Runner = run_timed,
) -> dict:
    out_dir = out_root / spec.name / str(size)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    start = time.time()
    _, peak = runner(build_cmd(spec, prompt, size, list(range(n + 1)), out_dir))
    stamps = sorted(p.stat().st_mtime for p in out_dir.glob("*.png"))
    if len(stamps) != n + 1:
        raise RuntimeError(f"expected {n + 1} images in {out_dir}, found {len(stamps)}")
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    per_image = statistics.median(gaps)
    return {
        "model": spec.name,
        "width": size,
        "height": size,
        "steps": spec.steps,
        "quantize": spec.quantize,
        "n_images": n,
        "load_s": max(stamps[0] - start - per_image, 0.0),
        "per_image_s": per_image,
        "per_image_min_s": min(gaps),
        "peak_mem_gb": peak,
        "swap_used_gb": swap_used_gb(),
    }


def to_markdown(rows: list[dict], machine: str) -> str:
    lines = [
        f"Machine: {machine}",
        "",
        "| Model | Size | Steps | Quant | s/image (median) | s/image (min) | Load (s) "
        "| Peak memory (GB) | Swap in use (GB) | Images/hour |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(v: float | None) -> str:
        return f"{v:.1f}" if v is not None else "n/a"

    for r in rows:
        lines.append(
            f"| {r['model']} | {r['width']}x{r['height']} | {r['steps']} | q{r['quantize']} "
            f"| {r['per_image_s']:.1f} | {fmt(r.get('per_image_min_s'))} | {r['load_s']:.0f} "
            f"| {fmt(r.get('peak_mem_gb'))} | {fmt(r.get('swap_used_gb'))} "
            f"| {3600 / r['per_image_s']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    gens = generators()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=["z-image-turbo"], choices=sorted(gens))
    p.add_argument("--sizes", nargs="+", type=int, default=[512, 768])
    p.add_argument("--n", type=int, default=3, help="extra images per timing run")
    p.add_argument("--prompt-class", default="fire hydrant", choices=sorted(PROMPTS))
    p.add_argument("--out", type=Path, default=REPORTS_DIR / "gen_speed.md")
    args = p.parse_args(argv)

    machine = machine_name()
    con = db.connect()
    run_id = db.new_run(con, "gen_bench", vars(args) | {"out": str(args.out)})
    rows = []
    for name in args.models:
        for size in args.sizes:
            print(f"[bench] {name} @ {size}px ...", flush=True)
            row = bench_one(
                gens[name], size, args.n, PROMPTS[args.prompt_class], RUNS_DIR / "bench_images"
            )
            row["machine"] = machine
            db.insert_gen_bench(con, run_id, row)
            rows.append(row)
            print(f"[bench]   {row['per_image_s']:.1f} s/image, peak {row['peak_mem_gb']} GB")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(rows, machine))
    print(to_markdown(rows, machine))
    print(f"[bench] run {run_id} -> {db.DB_PATH} and {args.out}")


if __name__ == "__main__":
    main()
