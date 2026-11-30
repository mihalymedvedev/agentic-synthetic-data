"""Day-2 smoke test of generate_images: every class in every mode, a few images each.

One process, so each model loads once. Writes one contact sheet per mode (rows: classes) with
the requested box in yellow, and a timing table.

Usage: uv run python scripts/archive/gen_smoke.py --n 4
"""

from __future__ import annotations

import argparse
import statistics
import time

from PIL import Image

from agentic_synth import db
from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.data.splits import TARGETS
from agentic_synth.tools import generate as gen

OUT = RUNS_DIR / "gen" / "smoke"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    con = db.connect()
    run_id = db.new_run(con, "gen_smoke", vars(args))
    bgs = gen.street_backgrounds()
    reqs = [
        r
        for m in gen.MODES
        for c in TARGETS
        for r in gen.plan_requests(c, m, args.n, args.seed, backgrounds=bgs)
    ]
    t0 = time.perf_counter()
    rows = gen.generate_images(reqs, OUT, gen.MfluxBackend(), con, run_id)
    print(f"[smoke] {len(rows)} images in {time.perf_counter() - t0:.0f} s", flush=True)

    lines = ["| Mode | Generator | Images | s/image (median) |", "|---|---|---|---|"]
    for m in gen.MODES:
        mrows = [r for r in rows if r["mode"] == m]
        sheets = []
        for c in TARGETS:
            path = OUT / f"sheet_{m}_{gen.slug(c)}.jpg"
            gen.contact_sheet([r for r in mrows if r["class_name"] == c], path, cols=args.n)
            sheets.append(Image.open(path))
        full = Image.new("RGB", (sheets[0].width, sum(s.height for s in sheets)))
        for k, s in enumerate(sheets):
            full.paste(s, (0, k * s.height))
        full.save(REPORTS_DIR / f"gen_smoke_{m}.jpg", quality=88)
        secs = statistics.median(r["gen_s"] for r in mrows)
        lines.append(f"| {m} | {gen.GENERATOR_FOR[m]} | {len(mrows)} | {secs:.1f} |")
    table = "\n".join(lines) + "\n"
    (REPORTS_DIR / "gen_smoke.md").write_text(
        "Requested box in yellow; it is a request, not a label. Rows: "
        + ", ".join(TARGETS)
        + ".\n\n"
        + table
    )
    print(table)


if __name__ == "__main__":
    main()
