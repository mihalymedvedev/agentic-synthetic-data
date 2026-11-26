"""Day 4 image pool: generated images for checking the judge against human labels.

27 images per class and mode (3 x 3 x 27 = 243) with the built-in prompt templates, as the agent
would get them, at seed 1 (the smoke test used seed 0). After this, scripts/label_judge.py labels
and judges the folder, and scripts/judge_review.py shows the kept images to a person.

Usage: uv run python scripts/judge_pool.py
"""

from __future__ import annotations

import time

from agentic_synth import db
from agentic_synth.data.splits import TARGETS
from agentic_synth.tools import generate as gen

OUT = gen.GEN_DIR / "judge_pool"
PER_CELL = 27
SEED = 1


def main() -> None:
    reqs = [r for c in TARGETS for m in gen.MODES
            for r in gen.plan_requests(c, m, PER_CELL, seed=SEED)]  # fmt: skip
    con = db.connect()
    run_id = db.new_run(con, "gen_judge_pool", {"per_cell": PER_CELL, "seed": SEED})
    t0 = time.time()
    res = gen.generate_images(reqs, OUT, gen.MfluxBackend(), con, run_id)
    gen.contact_sheet(res[:: max(1, len(res) // 36)][:36], OUT / "contact_sheet.jpg", cols=6)
    print(f"[pool] {len(res)} images in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
