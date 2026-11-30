"""The targeting test: ordinary images in the same number and mix as the Claude Code v3 images.

Claude Code (v3, on top of the static pool) added 82 judged images aimed at the pool model's
failures: parking meter 32 and stop sign 26 in free mode, fire hydrant 24 in layout mode without
a size. Its gain on D_dev + negatives came with fewer false alarms, and the planner suspected that
any varied images would do the same. This makes the control: the built-in template prompts (no
scene, no condition), the same modes, a new seed (the pool used seed 1).

  gen     generate 48 / 36 / 34 images into runs/gen/untargeted (then scripts/label_judge.py)
  subset  pick as many judged images per class as v3 has (seeded) into runs/gen/untargeted_82:
          a labels.json and judge.json with only those images; the image files stay where they are

Usage: uv run python scripts/archive/untargeted_pool.py gen | subset
"""

from __future__ import annotations

import argparse
import json
import random
import time

from agentic_synth import db
from agentic_synth.tools import generate as gen

OUT = gen.GEN_DIR / "untargeted"
SUBSET = gen.GEN_DIR / "untargeted_82"
SEED = 2
PLAN = (("parking meter", "free", 48), ("stop sign", "free", 36), ("fire hydrant", "layout", 34))
V3_PASSED = {"parking meter": 32, "stop sign": 26, "fire hydrant": 24}


def generate() -> None:
    reqs = [r for c, m, n in PLAN for r in gen.plan_requests(c, m, n, seed=SEED)]
    con = db.connect()
    run_id = db.new_run(con, "gen_untargeted", {"plan": PLAN, "seed": SEED})
    t0 = time.time()
    res = gen.generate_images(reqs, OUT, gen.MfluxBackend(), con, run_id)
    gen.contact_sheet(res[:: max(1, len(res) // 36)][:36], OUT / "contact_sheet.jpg", cols=6)
    print(f"[untargeted] {len(res)} images in {(time.time() - t0) / 60:.0f} min", flush=True)


def subset() -> None:
    labels = json.loads((OUT / "labels.json").read_text())
    judged = {j["image_id"]: j for j in json.loads((OUT / "judge.json").read_text())}
    chosen = []
    for cls, k in V3_PASSED.items():
        passed = {i for i, j in judged.items() if j["passed"]}
        ok = sorted(
            d["image_id"]
            for d in labels
            if d["class_name"] == cls and d["kept"] and d["image_id"] in passed
        )
        random.Random(0).shuffle(ok)
        chosen += ok[:k]
        print(
            f"[untargeted] {cls}: {len(ok)} passed, {min(k, len(ok))} taken (v3: {k})", flush=True
        )
    keep = set(chosen)
    SUBSET.mkdir(parents=True, exist_ok=True)
    (SUBSET / "labels.json").write_text(json.dumps([d for d in labels if d["image_id"] in keep]))
    (SUBSET / "judge.json").write_text(json.dumps([judged[i] for i in sorted(keep)]))
    print(f"[untargeted] {SUBSET}: {len(keep)} images", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=("gen", "subset"))
    {"gen": generate, "subset": subset}[p.parse_args().step]()


if __name__ == "__main__":
    main()
