"""The final measurement: models on D_test (COCO val2017, 5000 images), once, outside the agent.

The agent's tools only reach D_dev; every choice (recipe, judge, share, the agent's rounds) was
made there. This evaluates the chosen models on D_test and logs per-class AP (det_ap, split
"test"); the baselines were measured on D_test when they were trained. A model that already has
D_test results is skipped. The database is opened only to write.

Usage: uv run python scripts/test_eval.py synth_n20_s0_a2bf57 synth_n20_s1_c5e1f9 ...
       uv run python scripts/test_eval.py <models> --split dev_neg5000   # D_dev + negatives
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agentic_synth import db
from agentic_synth.config import DB_PATH
from agentic_synth.data.splits import YOLO_DIR
from agentic_synth.detector import yolo
from agentic_synth.tools import train as tr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="+")
    p.add_argument(
        "--split",
        default="test",
        help="evaluation set data/yolo/<split>.yaml (diagnostics: dev_neg5000)",
    )
    args = p.parse_args()
    split = args.split
    for name in args.models:
        con = db.connect(DB_PATH)
        try:
            m = tr.model_row(con, name, roles=None)
            done = con.execute("SELECT count(*) FROM det_ap WHERE name = ? AND split = ?",
                               [name, split]).fetchone()[0]  # fmt: skip
        finally:
            con.close()
        if done:
            print(f"[{split}] {name}: done, skipped", flush=True)
            continue
        ap = yolo.evaluate(Path(m["weights"]), YOLO_DIR / f"{split}.yaml", f"{name}_{split}")
        con = db.connect(DB_PATH)
        try:
            run_id = db.new_run(con, "det_eval", {"model": name, "split": split})
            yolo.log_eval(con, run_id, name, split, ap)
        finally:
            con.close()
        s = yolo.summarise(ap)
        print(f"[{split}] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in s.items()), flush=True)


if __name__ == "__main__":
    main()
