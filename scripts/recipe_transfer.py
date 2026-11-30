"""Does the bear/panda agent's recipe carry over to Experiment A? (scripts/transfer_queue.sh)

The training supervisor (scripts/tune_run.py) found lr0 0.0008 with mosaic off for the last 500
of ~1000 steps on the bear/panda detector. Experiment A's recipe is lr0 0.001 with mosaic off
for the last 100 steps. This retrains the main result (20 real images per class + the 136 judged
pool images, data seeds 0-2, training seed 0) with the agent's recipe and compares it, paired by
data seed, with the same images under Experiment A's recipe.

Usage: uv run python scripts/recipe_transfer.py eval|report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import duckdb

from agentic_synth.config import DB_PATH, REPORTS_DIR
from agentic_synth.data.splits import TARGETS

SEEDS = (0, 1, 2)
DEFAULT = {0: "synth_n20_s0_a2bf57", 1: "all_s1", 2: "all_s2"}  # tags, or a name (day8_report)
SPLITS = (("dev", "D_dev"), ("test", "D_test"), ("test2", "D_test2"))
AP = """
SELECT class_name, ap50_95 FROM det_ap
WHERE name = $name AND split = $split
  AND run_id = (SELECT max(run_id) FROM det_ap WHERE name = $name AND split = $split)
"""


def names(con) -> dict[str, str]:
    out = {}
    sql = "SELECT config->>'name', config FROM runs WHERE kind = 'det_synth' ORDER BY started_at"
    for name, cfg in con.execute(sql).fetchall():
        cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
        if cfg.get("tag"):
            out[cfg["tag"]] = name
    return out


def models(con) -> dict[str, dict[int, str]]:
    n = names(con)
    return {
        "Experiment A's recipe": {s: n.get(t, t) for s, t in DEFAULT.items()},
        "the agent's recipe": {
            s: n[f"agentrecipe_s{s}"] for s in SEEDS if f"agentrecipe_s{s}" in n
        },
    }


def step_eval() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    todo = list(models(con)["the agent's recipe"].values())
    con.close()
    script = Path(__file__).with_name("test_eval.py")
    for split in ("test", "test2"):
        subprocess.run([sys.executable, str(script), *todo, "--split", split], check=True)


def agg(v: list[float], signed: bool = False) -> str:
    if not v:
        return "-"
    f = "{:+.1f}" if signed else "{:.1f}"
    m = f.format(sum(v) / len(v))
    return m if len(v) == 1 else f"{m} ({f.format(min(v))} … {f.format(max(v))})"


def step_report() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    arms = models(con)

    def ap(name: str, split: str) -> dict[str, float]:
        return {k: 100 * v for k, v in con.execute(AP, {"name": name, "split": split}).fetchall()}

    def scores(name: str, split: str) -> dict[str, float] | None:
        a = ap(name, split)
        if not a or any(c not in a for c in TARGETS):
            return None
        other = [v for k, v in a.items() if k not in TARGETS]
        return {
            "mean": sum(a[c] for c in TARGETS) / len(TARGETS),
            **{c: a[c] for c in TARGETS},
            "other": sum(other) / len(other) if other else float("nan"),
        }

    keys = (("mean", "targets"), *((c, c) for c in TARGETS), ("other", "77 other classes"))
    head = "| recipe | seeds | " + " | ".join(lab for _, lab in keys) + " |"
    sep = "|---|---|" + "---|" * len(keys)
    lines = [
        "# The agent's recipe on Experiment A",
        "",
        "The bear/panda training supervisor's recipe (lr0 0.0008, mosaic off for the last 500 "
        "steps) against Experiment A's (lr0 0.001, mosaic off for the last 100), on the main "
        "result: 20 real images per class + 2x replay + the 136 judged pool images, 1000 "
        "steps, training seed 0. AP50-95 x 100; mean (range) over data seeds 0, 1, 2. "
        '"77 other classes": the base detector\'s classes, which fine-tuning '
        "forgets.",
    ]
    for split, label in SPLITS:
        got = {
            arm: {s: sc for s, m in by.items() if (sc := scores(m, split))}
            for arm, by in arms.items()
        }
        lines += ["", f"## {label}", "", head, sep]
        for arm, by in got.items():
            lines.append(
                f"| {arm} | {len(by)} | "
                + " | ".join(agg([v[k] for v in by.values()]) for k, _ in keys)
                + " |"
            )
        a, b = got["Experiment A's recipe"], got["the agent's recipe"]
        both = [s for s in SEEDS if s in a and s in b]
        diff = " | ".join(agg([b[s][k] - a[s][k] for s in both], True) for k, _ in keys)
        lines += [
            "",
            "Paired change, same data seed:",
            "",
            head,
            sep,
            f"| agent's - A's | {len(both)} | {diff} |",
        ]
    con.close()
    out = REPORTS_DIR / "recipe_transfer.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["eval", "report"])
    {"eval": step_eval, "report": step_report}[p.parse_args().step]()


if __name__ == "__main__":
    main()
