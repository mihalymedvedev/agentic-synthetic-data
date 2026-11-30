"""Night 3: how noisy is one training, and does the agent beat the static pool when it builds on it?

Groups of models trained on the same images with different training seeds (or different random
samples of the pool), and the Claude Code planner's v3 run (started from the static pool, scored
on D_dev + 5000 negatives). For each model the target-mean AP50-95 gain over the real-only
baseline (N = 20, data seed 0) on D_dev, D_dev + 5000 negatives, D_test and D_test2; per group
the mean and the range. A difference between two groups is only worth reading if it is larger
than the ranges.

Usage: uv run python scripts/archive/noise_report.py
Output: reports/noise.md
"""

from __future__ import annotations

import json

import duckdb

from agentic_synth.config import DB_PATH, REPORTS_DIR
from agentic_synth.data.splits import TARGETS

BASE = "baseline_r2_n20_s0"
START = "synth_n20_s0_a2bf57"  # real + the 136 static images, train seed 0
SPLITS = ("dev", "dev_neg5000", "test", "test2")
GROUPS = {  # label -> (model names by tag, train seed 0 model)
    "static pool, 136 images (train seeds 0, 1, 2)": (["all_s0_t1", "all_s0_t2"], START),
    "Claude Code's 57 images (train seeds 0, 1, 2)": (["claude_final_t1", "claude_final_t2"],
                                                      "synth_n20_s0_e2a6ab"),
    "random 57 of the pool (train seeds 0, 1, 2)": (["static_57_t1", "static_57_t2"],
                                                    "synth_n20_s0_ad19aa"),
    "random 57 of the pool (samples 0, 1, 2)": (["static_57_s1", "static_57_s2"],
                                                "synth_n20_s0_ad19aa"),
    "pool + Claude Code's 57 (train seed 0)": (["pool_plus_claude"], None),
}  # fmt: skip
AP = """
SELECT class_name, ap50_95 FROM det_ap
WHERE name = $name AND split = $split
  AND run_id = (SELECT max(run_id) FROM det_ap WHERE name = $name AND split = $split)
"""


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    def mean(name: str, split: str) -> float | None:
        a = dict(con.execute(AP, {"name": name, "split": split}).fetchall())
        return sum(a[t] for t in TARGETS) / len(TARGETS) if all(t in a for t in TARGETS) else None

    base = {s: mean(BASE, s) for s in SPLITS}

    def gain(name: str, split: str) -> float | None:
        m = mean(name, split)
        return None if m is None or base[split] is None else 100 * (m - base[split])

    by_tag, v3 = {}, []
    rows = con.execute(
        "SELECT config->>'name', config FROM runs WHERE kind = 'det_synth' ORDER BY started_at"
    ).fetchall()
    for name, cfg in rows:
        cfg = json.loads(cfg) if isinstance(cfg, str) else cfg
        if cfg.get("tag"):
            by_tag[cfg["tag"]] = name
        if cfg.get("reference") == START:
            v3.append(name)

    def cell(v: float | None) -> str:
        return "-" if v is None else f"{v:+.1f}"

    lines = [
        "# Training noise, and the agent on top of the static pool",
        "",
        "Target-mean AP50-95 gain over the real-only baseline (N = 20, data seed 0), in "
        "points. dev_neg5000: D_dev + 5000 images without a target. Baseline target mean: "
        + ", ".join(f"{s} {100 * base[s]:.1f}" for s in SPLITS if base[s] is not None)
        + ".",
        "",
    ]
    summary = {}
    for label, (tags, first) in GROUPS.items():
        names = ([first] if first else []) + [by_tag[t] for t in tags if t in by_tag]
        lines += [
            f"## {label}",
            "",
            "| model | " + " | ".join(SPLITS) + " |",
            "|---|" + "---|" * len(SPLITS),
        ]
        for n in names:
            lines.append(f"| {n} | " + " | ".join(cell(gain(n, s)) for s in SPLITS) + " |")
        row = []
        for s in SPLITS:
            v = [g for g in (gain(n, s) for n in names) if g is not None]
            summary.setdefault(label, {})[s] = v
            row.append(f"{sum(v) / len(v):+.1f} ({min(v):+.1f} to {max(v):+.1f})" if v else "-")
        lines += [f"| mean (range) | {' | '.join(row)} |", ""]
    lines += [
        "## Claude Code on top of the static pool (v3)",
        "",
        "Scored by the planner on dev_neg5000 against the static-pool model; the other "
        "columns were measured afterwards.",
        "",
        "| model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for n in v3:
        lines.append(f"| {n} | " + " | ".join(cell(gain(n, s)) for s in SPLITS) + " |")
    if not v3:
        lines.append("| (no model) |" + " |" * len(SPLITS))
    (REPORTS_DIR / "noise.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
