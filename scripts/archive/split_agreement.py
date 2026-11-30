"""Does D_dev with realistic negatives agree with D_test better than D_dev does?

For the same 12 synthetic-data models (N = 20, seed 0) and their baseline, the target-mean gain
in AP50-95 on four evaluation sets: D_dev (600 images, half with a target), D_dev + 2000 and
D_dev + 5000 negative train2017 images (scripts/dev_negatives.py), and D_test. Agreement with
D_test is the Spearman rank correlation of the gains over the models and the mean absolute
difference in points. A dev set that ranks models like D_test is one an agent can be trusted with.

Usage: uv run python scripts/archive/split_agreement.py
Output: reports/dev_negatives.md
"""

from __future__ import annotations

import duckdb

from agentic_synth.config import DB_PATH, REPORTS_DIR
from agentic_synth.data.splits import TARGETS

BASE = "baseline_r2_n20_s0"
MODELS = {  # tag -> model, as in scripts/archive/pr_report.py
    "static_32": "synth_n20_s0_cb9561", "static_48": "synth_n20_s0_a4e002",
    "static_57": "synth_n20_s0_ad19aa", "all_136": "synth_n20_s0_a2bf57",
    "mode_free": "synth_n20_s0_386098", "mode_layout": "synth_n20_s0_a597c4",
    "mode_insert": "synth_n20_s0_a272ae",
    "qwen_1": "synth_n20_s0_58291d", "qwen_2": "synth_n20_s0_2222da",
    "claude_round1": "synth_n20_s0_364b3e", "claude_round2": "synth_n20_s0_6e2668",
    "claude_final": "synth_n20_s0_e2a6ab",
}  # fmt: skip
SPLITS = ("dev", "dev_neg2000", "dev_neg5000", "test")
AP = """
SELECT class_name, ap50_95 FROM det_ap
WHERE name = $name AND split = $split
  AND run_id = (SELECT max(run_id) FROM det_ap WHERE name = $name AND split = $split)
"""


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb)


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    def mean(name: str, split: str) -> float | None:
        a = dict(con.execute(AP, {"name": name, "split": split}).fetchall())
        return sum(a[t] for t in TARGETS) / len(TARGETS) if a else None

    base = {s: mean(BASE, s) for s in SPLITS}
    gains = {
        tag: {s: (mean(m, s) - base[s]) if mean(m, s) is not None else None for s in SPLITS}
        for tag, m in MODELS.items()
    }
    lines = [
        "# D_dev with realistic negatives",
        "",
        "Target-mean AP50-95 gain over the baseline (N = 20, seed 0), in points. Baseline "
        "target mean: "
        + ", ".join(f"{s} {100 * base[s]:.1f}" for s in SPLITS if base[s] is not None)
        + ".",
        "",
        "| model | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for tag, g in gains.items():
        lines.append(
            f"| {tag} | "
            + " | ".join("-" if g[s] is None else f"{100 * g[s]:+.1f}" for s in SPLITS)
            + " |"
        )
    lines += [
        "",
        "Agreement with D_test over the models:",
        "",
        "| evaluation set | Spearman rank correlation | mean absolute difference (points) |",
        "|---|---|---|",
    ]
    test = [g["test"] for g in gains.values()]
    for s in SPLITS[:-1]:
        v = [g[s] for g in gains.values()]
        if None in v or None in test:
            continue
        mad = sum(abs(a - b) for a, b in zip(v, test, strict=True)) / len(v)
        lines.append(f"| {s} | {spearman(v, test):.2f} | {100 * mad:.1f} |")
    agents = [("qwen_1", "static_48"), ("qwen_2", "static_32"), ("claude_final", "static_57")]
    lines += [
        "",
        "Agent minus the static sample of the same size:",
        "",
        "| pair | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for a, b in agents:
        lines.append(
            f"| {a} - {b} | "
            + " | ".join(
                "-"
                if gains[a][s] is None or gains[b][s] is None
                else f"{100 * (gains[a][s] - gains[b][s]):+.1f}"
                for s in SPLITS
            )
            + " |"
        )
    (REPORTS_DIR / "dev_negatives.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
