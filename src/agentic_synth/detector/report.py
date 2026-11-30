"""Baseline report from DuckDB: AP50-95 per target class and N, mean and spread over seeds.

The database, runs/asd.duckdb, is local and not in git or in evidence/. Where it is missing or
has no such run, on a clone, the report is not written: reports/baseline.md stays as published.

Usage: uv run asd-report-baseline   (writes reports/baseline.md)
"""

from __future__ import annotations

import statistics
from pathlib import Path

from agentic_synth import db
from agentic_synth.config import DB_PATH, REPORTS_DIR
from agentic_synth.data.splits import TARGETS
from agentic_synth.detector.yolo import BASELINE_ROLE

OLD_ROLE = "baseline"  # the first baselines, Ultralytics "auto" (AdamW 1.2e-4)

QUERY = """
SELECT r.role, r.n_shot, r.seed, r.epochs, r.train_s, a.split, a.class_name, a.ap50_95
FROM det_runs r JOIN det_ap a USING (run_id)
WHERE r.role IN ('base', ?, ?)
"""
ORDER = {"base": 0, BASELINE_ROLE: 1, OLD_ROLE: 2}


def fmt(vals: list[float]) -> str:
    if not vals:
        return "–"
    mean = statistics.mean(vals) * 100
    if len(vals) == 1:
        return f"{mean:.1f}"
    return f"{mean:.1f} ± {statistics.stdev(vals) * 100:.1f}"


def table(rows: list[tuple], split: str) -> list[str]:
    out = [
        f"| Model ({split}) | seeds | "
        + " | ".join(TARGETS)
        + " | mean of targets | base classes |",
        "|---|---|" + "---|" * (len(TARGETS) + 2),
    ]
    keys = sorted(
        {(r[0], r[1]) for r in rows if r[5] == split}, key=lambda k: (ORDER[k[0]], k[1] or 0)
    )
    for role, n in keys:
        sel = [r for r in rows if r[0] == role and r[1] == n and r[5] == split]
        seeds = sorted({r[2] for r in sel if r[2] is not None})
        per_class = {t: [r[7] for r in sel if r[6] == t] for t in TARGETS}
        by_seed: dict = {}
        for r in sel:
            by_seed.setdefault(r[2], {})[r[6]] = r[7]
        target_means = [statistics.mean(d.get(t, 0.0) for t in TARGETS) for d in by_seed.values()]
        base_means = [
            statistics.mean(v for k, v in d.items() if k not in TARGETS)
            for d in by_seed.values()
            if any(k not in TARGETS for k in d)
        ]
        label = {
            "base": "base detector (no target images)",
            BASELINE_ROLE: f"baseline N = {n}",
            OLD_ROLE: f"old recipe (AdamW 1.2e-4), N = {n}",
        }[role]
        cells = " | ".join(fmt(per_class[t]) for t in TARGETS)
        out.append(
            f"| {label} | {len(seeds) or 1} | {cells} | {fmt(target_means)} | {fmt(base_means)} |"
        )
    return out


def main(path: Path = DB_PATH, out: Path = REPORTS_DIR / "baseline.md") -> None:
    rows = []
    if Path(path).exists():  # db.connect would make an empty database, and its folder
        rows = db.connect(path).execute(QUERY, [BASELINE_ROLE, OLD_ROLE]).fetchall()
    if not rows:
        raise SystemExit(
            f"[report] {path} has no base or baseline run: {out.name} was not written. The "
            "database is local; the published report was made on the machine that ran the "
            "trainings (asd-train-base, asd-baseline)."
        )
    lines = [
        "# Baseline: few-shot fine-tunes without synthetic data",
        "",
        "AP50-95 × 100, mean ± standard deviation over seeds. Recipe: AdamW 1e-3, no bias "
        "warmup, 1000 steps, mosaic off for the last ~100 steps. The old-recipe rows "
        "(Ultralytics auto, AdamW 1.2e-4) are kept for comparison.",
        "",
    ]
    for split in ("test", "dev"):
        lines += table(rows, split) + [""]
    text = "\n".join(lines)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
