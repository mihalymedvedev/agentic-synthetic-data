"""Experiment B's detection metrics, per arm -> reports/val_metrics.md.

Reads runs/val_metrics/summary.json (scripts/val_metrics.py), or its copy in evidence/runs on a
clone, and the arms' training-set make-up from evidence/runs. For every arm, the mean (range)
over data seeds 0-2 of Ultralytics' P, R, mAP50 and mAP50-95, the same per class, and the
confusion matrix at conf 0.25 summed over the three data seeds.

Usage: uv run python scripts/val_report.py
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "evidence" / "runs"
if (REPO / "runs" / "val_metrics" / "summary.json").exists():
    SUMMARY = REPO / "runs" / "val_metrics" / "summary.json"
else:
    SUMMARY = EVIDENCE / "val_metrics" / "summary.json"
OUT = REPO / "reports" / "val_metrics.md"

START = 396  # generated bears and pandas, boxed, in every arm from the start set on
# (label, model pattern, run whose submitted sets are added, extra boxed, extra no-box)
ARMS = [
    ("real photos only", "bears/real50_s{k}", None, -START, 0),
    ("start: + 396 generated bears and pandas", "bears/real50_synth_s{k}", None, 0, 0),
    ("control: + 136 more generated bears and pandas", "bears/real50_pos_s{k}", None, 136, 0),
    ("+ 136 look-alikes chosen by hand", "bears/real50_neg_s{k}", None, 0, 136),
    ("+ Claude Code, run 1", "improve/final/a1_t0_d{k}", "improve/a1", 0, 0),
    ("+ Claude Code, run 2", "improve/final/a2_t0_d{k}", "improve/a2", 0, 0),
    ("+ Claude Code in rounds, run 1", "rounds/final/c1_d{k}", "rounds/c1", 0, 0),
    ("+ Claude Code in rounds, run 2", "rounds/final/c2_d{k}", "rounds/c2", 0, 0),
    ("+ Qwen3.5-9B, run 2 (sets trained again)", "improve/final/q2_t0_d{k}", "improve/q2", 0, 0),
    ("+ Qwen3.5-9B in rounds, run 1 (start model, seed 1)", "rounds/final/q1_d{k}", None, 0, 0),
    ("+ Qwen3.5-9B in rounds, run 2", "rounds/final/q2_d{k}", "rounds/q2", 0, 0),
    ("+ Qwen3.5-9B in rounds, run 3, check v2", "rounds/final/q3_d{k}", "rounds/q3", 0, 0),
    ("+ Qwen3.5-9B in rounds, run 4, check v2", "rounds/final/q4_d{k}", "rounds/q4", 0, 0),
    ("+ Qwen3.5-9B in rounds, run 5, check v2", "rounds/final/q5_d{k}", "rounds/q5", 0, 0),
    ("+ workflow mode, run 1, check v2", "rounds/final/w1_d{k}", "rounds/w1", 0, 0),
    ("+ workflow mode, run 2, check v2", "rounds/final/w2_d{k}", "rounds/w2", 0, 0),
    ("+ workflow mode, run 3, check v2", "rounds/final/w3_d{k}", "rounds/w3", 0, 0),
    ("+ workflow mode, run 4, check v2", "rounds/final/w4_d{k}", "rounds/w4", 0, 0),
]


def submitted(run: str) -> tuple[int, int]:
    """Boxed bears and pandas, and look-alikes with no box, in a run's submitted sets."""
    fin = json.loads((EVIDENCE / run / "final.json").read_text())
    pos = neg = 0
    for sid in fin.get("set_ids", []):
        spec = json.loads((EVIDENCE / run / sid / "spec.json").read_text())
        kept = json.loads((EVIDENCE / run / sid / "result.json").read_text()).get("n_kept", 0)
        if spec.get("subject") in ("bear", "panda"):
            pos += kept
        else:
            neg += kept
    return pos, neg


def fmt(v: list[float], scale: float = 100, digits: int = 1) -> str:
    v = [x * scale for x in v]
    return f"{st.mean(v):.{digits}f} ({min(v):.{digits}f} … {max(v):.{digits}f})"


def main() -> None:
    s = json.loads(SUMMARY.read_text())
    lines = [
        "# Experiment B: detection metrics",
        "",
        "Written by `scripts/val_report.py` from `val_metrics/summary.json` (in `runs/`, or its",
        "copy in `evidence/runs/`), written by `scripts/val_metrics.py`.",
        "",
        "- **P, R, mAP50, mAP50-95:** Ultralytics' validation on D_test (581 images: 138 bears,",
        "  153 pandas, 339 photos without either). P and R are its summary values, the mean over",
        "  bear and panda at the confidence that maximises F1. Each value is the mean over data",
        "  seeds 0–2, with the range, × 100.",
        "- **Training set:** every arm has the real photos of its data seed: 92–96 photos with a",
        "  bear or panda (50–64 boxes per class) and 200 photos with neither. The generated images",
        "  below come on top.",
        "- **Qwen3.5-9B, run 2:** its own model files were overwritten by a later run with the",
        "  same name, so its image sets were trained again at training seed 0 (README,",
        "  Limitations). Not here: Qwen's free-mode run 1, which submitted the start model.",
        "",
        "| arm | generated bears and pandas, boxed | generated look-alikes, no box | P | R"
        " | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, pat, run, extra_pos, extra_neg in ARMS:
        recs = [s[pat.format(k=k)] for k in range(3)]
        pos, neg = submitted(run) if run else (0, 0)
        boxed = START + extra_pos + pos
        nobox = extra_neg + neg
        lines.append(
            f"| {label} | {boxed} | {nobox} | {fmt([r['p'] for r in recs])}"
            f" | {fmt([r['r'] for r in recs])} | {fmt([r['map50'] for r in recs])}"
            f" | {fmt([r['map50_95'] for r in recs])} |"
        )
    lines += [
        "",
        "## Per class (mean over data seeds 0–2, × 100)",
        "",
        "| arm | bear P | bear R | bear mAP50-95 | panda P | panda R | panda mAP50-95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, pat, *_ in ARMS:
        recs = [s[pat.format(k=k)] for k in range(3)]

        def m(c: str, key: str, recs: list[dict] = recs) -> str:
            return f"{100 * st.mean(r['per_class'][c][key] for r in recs):.1f}"

        lines.append(
            f"| {label} | {m('bear', 'p')} | {m('bear', 'r')} | {m('bear', 'map50_95')}"
            f" | {m('panda', 'p')} | {m('panda', 'r')} | {m('panda', 'map50_95')} |"
        )
    lines += [
        "",
        "## Confusion at conf 0.25, summed over data seeds 0–2",
        "",
        "Counted from the detections `scripts/reinfer_test.py` stored, with Ultralytics' matching",
        "(one-to-one, IoU at least 0.45). Each data seed's D_test holds 138 bears and 153 pandas,",
        "so a row's true counts add up to 414 bears and 459 pandas. *Boxes on nothing*: boxes",
        "that match no bear or panda, on any image.",
        "",
        "| arm | bear → bear | bear → panda | bear missed | panda → panda | panda → bear"
        " | panda missed | boxes on nothing (as bear / as panda) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, pat, *_ in ARMS:
        tot = [[0] * 3 for _ in range(3)]
        for k in range(3):
            c = s[pat.format(k=k)]["confusion_at_0.25"]
            for i in range(3):
                for j in range(3):
                    tot[i][j] += c[i][j]
        # rows predicted (bear, panda, background), columns true (bear, panda, background)
        lines.append(
            f"| {label} | {tot[0][0]} | {tot[1][0]} | {tot[2][0]} | {tot[1][1]} | {tot[0][1]}"
            f" | {tot[2][1]} | {tot[0][2] + tot[1][2]} ({tot[0][2]} / {tot[1][2]}) |"
        )
    lines.append("")
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
