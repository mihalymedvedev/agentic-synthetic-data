"""Experiment B's detection metrics, per arm -> reports/val_metrics.md.

Reads runs/val_metrics/summary.json (scripts/val_metrics.py), or its copy in evidence/runs on a
clone or in the folder ASD_RUNS_DIR names, and the arms' training-set make-up from evidence/runs.
For every arm, the mean (range) over data seeds 0-2 of Ultralytics' P, R, mAP50 and mAP50-95,
the same per class, and the confusion matrix at conf 0.25 summed over the three data seeds.

Usage: uv run python scripts/val_report.py
"""

from __future__ import annotations

import json
import statistics as st

from agentic_synth.config import EVIDENCE_DIR as EVIDENCE
from agentic_synth.config import REPORTS_DIR, arm_model, run_registry, stored_runs_dir

# runs/ on the machine that ran the experiments; the exported copy in evidence/ on a clone, or
# the folder ASD_RUNS_DIR names (make verify).
SUMMARY = stored_runs_dir("val_metrics/summary.json") / "val_metrics" / "summary.json"
OUT = REPORTS_DIR / "val_metrics.md"

REG = run_registry()  # configs/runs.toml: the agents' runs and the counts of generated images
START = REG.start_set  # generated bears and pandas, boxed, in every arm from the start set on
HAND = REG.by_hand


def arm(name: str) -> tuple[str, ...]:
    """A hand-made arm's models on data seeds 0 to 2 (config.arm_model)."""
    return tuple(arm_model(name, k) for k in range(3))


# (label, the models on data seeds 0, 1, 2, run whose submitted sets are added, extra boxed,
# extra no-box): the hand-made arms, then every agent run that is in the tables, on data seed
# 0 with a model it did not pick (configs/runs.toml: seed0).
ARMS = [
    ("real photos only", arm("real50"), None, -START, 0),
    (f"start: + {START} generated bears and pandas", arm("real50_synth"), None, 0, 0),
    (f"control: + {HAND} more generated bears and pandas", arm("real50_pos"), None, HAND, 0),
    (f"+ {HAND} look-alikes chosen by hand", arm("real50_neg"), None, 0, HAND),
    *(
        (
            f"+ {r.label}{f' ({r.note})' if r.note else ''}",
            tuple(r.model_on(k) for k in range(3)),
            r.path,
            0,
            0,
        )
        for r in REG.runs
        if r.scored
    ),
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
    return f"{st.mean(v):.{digits}f} ({min(v):.{digits}f} to {max(v):.{digits}f})"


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
        "  bear and panda at the confidence that maximizes F1. Each value is the mean over data",
        "  seeds 0 to 2, with the range, x 100.",
        "- **Data seed 0:** an agent run's model there is its submitted image sets trained again",
        "  at training seed 1 (a1 and a2: 0, as their submitted models are of seed 1), a model the",
        "  run did not pick. The control and the look-alikes chosen by hand are at training seed 1",
        "  there too; every other model is at training seed 0.",
        "- **Training set:** every arm has the real photos of its data seed: 92 to 96 photos with",
        "  a bear or panda (50 to 64 boxes per class) and 200 photos with neither. The generated",
        "  images below come on top.",
        "- **Qwen3.5-9B, run 2:** its own model files were overwritten by a later run with the",
        "  same name, so its image sets were trained again at training seed 0",
        "  ([docs/experiment_b.md](../docs/experiment_b.md#limitations-in-detail)). Not here:",
        "  Qwen's free-mode run 1, which submitted the start model.",
        "",
        "| arm | generated bears and pandas, boxed | generated look-alikes, no box | P | R"
        " | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, pat, run, extra_pos, extra_neg in ARMS:
        recs = [s[pat[k]] for k in range(3)]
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
        "## Per class (mean over data seeds 0 to 2, x 100)",
        "",
        "| arm | bear P | bear R | bear mAP50-95 | panda P | panda R | panda mAP50-95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, pat, *_ in ARMS:
        recs = [s[pat[k]] for k in range(3)]

        def m(c: str, key: str, recs: list[dict] = recs) -> str:
            return f"{100 * st.mean(r['per_class'][c][key] for r in recs):.1f}"

        lines.append(
            f"| {label} | {m('bear', 'p')} | {m('bear', 'r')} | {m('bear', 'map50_95')}"
            f" | {m('panda', 'p')} | {m('panda', 'r')} | {m('panda', 'map50_95')} |"
        )
    lines += [
        "",
        "## Confusion at conf 0.25, summed over data seeds 0 to 2",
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
            c = s[pat[k]]["confusion_at_0.25"]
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
