"""Experiment B at matched recall: false alarms when every model finds as many bears and pandas.

At the fixed threshold 0.25, a model that fires more often both finds more bears and pandas and
raises more false alarms, so its false-alarm rate is not comparable with the control's. This
reads the curves from scripts/reinfer_test.py and, on each data seed, moves every model's
threshold to the highest one at which it finds at least as many bears and pandas as the control
does at 0.25. The false alarms there are compared.

It also measures how much a second training seed alone moves each candidate metric, on the 8
pairs of models trained on the same data at training seeds 0 and 1.

Reads runs/reinfer/curves.json and the stored results (or their copies in evidence/runs on a
clone); writes reports/matched_recall.md.
Usage: uv run python scripts/matched_recall.py
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# runs/ on the machine that ran the experiments; the exported copy in evidence/ on a clone.
RUNS = (
    REPO / "runs"
    if (REPO / "runs" / "reinfer" / "curves.json").exists()
    else REPO / "evidence" / "runs"
)
OUT = REPO / "reports" / "matched_recall.md"

# (row label, added images, model name pattern with {k} for the data seed)
ARMS = [
    ("real photos only: 50 per class + 200 look-alike photos", "–", "bears/real50_s{k}"),
    ("start: 50 real photos per class + 396 generated", "–", "bears/real50_synth_s{k}"),
    ("+ 136 more generated bears and pandas (control)", "136", "bears/real50_pos_s{k}"),
    ("+ 136 look-alike animals, chosen by hand", "136", "bears/real50_neg_s{k}"),
    ("Claude Code, run 1 (a1)", "98", "improve/final/a1_t0_d{k}"),
    ("Claude Code, run 2 (a2)", "114", "improve/final/a2_t0_d{k}"),
    ("Claude Code in rounds, run 1 (c1)", "76", "rounds/final/c1_d{k}"),
    ("Claude Code in rounds, run 2 (c2)", "19", "rounds/final/c2_d{k}"),
    ("Qwen3.5-9B, run 2 (q2)", "148", "improve/final/q2_t0_d{k}"),  # trained again, see OVERWRITTEN
    ("Qwen3.5-9B in rounds, run 2 (q2)", "14", "rounds/final/q2_d{k}"),
    ("Qwen3.5-9B in rounds, run 3, check v2 (q3)", "25", "rounds/final/q3_d{k}"),
    ("Qwen3.5-9B in rounds, run 4, check v2 (q4)", "30", "rounds/final/q4_d{k}"),
    ("Qwen3.5-9B in rounds, run 5, check v2 (q5)", "30", "rounds/final/q5_d{k}"),
    ("workflow mode, run 1, check v2 (w1)", "59", "rounds/final/w1_d{k}"),
    ("workflow mode, run 2, check v2 (w2)", "30", "rounds/final/w2_d{k}"),
    ("workflow mode, run 3, check v2 (w3)", "55", "rounds/final/w3_d{k}"),
    ("workflow mode, run 4, check v2 (w4)", "60", "rounds/final/w4_d{k}"),
]
CONTROL = "bears/real50_pos_s{k}"
# Same data, training seed 1 against training seed 0.
PAIRS = [
    # improve/reference/start1's model file holds rounds/reference/start1's model: the rounds
    # run, with the same run name, trained the same list at the same seed into it
    ("rounds/reference/start1", "rounds/reference/start0"),
    ("tune/reference/ref1", "tune/reference/ref0"),
    *[
        (f"improve/final/{a}_d{k}", f"improve/final/{a}_t0_d{k}")
        for a in ("a1", "a2")
        for k in range(3)
    ],
]

# The free-mode Qwen runs (q1, q2) and the rounds-mode Qwen runs used the same run names, so the
# rounds runs overwrote these model files: their curves in curves.json are of other models. q2's
# image sets were trained again at training seed 0 (improve/final/q2_t0_d*, `improve_run.py
# seed0 q2`); its row uses those models, and the report quotes its own models' stored scores.
OVERWRITTEN = ("improve/final/q1_d", "improve/final/q2_d")


def stored_test(name: str) -> dict:
    exp, sub, run = name.split("/")
    t = json.loads((RUNS / exp / sub / run / "result.json").read_text())["test"]
    return {"fa": t["fa"], "missed": t["missed"]}


def stored_ap(name: str) -> float | None:
    if name.startswith("bears/"):
        f = RUNS / "bears" / f"bears_{name.removeprefix('bears/')}.json"
        t = json.loads(f.read_text())["test"]
        return 100 * (t["bear"] + t["panda"]) / 2
    exp, sub, run = name.split("/")
    t = json.loads((RUNS / exp / sub / run / "result.json").read_text()).get("test") or {}
    return t.get("mean")  # already AP50-95 x 100


def at(curve: list[dict], t: float) -> dict:
    return next(p for p in curve if abs(p["t"] - t) < 1e-9)


def matched(curve: list[dict], recall: float) -> dict | None:
    """The point with the highest threshold that still reaches the recall."""
    ok = [p for p in curve if 100 - p["missed"] >= recall - 1e-9]
    return max(ok, key=lambda p: p["t"]) if ok else None


def fmt(v: list[float], digits: int = 1) -> str:
    if not v:
        return "–"
    m = st.mean(v)
    return f"{m:.{digits}f} ({min(v):.{digits}f} … {max(v):.{digits}f})"


def main() -> None:
    curves = json.loads((RUNS / "reinfer" / "curves.json").read_text())
    for rec in curves.values():  # evidence/ stores each curve as three arrays, rounded
        if "curve" not in rec:
            rec["curve"] = [
                {"t": t, "fa": f, "missed": m}
                for t, f, m in zip(rec["t"], rec["fa"], rec["missed"], strict=True)
            ]
        # the same rounding either way, so a clone gets the same report
        rec["curve"] = [
            {"t": round(p["t"], 3), "fa": round(p["fa"], 2), "missed": round(p["missed"], 2)}
            for p in rec["curve"]
        ]
    checks = {n: c["check_at_0.25"] for n, c in curves.items()
              if c["check_at_0.25"] and not n.startswith(OVERWRITTEN)}  # fmt: skip
    ok = sum(all(abs(a - b) <= 0.2 for a, b in ch.values()) for ch in checks.values())
    off = {n: ch for n, ch in checks.items() if any(abs(a - b) > 0.2 for a, b in ch.values())}
    target = {k: 100 - at(curves[CONTROL.format(k=k)]["curve"], 0.25)["missed"] for k in range(3)}

    rows, ctrl_fa = [], {}
    for label, added, pat in ARMS:
        fa25, rec25, fam, ap, ts = [], [], [], [], []
        for k in range(3):
            c = curves[pat.format(k=k)]["curve"]
            p = at(c, 0.25)
            fa25.append(p["fa"])
            rec25.append(100 - p["missed"])
            m = matched(c, target[k])
            fam.append(m["fa"] if m else float("nan"))
            ts.append(m["t"] if m else float("nan"))
            a = stored_ap(pat.format(k=k))
            if a is not None:
                ap.append(a)
        if pat == CONTROL:
            ctrl_fa = dict(enumerate(fam))
        rows.append((label, added, ap, fa25, rec25, fam, ts, pat))
    own = [f"improve/final/q2_d{k}" for k in range(3)]  # q2's own models, stored scores
    own_ap = fmt([a for a in map(stored_ap, own) if a is not None])
    own_fa = fmt([stored_test(n)["fa"] for n in own])
    own_rec = fmt([100 - stored_test(n)["missed"] for n in own])

    lines = [
        "# Experiment B at matched recall",
        "",
        "Written by `scripts/matched_recall.py` from `reinfer/curves.json` (in `runs/`, or its",
        "copy in `evidence/runs/`), written by `scripts/reinfer_test.py`: every model on D_test",
        "again, at conf 0.01.",
        "",
        f"**Check:** counted at threshold 0.25, {ok} of {len(checks)} models give the same false",
        "alarms and misses as their stored results"
        + (": " + "; ".join(f"{n} differs ({ch})" for n, ch in off.items()) if off else "")
        + ". Not checked: the free-mode Qwen runs' own models, whose files the rounds-mode Qwen"
        " runs overwrote (they used the same run names). Qwen run 2's row is its image sets"
        " trained again at training seed 0 (`improve/final/q2_t0_d*`). Its own models' stored"
        f" scores: AP {own_ap}, false alarms at 0.25 {own_fa}, recall at 0.25 {own_rec}.",
        "",
        "**Matched recall:** on each data seed, every model's threshold is moved to the highest",
        "one at which it finds at least as many bears and pandas as the control does at 0.25",
        "(the control's recall on data seeds 0, 1, 2: "
        + ", ".join(f"{target[k]:.1f}%" for k in range(3))
        + "). False alarms: the share of D_test's 339 images without a bear or panda that get",
        "any detection. Mean over data seeds 0–2, with the range.",
        "",
        "| training data | added images | AP | false alarms at 0.25 | recall at 0.25"
        " | false alarms at the control's recall | fewer than the control on |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, added, ap, fa25, rec25, fam, _ts, pat in rows:
        wins = sum(1 for k, v in enumerate(fam) if v < ctrl_fa.get(k, float("inf")))
        win = "–" if pat == CONTROL or not fam else f"{wins} of 3 seeds"
        lines.append(
            f"| {label} | {added} | {fmt(ap)} | {fmt(fa25)} | {fmt(rec25)} | {fmt(fam)} | {win} |"
        )

    lines += [
        "",
        "## How much a training seed alone moves each metric",
        "",
        "Eight pairs of models trained on the same data at training seeds 0 and 1. The smaller the",
        "difference, the better a metric separates image sets that differ by a few points.",
        "",
        "| metric | mean absolute difference | largest | pairs |",
        "|---|---|---|---|",
    ]
    for metric in ("AP", "false alarms at 0.25", "false alarms at the control's recall"):
        diffs = []
        for a, b in PAIRS:
            if a not in curves or b not in curves:
                continue
            k = int(a[-1]) if a[-1].isdigit() and "_d" in a else 0
            ca, cb = curves[a]["curve"], curves[b]["curve"]
            if metric == "AP":
                va, vb = stored_ap(a), stored_ap(b)
                if va is None or vb is None:
                    continue
            elif metric == "false alarms at 0.25":
                va, vb = at(ca, 0.25)["fa"], at(cb, 0.25)["fa"]
            else:
                ma, mb = matched(ca, target[k]), matched(cb, target[k])
                if not ma or not mb:
                    continue
                va, vb = ma["fa"], mb["fa"]
            diffs.append(abs(va - vb))
        if diffs:
            lines.append(f"| {metric} | {st.mean(diffs):.1f} | {max(diffs):.1f} | {len(diffs)} |")
    lines += [
        "",
        "Not included: Qwen q1, free and in rounds, which submitted the start model at training",
        "seed 1, so they have no image set of their own.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
