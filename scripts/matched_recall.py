"""Experiment B at matched recall: false alarms when every model finds as many bears and pandas.

At the fixed threshold 0.25, a model that fires more often both finds more bears and pandas and
raises more false alarms, so its false-alarm rate is not comparable with the control's. This
reads the curves from scripts/reinfer_test.py and, on each data seed, moves every model's
threshold to the highest one at which it finds at least as many bears and pandas as the control
does at 0.25 (improve/analysis.py: at_recall), the control at the model's own training seed
(control_for). The false alarms there are compared.

It also weights each model's false alarms at 0.25 by the mix of look-alike kinds in the pool
the training sets' photos without a bear or panda are sampled from (at_mix). D_test has about
as many photos of each of the seven kinds, on purpose; that pool is mostly dogs and cats. The
kinds' counts are the build's (data/yolo_bears/manifest.json), a model's false alarms by kind
its stored ones.

And it measures how much a second training seed alone moves each candidate metric, on the 8
pairs of models trained on the same data at training seeds 0 and 1.

Reads runs/reinfer/curves.json and the stored results (or their copies in evidence/runs on a
clone, or the folder ASD_RUNS_DIR names), and the sets' manifest; writes
reports/matched_recall.md.
Usage: uv run python scripts/matched_recall.py
"""

from __future__ import annotations

import json
import re
import statistics as st

from agentic_synth.config import REPORTS_DIR, arm_model, run_registry, stored_runs_dir
from agentic_synth.data.bears import BEARS_DIR, NEG_TRAIN, SEEDS
from agentic_synth.improve.analysis import at_recall, at_threshold

# runs/ on the machine that ran the experiments; the exported copy in evidence/ on a clone, or
# the folder ASD_RUNS_DIR names (make verify).
RUNS = stored_runs_dir("reinfer/curves.json")
OUT = REPORTS_DIR / "matched_recall.md"

REG = run_registry()  # configs/runs.toml: the agents' runs and the counts of generated images
START, HAND = REG.start_set, REG.by_hand


def arm(name: str) -> tuple[str, ...]:
    """A hand-made arm's models on data seeds 0 to 2 (config.arm_model)."""
    return tuple(arm_model(name, k) for k in SEEDS)


# (row label, added images, the models on data seeds 0, 1, 2): the hand-made arms, then every
# agent run whose submitted sets added images, on data seed 0 with a model it did not pick
# (configs/runs.toml: seed0). Qwen's free run 2 is there with its sets trained again, see
# OVERWRITTEN.
ARMS = [
    ("real photos only: 50 per class + 200 look-alike photos", "-", arm("real50")),
    (f"start: 50 real photos per class + {START} generated", "-", arm("real50_synth")),
    (f"+ {HAND} more generated bears and pandas (control)", str(HAND), arm("real50_pos")),
    (f"+ {HAND} look-alike animals, chosen by hand", str(HAND), arm("real50_neg")),
    *(
        (f"{r.label} ({r.arm})", str(r.images), tuple(r.model_on(k) for k in SEEDS))
        for r in REG.runs
        if r.scored and r.images
    ),
]
CONTROL = arm("real50_pos")


def control_for(pat: tuple[str, ...]) -> tuple[str, ...]:
    """The control a row is compared with: on data seed 0, the control's model at the training
    seed of the row's model there (`_t<k>` in its name, else 0); on data seeds 1 and 2 every
    model is at training seed 0, as the control is."""
    m = re.search(r"_t(\d+)(?:_d0)?$", pat[0])
    ts = int(m.group(1)) if m else 0
    return ("bears/real50_pos_s0" + (f"_t{ts}" if ts else ""), *CONTROL[1:])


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


def stored_kinds(name: str) -> dict[str, list[int]] | None:
    """A model's false alarms at 0.25 on D_test by what the photo shows, {kind: [photos that
    got a box, photos]}, the kinds in lower case; None if they were not stored. The hand-made
    arms have them in bears/lookalike.json (bears_run.py lookalike), the others in their
    stored result (improve/analysis.py: summary)."""
    if name.startswith("bears/"):
        la = json.loads((RUNS / "bears" / "lookalike.json").read_text())
        fired = la["fired"].get("bears_" + name.removeprefix("bears/"))
        if fired is None:
            return None
        return {k.lower(): [fired.get(k, 0), n] for k, n in la["images"].items()}
    exp, sub, run = name.split("/")
    test = json.loads((RUNS / exp / sub / run / "result.json").read_text()).get("test") or {}
    return test.get("fa_by_kind")


def at_mix(kinds: dict[str, list[int]], mix: dict[str, float]) -> float:
    """False alarms, in percent, on photos mixed as `mix` says ({kind: its share, summing to
    1}): each kind's own rate (stored_kinds), weighted by the kind's share. A kind that `mix`
    does not have is left out."""
    return 100 * sum(share * kinds[k][0] / kinds[k][1] for k, share in mix.items())


def pool_section(rows: list[tuple], control: tuple) -> tuple[list[str], dict[str, float]]:
    """The report's section on the training pool's mix of look-alike kinds, and that mix
    ({kind: its share of the pool}). rows: the main table's (label, models by data seed, false
    alarms at 0.25 on each data seed). The kinds' counts are the build's, from the sets'
    manifest (data/bears.py: by_kind)."""
    manifest = json.loads((BEARS_DIR / "manifest.json").read_text())
    pool = {k.lower(): n for k, n in manifest["pool_neg_by_kind"].items()}
    by_set = {
        name: {k.lower(): n for k, n in kinds.items()}
        for name, kinds in manifest["negatives_by_kind"].items()
    }
    test, n_pool, n_test = by_set["test"], sum(pool.values()), sum(by_set["test"].values())
    mix = {k: n / n_pool for k, n in pool.items()}
    per: dict[tuple, list[float]] = {}

    def mixed(pat: tuple[str, ...]) -> list[float]:
        """The models' false alarms at the pool's mix, on data seeds 0 to 2."""
        if pat not in per:
            per[pat] = []
            for k in SEEDS:
                kinds = stored_kinds(pat[k])
                if kinds is None or {kind: of for kind, (_, of) in kinds.items()} != test:
                    raise SystemExit(
                        f"[matched] {pat[k]} has no stored false alarms by kind, or they "
                        f"are not counted on D_test as {BEARS_DIR / 'manifest.json'} has it"
                    )
                per[pat].append(at_mix(kinds, mix))
        return per[pat]

    weighted = [(label, pat, fa25, mixed(pat)) for label, pat, fa25 in rows]
    other = n_test - sum(test[k] for k in pool)
    a, b = sorted(pool, key=lambda k: -pool[k])[:2]  # the two kinds with the most weight
    lines = [
        "",
        "## At the training pool's mix of look-alikes",
        "",
        "D_test has about as many photos of each look-alike kind, on purpose: its photos without"
        " a bear or panda were taken from the seven kinds in turn, so the rare kinds count as"
        f" much as the common ones. A training set's {NEG_TRAIN} such photos were not. They are"
        " a random sample of the pool: the Open Images train photos that show one of the seven"
        " kinds and no bear or panda, less those D_test and D_dev took. So a training set has"
        " the kinds as often as Open Images does.",
        "",
        "| kind | photos in the pool | share of the pool | photos in a training set, on data"
        f" seeds 0, 1, 2 | photos in D_test | share of D_test's {n_test} |",
        "|---|---|---|---|---|---|",
    ]
    for k in pool:
        train = ", ".join(str(by_set[f"neg_s{s}"].get(k, 0)) for s in SEEDS)
        lines.append(
            f"| {k} | {pool[k]} | {100 * mix[k]:.2f}% | {train} | {test[k]} | "
            f"{100 * test[k] / n_test:.1f}% |"
        )
    lines += [
        f"| all seven | {n_pool} | 100% | "
        + ", ".join(str(sum(by_set[f"neg_s{s}"].values())) for s in SEEDS)
        + f" | {n_test - other} | {100 * (n_test - other) / n_test:.1f}% |",
        "",
        f"The other {other} of D_test's {n_test} photos show none of the seven: Open Images had"
        " labelled an animal in them bear or panda, and the label check removed that box. The"
        " pool has no such photo.",
        "",
        "**False alarms at the pool's mix:** each kind's false alarms at 0.25 on D_test,"
        " weighted by the kind's share of the pool. It estimates the false alarms on photos"
        " mixed as the pool is. Mean over data seeds 0 to 2, with the range.",
        f"- The {other} photos of no kind are left out.",
        "- It is at the fixed threshold 0.25, not at the control's recall: the false alarms by"
        " kind were stored at 0.25 only. The table above has each model's recall at 0.25.",
        f"- It rests on few photos. The two most common kinds, {a} and {b}, have"
        f" {100 * (mix[a] + mix[b]):.0f}% of the weight, and D_test has {test[a]} and {test[b]}"
        f" photos of them: one {a} photo is {100 * mix[a] / test[a]:.1f} points of the"
        f" estimate, one {b} photo {100 * mix[b] / test[b]:.1f}.",
        "",
        "| training data | false alarms at 0.25, D_test's mix | false alarms at 0.25, the pool's"
        " mix | fewer than the control on |",
        "|---|---|---|---|",
    ]
    for label, pat, fa25, per_seed in weighted:
        ctrl = mixed(control_for(pat))
        wins = sum(1 for k, v in enumerate(per_seed) if v < ctrl[k])
        win = "-" if pat == control else f"{wins} of 3 seeds"
        lines.append(f"| {label} | {fmt(fa25)} | {fmt(per_seed)} | {win} |")
    return lines, mix


def fmt(v: list[float], digits: int = 1) -> str:
    if not v:
        return "-"
    m = st.mean(v)
    return f"{m:.{digits}f} ({min(v):.{digits}f} to {max(v):.{digits}f})"


def load_curves() -> dict:
    """reinfer/curves.json: per model, false alarms and misses at every threshold."""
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
    return curves


# The metrics of the training-seed table, in its order.
SEED_METRICS = (
    "AP",
    "false alarms at 0.25",
    "false alarms at 0.25, the pool's mix",
    "false alarms at the control's recall",
)


def seed_diffs(
    metric: str,
    curves: dict,
    target: dict[int, float] | None = None,
    mix: dict[str, float] | None = None,
) -> list[float]:
    """How much a training seed alone moves a metric: its absolute difference between training
    seeds 1 and 0 on each pair of PAIRS, the same data in both. A pair that lacks the metric is
    left out. target: the control's recall per data seed, for the false alarms at the control's
    recall; mix: the pool's mix of kinds, for the false alarms at that mix. scripts/
    uncertainty_report.py takes the first two metrics from here, which need neither."""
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
            va, vb = at_threshold(ca, 0.25)["fa"], at_threshold(cb, 0.25)["fa"]
        elif metric.endswith("the pool's mix"):
            ka, kb = stored_kinds(a), stored_kinds(b)
            if not ka or not kb:
                continue
            va, vb = at_mix(ka, mix), at_mix(kb, mix)
        else:
            ma, mb = at_recall(ca, target[k]), at_recall(cb, target[k])
            if not ma or not mb:
                continue
            va, vb = ma["fa"], mb["fa"]
        diffs.append(abs(va - vb))
    return diffs


def main() -> None:
    curves = load_curves()
    checks = {
        n: c["check_at_0.25"]
        for n, c in curves.items()
        if c["check_at_0.25"] and not n.startswith(OVERWRITTEN)
    }
    ok = sum(all(abs(a - b) <= 0.2 for a, b in ch.values()) for ch in checks.values())
    off = {n: ch for n, ch in checks.items() if any(abs(a - b) > 0.2 for a, b in ch.values())}
    targets: dict[tuple, dict[int, float]] = {}  # a control: its recall at 0.25, by data seed
    ctrl_fa: dict[tuple, dict[int, float]] = {}  # a control: its false alarms there

    def target_of(ctrl: tuple[str, ...]) -> dict[int, float]:
        if ctrl not in targets:
            c = {k: curves[ctrl[k]]["curve"] for k in range(3)}
            targets[ctrl] = {k: 100 - at_threshold(c[k], 0.25)["missed"] for k in range(3)}
            ms = {k: at_recall(c[k], targets[ctrl][k]) for k in range(3)}
            ctrl_fa[ctrl] = {k: m["fa"] for k, m in ms.items() if m}
        return targets[ctrl]

    target = target_of(CONTROL)
    t0 = control_for(("",))  # the control at training seed 0 on every data seed
    target0 = target_of(t0)
    rows = []
    for label, added, pat in ARMS:
        fa25, rec25, fam, ap, ts = [], [], [], [], []
        target = target_of(control_for(pat))
        for k in range(3):
            c = curves[pat[k]]["curve"]
            p = at_threshold(c, 0.25)
            fa25.append(p["fa"])
            rec25.append(100 - p["missed"])
            m = at_recall(c, target[k])
            fam.append(m["fa"] if m else float("nan"))
            ts.append(m["t"] if m else float("nan"))
            a = stored_ap(pat[k])
            if a is not None:
                ap.append(a)
        rows.append((label, added, ap, fa25, rec25, fam, ts, pat))
    target = target_of(CONTROL)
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
        "any detection. Mean over data seeds 0 to 2, with the range. On data seed 0 an agent",
        "run's model is its submitted image sets trained again at training seed 1 (a1 and a2: 0),",
        "a model the run did not pick, and the look-alikes chosen by hand are at training seed 1",
        "too; the other models are at training seed 0 throughout. Each model is matched to the",
        "control at its own training seed. The control's row is at training seed 1 on data seed",
        "0. At training seed 0 the control finds"
        f" {target0[0]:.1f}% of the bears and pandas there at 0.25, with {ctrl_fa[t0][0]:.1f}%",
        "false alarms at that recall, and the rows at training seed 0 are matched to it.",
        "",
        "| training data | added images | AP | false alarms at 0.25 | recall at 0.25"
        " | false alarms at the control's recall | fewer than the control on |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, added, ap, fa25, rec25, fam, _ts, pat in rows:
        cf = ctrl_fa[control_for(pat)]
        wins = sum(1 for k, v in enumerate(fam) if v < cf.get(k, float("inf")))
        win = "-" if pat == CONTROL or not fam else f"{wins} of 3 seeds"
        lines.append(
            f"| {label} | {added} | {fmt(ap)} | {fmt(fa25)} | {fmt(rec25)} | {fmt(fam)} | {win} |"
        )

    section, mix = pool_section(
        [(label, pat, fa25) for label, _, _, fa25, *_, pat in rows], CONTROL
    )
    lines += section
    lines += [
        "",
        "## How much a training seed alone moves each metric",
        "",
        "Eight pairs of models trained on the same data at training seeds 0 and 1. The smaller the",
        "difference, the better a metric separates image sets that differ by a few points. The",
        "false alarms at the control's recall are at the recall of the control at training seed 0.",
        "",
        "| metric | mean absolute difference | largest | pairs |",
        "|---|---|---|---|",
    ]
    for metric in SEED_METRICS:
        diffs = seed_diffs(metric, curves, target0, mix)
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
