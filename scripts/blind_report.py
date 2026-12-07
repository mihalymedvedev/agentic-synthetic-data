"""Workflow mode's later runs (Experiment B): blind discovery, stop rule v2, the blind runs on
the server's photo tool with image check v3, and the open loop. Writes reports/blind.md from
stored results only. No model is read, so `make verify` rebuilds the report from evidence/.

The runs are the ones configs/runs.toml keeps apart from the first reports' runs: its blind
runs (b1 ... b13) and its runs with listed = false (w5 ... w9, o1 ... o3). The open-loop runs
(mode "open") are workflow mode with one round and no look at the model's results; the others
are workflow-mode runs (improve/workflow.py). All are scored like the other rounds runs
(rounds_run.py final <arm>). Workflow runs w1 ... w4 of reports/rounds.md are in the tables for
comparison.

The report has:
  the groups        kinds named or blind, stop rule v1 or v2, check v3, the open loop: runs
                    that met the success rule and the rule with a minimum effect, false alarms
                    and AP on D_test
  every run         its D_test result against the control and against the control's mean, and
                    both rules' verdicts (improve/analysis.py: success; the success rule is the
                    other reports', the rule with a minimum effect the one fixed for b11 on)
  the names         what the blind runs' look step called each false-alarm photo of D_dev, next
                    to the kind Open Images gives the photo
  boxed look-alikes the bear and panda sets whose captions name another animal, and how many of
                    those images the image check kept, with a bear or panda box
  each run's rounds D_dev and D_val round by round, with the stop rule's verdict

Usage: uv run python scripts/blind_report.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import improve_run as ir  # noqa: E402
import rounds_run as rr  # noqa: E402
import uncertainty_report as ur  # noqa: E402

from agentic_synth.config import REPORTS_DIR, AgentRun, run_registry  # noqa: E402
from agentic_synth.data.bears import NAMES  # noqa: E402
from agentic_synth.improve import analysis, rules  # noqa: E402
from agentic_synth.improve.jobs import Arm  # noqa: E402
from agentic_synth.improve.rules import BEST_AP, PATIENCE, STOP_AP, STOP_FA  # noqa: E402
from agentic_synth.improve.workflow import OPEN_IMAGES, ROUNDS  # noqa: E402

ROOT = rr.ROOT
REG = run_registry()
FIRST = tuple(r for r in REG.runs if r.mode == "workflow")  # w1 ... w4, in reports/rounds.md
LATER = (*REG.unlisted, *REG.blind)  # w5 ... w9, o1 ... o3, b1 ... b13: this report's runs
OPEN = "open loop"
GROUPS = (  # the groups' names (group_of), in the tables' order
    "kinds named, stop rule v1",
    "kinds named, stop rule v2",
    "blind, stop rule v1",
    "blind, stop rule v2",
    "blind by the server, check v3, stop rule v2",
    OPEN,
)

# A name agrees with a kind if it has one of the kind's words as whole words (a plural too).
# The lists were written after the first blind run's names had been read.
WORDS = {
    "teddy bear": ("teddy bear", "teddy", "stuffed bear", "toy bear", "plush bear",
                   "stuffed animal"),
    "red panda": ("red panda",),
    "raccoon": ("raccoon", "racoon"),
    "skunk": ("skunk",),
    "cattle": ("cattle", "cow", "bull", "calf", "ox", "heifer", "steer"),
    "dog": ("dog", "puppy"),
    "cat": ("cat", "kitten"),
}  # fmt: skip
NO_ANIMAL = ("metal cage", "metal bars", "leaves", "tree trunk", "soccer ball", "human hand")
# Names for a photo of another kind, where Claude, the coding assistant that wrote this report,
# looked at the photo with the detector's box (workflow/r<k>/look/, not published: dataset
# photos). No person checked them. (kind, name) -> what the box holds.
BY_EYE = {
    ("raccoon", "ring-tailed lemur"): "ring-tailed lemurs, on three photos",
    ("raccoon", "civet cat"): "a civet",
    ("skunk", "black and white ruffed lemur"): "a black and white ruffed lemur",
    ("skunk", "black and white lemur"): "the same photo",
    ("dog", "wolf"): "an animal that looks like a wolf",
    ("cattle", "water buffalo"): "a water buffalo",
    ("cattle", "donkey"): "a donkey",
    ("cattle", "sheep"): "a lamb",
    ("cattle", "yak"): "a long-haired bovine with horns",
    ("cattle", "metal cage"): "the bars of a pen, next to an animal's legs",
    ("cattle", "metal bars"): "the same photo",
    ("teddy bear", "soccer ball"): "a plush ball among stuffed toys",
}


def group_of(r: AgentRun) -> str:
    if r.mode == "open":
        return OPEN
    if r.blind and r.check >= 3:
        return f"blind by the server, check v3, stop rule v{r.stop}"
    return f"{'blind' if r.blind else 'kinds named'}, stop rule v{r.stop}"


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def span(v: list[float], signed: bool = False, unit: str = "") -> str:
    """A mean and its range, "20.3% (15.9 to 22.7)"."""
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"{f.format(mean(v))}{unit} ({f.format(min(v))} to {f.format(max(v))})"


def between(v: list[int]) -> str:
    return str(v[0]) if min(v) == max(v) else f"{min(v)} to {max(v)}"


def arms_text(arms: list[str]) -> str:
    return arms[0] if len(arms) == 1 else f"{arms[0]} to {arms[-1]}"


def count(n: int, what: str) -> str:
    return f"{n} {what}" + ("" if n == 1 else "s")


def load(path: Path):
    return json.loads(path.read_text())


def rounds_of(arm: str) -> list[dict]:
    """The workflow's record of a run's rounds: the sets, the model, D_dev and D_val."""
    f = ROOT / arm / "workflow" / "rounds.json"
    return load(f) if f.exists() else []


def verdicts(rounds: list[dict], start_val: dict, stop: int) -> list[dict]:
    """The stop rule's verdict on each round, worked out again from the D_val results
    (improve/rules.py: verdicts): the model the round is compared with, whether the round is
    weak (it fails the rule against that model), and the weak rounds in a row that end with it.
    Rule v1 compares with the previous round's model and ends the run at the first weak round;
    v2 compares with the best D_val model so far and ends it after PATIENCE weak rounds in a
    row."""
    vs = rules.verdicts([(h["model"], h["val"]) for h in rounds], start_val, stop)
    return [{k: v[k] for k in ("prev", "weak", "weak_run")} for v in vs]


def submitted_images(arm: str, fin: dict) -> tuple[int, int]:
    """The kept images of a run's submitted sets: with a box (bears, pandas), with none."""
    a = Arm(arm, ROOT)
    boxed = no_box = 0
    for s in fin["set_ids"]:
        job = a.job(s)
        kept = (job.result or {}).get("n_kept", 0)
        if job.spec["subject"] in NAMES:
            boxed += kept
        else:
            no_box += kept
    return boxed, no_box


def run_time(d: Path) -> tuple[float, list[int]]:
    """A run's hours, and the rounds in which the loop was started again, from its tool calls.
    Each start of the loop calls get_task once. The hours are those from a start's first call
    to its last, added up, so the time between two starts is not counted. A start after k
    trainings is a start in round k + 1."""
    calls = sorted((json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x),
                   key=lambda c: c["t"])  # fmt: skip
    first = [i for i, c in enumerate(calls) if c["tool"] == "get_task"] or [0]
    parts = [calls[i:j] for i, j in zip(first, [*first[1:], len(calls)], strict=True)]
    secs = sum(max(c["t"] + c["seconds"] for c in p) - p[0]["t"] for p in parts if p)
    again = [1 + sum(c["tool"] == "train" for c in calls[:i]) for i in first[1:]]
    return secs / 3600, again


def against(by: dict[int, dict], ctrl: dict[int, dict]) -> dict:
    """A run's D_test results against the control's, and the success rule's verdict."""
    dfa = [by[ds]["fa"] - ctrl[ds]["fa"] for ds in ir.SEEDS]
    dap = mean([by[ds]["mean"] - ctrl[ds]["mean"] for ds in ir.SEEDS])
    failed = []
    if not (mean(dfa) < 0 and sum(x < 0 for x in dfa) >= 2):
        failed.append("false alarms")
    if not dap >= -1:
        failed.append("AP")
    ok = analysis.success(dfa, dap)
    if ok == bool(failed):
        raise RuntimeError("the verdict's reasons do not match analysis.success")
    return {"dfa": dfa, "dap": dap, "lower": sum(x < 0 for x in dfa), "ok": ok, "failed": failed}


def min_effect(by: dict[int, dict], models: dict[int, list[dict]]) -> dict:
    """A run's D_test results against the mean of the control's models on each data seed, and
    the verdict of the rule with a minimum effect (analysis.MIN_EFFECT): more than that many
    points fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP
    at most 1 point lower. models: uncertainty_report.control_models."""
    v = ur.against_mean({"by": by}, models, analysis.MIN_EFFECT)
    failed = []
    if not ur.fa_clause(v["d_fa"], analysis.MIN_EFFECT):
        failed.append("false alarms")
    if not mean(v["d_ap"]) >= ur.AP_LIMIT:
        failed.append("AP")
    if v["ok"] == bool(failed):
        raise RuntimeError("the verdict's reasons do not match analysis.success")
    return {"dfa": v["d_fa"], "dap": mean(v["d_ap"]), "ok": v["ok"], "failed": failed}


def verdict(a: dict) -> str:
    return "met" if a["ok"] else "not met: " + " and ".join(a["failed"])


def agrees(name: str, kind: str) -> bool:
    name = " ".join(name.lower().split())
    return any(re.search(rf"\b{re.escape(w)}s?\b", name) for w in WORDS.get(kind, ()))


def naming(arms: list[str]) -> list[dict]:
    """Every false-alarm photo a blind run's look step named, in every round: the run, the
    round, the photo, the name and Open Images' kind (improve/workflow.py: naming_r<k>.json)."""
    out = []
    for arm in arms:
        for f in sorted((ROOT / arm / "blind").glob("naming_r*.json")):
            out += [
                {
                    "arm": arm,
                    "round": r["round"],
                    "photo": Path(r["image"]).stem,
                    "name": " ".join(r["vlm_name"].lower().split()),
                    "kind": r["true_kind"],
                }
                for r in load(f)
            ]
    return out


def naming_section(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    n_rounds = len({(r["arm"], r["round"]) for r in rows})
    known = [r for r in rows if r["kind"] in WORDS]
    same = [r for r in known if agrees(r["name"], r["kind"])]
    lines = [
        "## What the look step called the false-alarm photos",
        "",
        "In a blind run the workflow shows Qwen3.5-9B each false-alarm photo of D_dev on its "
        "own, with the detector's box drawn in, and asks what is in the box. The planner gets "
        "the names. It never gets the kind Open Images gives the photo, which the server keeps "
        "next to the name for this table. The same photo is named again in every round and "
        "run in which the current model still fires on it.",
        "",
        f"{len(rows)} names in {count(n_rounds, 'round')} of {count(len(arms), 'run')} "
        f"({arms_text(arms)}), for {len({r['photo'] for r in rows})} different photos. "
        "A name counts as the same kind if it has one of the kind's words as whole words "
        '("striped skunk" for skunk, "stuffed animals" for teddy bear; the word lists are '
        "in [blind_report.py](../scripts/blind_report.py)). Photos of none of the seven "
        'kinds ("other") have no kind to compare with.',
        "",
        "| Open Images' kind | names | the same kind | other names |",
        "|---|---|---|---|",
    ]
    for kind in [*WORDS, "other"]:
        of = [r for r in rows if r["kind"] == kind]
        if not of:
            continue
        other = Counter(r["name"] or "(no name)" for r in of if not agrees(r["name"], kind))
        text = ", ".join(f"{n} {c}" for n, c in sorted(other.items(), key=lambda x: (-x[1], x[0])))
        hits = sum(agrees(r["name"], kind) for r in of)
        lines.append(f"| {kind} | {len(of)} | {hits if kind in WORDS else '-'} | {text or '-'} |")
    diff = [r for r in known if not agrees(r["name"], r["kind"])]
    seen = [r for r in diff if (r["kind"], r["name"]) in BY_EYE]
    none = [r for r in rows if r["name"] in NO_ANIMAL or not r["name"]]
    by_eye = "; ".join(
        f'"{name}" for {kind}: {what}'
        for (kind, name), what in BY_EYE.items()
        if any((r["kind"], r["name"]) == (kind, name) for r in diff)
    )
    lines += [
        "",
        f"- **{len(same)} of {len(known)} names ({100 * len(same) / len(known):.0f}%) are the "
        "photo's kind** by that rule.",
        f"- **Of the other {len(diff)}, {len(seen)} fit what the box holds, by eye.** "
        "Claude, the coding assistant that wrote this report, looked at their photos with "
        f"the box drawn in; no person checked them. What the box holds: {by_eye}. Open "
        "Images gives the kind per photo: it can be wrong, or right for another animal in "
        "the photo than the one in the box.",
        f"- **{len(none)} of all {len(rows)} names ({100 * len(none) / len(rows):.1f}%) are "
        "no animal or no name:** " + ", ".join(f'"{n}"' for n in NO_ANIMAL) + ".",
        "- So the share above undercounts the look step, and by how much is a judgment by "
        "eye, not a measurement.",
        "",
    ]
    return lines


def naming_later(rows: list[dict]) -> list[str]:
    """The look step's names in the runs that got each photo from the server's show_photo (b11
    on), counted by the same rule. They are not in naming_section's table, whose notes by eye
    (BY_EYE) were written for the earlier runs' names."""
    if not rows:
        return []
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    n_rounds = len({(r["arm"], r["round"]) for r in rows})
    known = [r for r in rows if r["kind"] in WORDS]
    same = sum(agrees(r["name"], r["kind"]) for r in known)
    return [
        f"In {arms_text(arms)}, which got each photo from the server's `show_photo`, the look "
        f"step gave {len(rows)} names in {count(n_rounds, 'round')} for "
        f"{len({r['photo'] for r in rows})} different photos. {same} of the {len(known)} names "
        f"for photos of the seven kinds ({100 * same / len(known):.0f}%) are the photo's kind "
        "by the same rule. They are not in the table above, whose notes by eye are for the "
        "earlier runs.",
        "",
    ]


def names_other(caption: str) -> bool:
    """A caption of a bear or panda set that names another animal, by a plain rule: it has
    "red panda" or "teddy bear" in it, or neither "bear" nor "panda"."""
    low = caption.lower()
    return "red panda" in low or "teddy bear" in low or not ("bear" in low or "panda" in low)


def boxed_lookalikes(arm: str, submitted: list[str]) -> list[dict]:
    """A run's bear and panda sets with such captions: per set, the images asked for with one,
    and those of them the image check kept. Image <job>_<i> has caption i of the set's
    captions, cycled (tools/generate.py), and kept.txt lists the kept images."""
    out = []
    for job in Arm(arm, ROOT).jobs():
        sp = job.spec
        if sp["kind"] != "generate" or sp["subject"] not in NAMES or not sp.get("scenes"):
            continue
        scenes = sp["scenes"]
        asked = {k for k in range(sp["n"]) if names_other(scenes[k % len(scenes)])}
        if not asked:
            continue
        kept_list = job.dir / "kept.txt"
        lines = kept_list.read_text().split() if kept_list.exists() else []
        kept = {int(Path(x).stem.rsplit("_", 1)[1]) for x in lines}
        out.append(
            {
                "arm": arm,
                "set": job.run_id,
                "subject": sp["subject"],
                "n": sp["n"],
                "asked": len(asked),
                "kept": len(asked & kept),
                "submitted": job.run_id in submitted,
                "captions": list(dict.fromkeys(scenes[k % len(scenes)] for k in sorted(asked))),
            }
        )
    return out


def boxed_section(runs: list[AgentRun]) -> list[str]:
    rows = []
    for r in runs:
        f = ROOT / r.arm / "final.json"
        rows += boxed_lookalikes(r.arm, load(f)["set_ids"] if f.exists() else [])
    lines = [
        "## Look-alikes asked for as bears or pandas",
        "",
        "A set with the subject bear or panda gets a box. The plan check tests a look-alike "
        "set's captions for its animal's name, and up to image check v2 does not test a bear "
        "or panda set's captions. The image check keeps a bear or panda image when OWLv2 "
        "finds the animal, and OWLv2 scores red pandas as giant pandas ([check.md](check.md)). "
        "So a caption that names another animal in a bear or panda set can put that animal "
        "into the training with a bear or panda box. Image check v3 (b11 on) refuses such a "
        "caption, and keeps a bear or panda image only if Qwen3.5-9B also sees the set's "
        'animal in it. Counted here: the images of such sets whose caption has "red panda" '
        'or "teddy bear" in it, or neither "bear" nor "panda". A caption with a bear and '
        "another animal in it counts too.",
        "",
        "| run | set | subject | such images, of the set's | kept, with a box | set in the "
        "submitted model's training | their captions |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        lines.append(
            f"| {x['arm']} | {x['set']} | {x['subject']} | {x['asked']} of {x['n']} | "
            f"{x['kept']} | {'yes' if x['submitted'] else 'no'} | "
            + "; ".join(f'"{c.rstrip(".")}"' for c in x["captions"])
            + " |"
        )
    lines.append("")
    families = (
        ("the blind runs", lambda r: r.blind and r.check < 3),
        ("the blind runs with check v3", lambda r: r.blind and r.check >= 3),
        ("the runs with the kinds named", lambda r: not r.blind and r.mode != "open"),
        ("the open-loop runs", lambda r: r.mode == "open"),
    )
    for name, member in families:
        of = [r.arm for r in runs if member(r)]
        if not of:
            continue
        used = [x for x in rows if x["arm"] in of and x["submitted"] and x["kept"]]
        hit = list(dict.fromkeys(x["arm"] for x in used))
        lines.append(
            f"- In {name} ({arms_text(of)}): {sum(x['kept'] for x in used)} such images "
            f"in the submitted models' trainings, in {len(hit)} of {count(len(of), 'run')}"
            + (f" ({', '.join(hit)})." if hit else ".")
        )
    return [*lines, ""]


def run_section(
    r: AgentRun, start: dict, ctrl: dict[str, dict[int, dict]], models: dict[int, list[dict]]
) -> list[str]:
    """One run: its rounds on D_dev and D_val with the stop rule's verdicts, what it submitted,
    its image sets, the planner's answers and the run's time. An open-loop run has one round
    and no stop rule. models: the control's models on each data seed, for the rule with a
    minimum effect."""
    d = ROOT / r.arm
    lines = [f"### {r.arm} ({group_of(r)})", ""]
    rounds = rounds_of(r.arm)
    if not (d / "final.json").exists():
        return [*lines, f"No submission; {len(rounds)} rounds on record.", ""]
    fin = load(d / "final.json")
    extra = (
        []
        if r.mode == "open"
        else ["compared with", "stop rule"]
        if r.stop == 1
        else ["compared with", "weak round", "weak rounds in a row"]
    )
    cols = [
        "round", "model", "generated images in the training", "D_dev AP", "D_dev false alarms",
        "D_val AP", "D_val false alarms", *extra,
    ]  # fmt: skip
    lines += [
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
        f"| 0 | start0 | 0 | {start['dev']['mean']:.1f} | {start['dev']['fa']:.1f}% | "
        f"{start['val']['mean']:.1f} | {start['val']['fa']:.1f}% |" + " |" * len(extra),
    ]
    vs = verdicts(rounds, start["val"], r.stop)
    kept = 0
    for h, v in zip(rounds, vs, strict=True):
        kept += sum(s.get("kept", 0) for s in h["sets"])
        model = h["model"] + (" (submitted)" if h["model"] == fin["model"] else "")
        end = (
            ("met" if v["weak"] else "not met")
            if r.stop == 1
            else f"{'yes' if v['weak'] else 'no'} | {v['weak_run']}"
        )
        lines.append(
            f"| {h['round']} | {model} | {kept} | {h['dev']['mean']:.1f} | "
            f"{h['dev']['fa']:.1f}% | {h['val']['mean']:.1f} | {h['val']['fa']:.1f}% |"
            + (f" {v['prev']} | {end} |" if extra else "")
        )
    by_rule = bool(vs) and vs[-1]["weak_run"] >= rules.weak_rounds_to_stop(r.stop)
    ended = (
        "The open loop has one round."
        if r.mode == "open"
        else f"The stop rule ended the run after round {len(rounds)}."
        if by_rule
        else f"The run went to the limit of {ROUNDS} rounds."
        if len(rounds) == ROUNDS
        else f"The run ended after round {len(rounds)}."
    )
    boxed, no_box = submitted_images(r.arm, fin)
    hours, again = run_time(d)
    answers = len(list((d / "workflow").glob("r*/planner_raw_*.txt")))
    plans = len(list((d / "workflow").glob("r*/plan.json")))
    kept_apart = {int(x.parent.name[1:]) for x in (d / "workflow").glob("r*/attempt*")}
    if not again:
        took = f"The run took {hours:.1f} h."
    else:
        took = (
            f"The run took {hours:.1f} h in {len(again) + 1} starts: it was started again in "
            f"round {' and '.join(str(k) for k in dict.fromkeys(again))}."
        )
    if set(again) - kept_apart:  # an earlier start's answers are under the same file names
        told = (
            f"Planner answers on file: {answers} for {count(plans, 'round')}. More were "
            "given: the later start's answers replaced the earlier start's of the same "
            "number, and the plan is the answer written last."
        )
    else:
        told = (
            f"Planner answers: {answers} for {count(plans, 'round')} ({answers - plans} sent "
            "back by the plan check)."
        )
    note = (d / "report.md").read_text().strip() if (d / "report.md").exists() else "none"
    lines += [
        "",
        f"{ended} Submitted {fin['model']}: {boxed + no_box} generated images, {boxed} "
        f"with a box and {no_box} with none. The run generated {fin['images_used']} images "
        "in all.",
        "",
        f'The workflow\'s note: "{note}"',
        "",
        f"{told} {took}",
        "",
    ]
    for old in sorted((d / "workflow").glob("r*/attempt*")):
        n = len(list(old.glob("planner_raw_*.txt")))
        lines += [
            f"Round {old.parent.name[1:]} was started once before: {n} answers, all sent back "
            f"by the plan check, and no plan. They are kept in `workflow/{old.parent.name}/"
            f"{old.name}/` with a note, and are not in the count above.",
            "",
        ]
    lines += [rr.sets_line(Arm(r.arm, ROOT)), ""]
    by = rr.held_out(ROOT, r.arm)
    if len(by) == 3:
        a, m = against(by, ctrl[r.arm]), min_effect(by, models)
        lines += [
            f"D_test: AP {span([v['mean'] for v in by.values()])}, false alarms "
            f"{span([v['fa'] for v in by.values()], unit='%')}. Against the control: false alarms "
            f"{span(a['dfa'], True)}, fewer on {a['lower']} of 3 data seeds; AP "
            f"{a['dap']:+.1f}. **{'Success' if a['ok'] else 'No success'}** by the rule"
            + ("." if a["ok"] else f": {' and '.join(a['failed'])}.")
            + f" Against the control's mean: false alarms {span(m['dfa'], True)}, AP "
            f"{m['dap']:+.1f}; the rule with a minimum effect is **{verdict(m)}**.",
            "",
        ]
    return lines


def report() -> list[str]:
    start = load(ROOT / "reference" / "start0" / "result.json")
    ref = {
        "the start set": ir.hand_made("real50_synth", 0),
        "+ 136 more bears and pandas (the control)": ir.hand_made("real50_pos"),
        "+ 136 look-alikes chosen by hand": ir.hand_made("real50_neg"),
    }
    runs = [*FIRST, *LATER]
    # each run against the control at the training seed of its own model on data seed 0
    ctrl = {r.arm: ir.hand_made("real50_pos", ir.seed0(ROOT, r.arm)[1]) for r in runs}
    scored = {r.arm: rr.held_out(ROOT, r.arm) for r in runs}
    scored = {arm: by for arm, by in scored.items() if len(by) == 3}
    res = {arm: against(by, ctrl[arm]) for arm, by in scored.items()}
    models = ur.control_models()
    strict = {arm: min_effect(by, models) for arm, by in scored.items()}
    fa = {arm: mean([v["fa"] for v in by.values()]) for arm, by in scored.items()}
    ap = {arm: mean([v["mean"] for v in by.values()]) for arm, by in scored.items()}
    blind = [r.arm for r in LATER if r.blind]
    by_server = [r.arm for r in LATER if r.blind and r.check >= 3]
    opened = [r.arm for r in LATER if r.mode == "open"]
    v2 = [r.arm for r in LATER if r.stop == 2]
    lines = [
        "# Workflow mode: blind discovery, stop rule v2 and the open loop",
        "",
        f"{len(LATER) - len(opened)} more runs of workflow mode, made after the runs of "
        "[rounds.md](rounds.md)"
        + (f", and {count(len(opened), 'open-loop run')}" if opened else "")
        + ". As in workflow runs w1 to w4, fixed code "
        "([workflow.py](../src/agentic_synth/improve/workflow.py)) calls the tools in the "
        "same order every round and Qwen3.5-9B only writes each round's image sets, with "
        "the image check v2"
        + (f" (v3 in {arms_text(by_server)})" if by_server else "")
        + ". The workflow runs differ from w1 to w4 in one or more of these things:",
        "",
        f"- **Blind discovery ({arms_text(blind)}).** No tool says what is in the "
        "photos behind the false alarms. `evaluate` gives their number with no count by "
        "kind, `show_failures` captions a false-alarm photo with its number and what it was "
        "detected as, and the task text names no look-alike. The workflow shows Qwen3.5-9B "
        "each false-alarm photo of D_dev on its own, the 48 most confident at most, with "
        "the detector's box drawn in, and asks what is in the box. The planner gets the "
        "answers as a list and plans from them.",
        f"- **Stop rule v2 ({', '.join(v2)}).** Under the first rule a round that adds less "
        f"than +{STOP_AP:g} AP on D_val and cuts its false alarms by less than {STOP_FA:g} "
        "points, against the previous round's model, is the last. Under v2 such a round, "
        "against the best D_val model so far, is a weak round, and the run ends after "
        f"{PATIENCE} weak rounds in a row or after round 5. The best model so far: the "
        "fewest D_val false alarms among the start model and the earlier rounds' models "
        f"whose D_val AP is at most {BEST_AP:g} point below the start model's.",
        "- **Stop rule v2 was written after the results of b1 to b5 were known,** on "
        f"2026-11-28: b3 and b5 had ended after one round. It was fixed before the {len(v2)} "
        "runs that use it, which have fresh generation seeds, but the same D_test scored the "
        "runs before and after it.",
    ]
    if by_server:
        lines.append(
            f"- **Blind by the server, and image check v3 ({arms_text(by_server)}).** Up to "
            "b10 the server wrote each photo it showed, with its kind, to a log, and the "
            "workflow read the photos from there and left the kinds out of what the planner "
            "got. From b11 on the workflow gets each photo from the server's `show_photo`, "
            "which returns the photo with the detector's boxes drawn in and what it was "
            "detected as, and nothing else; the kinds are added to the naming log after the "
            "run ([blind_kinds.py](../scripts/blind_kinds.py)). Image check v3 also checks the "
            "bear and panda sets: a caption that names another animal is refused, and an "
            "image is kept only if Qwen3.5-9B also sees a bear and no giant panda, or a giant "
            "panda, in it ([check.py](../src/agentic_synth/improve/check.py)). Otherwise these "
            "runs are as b6 to b10."
        )
    if opened:
        lines.append(
            f"- **The open loop ({arms_text(opened)}).** One round: Qwen3.5-9B plans up to "
            f"{OPEN_IMAGES} images at once from the task text alone, before any model's "
            "results, and the images are trained on once. The server's tools are the blind "
            "runs', so no text names a look-alike, and the planner sees no false alarm. If "
            "it matched the loop, the loop would add nothing here over what the model "
            "already knows."
        )
    lines += [
        "- **The same in every run:** the budget (at most 5 rounds of at most 30 images; "
        f"the open loop one round of {OPEN_IMAGES}), "
        "the submit rule (the round with the fewest D_val false alarms among the rounds "
        f"whose D_val AP is at most {BEST_AP:g} point below the start model's, or the start "
        "model if there is none) and the "
        "scoring (the submitted image sets trained again on data seeds 1 and 2, the three "
        "models scored on D_test). Each run has generation seeds of its own.",
        "- **Two rules.** The success rule is the other reports': against the control, "
        "fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP "
        "at most 1 point lower. The rule with a minimum effect was fixed on 2026-12-02, "
        "before the D_test results of b11 to b13 and o1 to o3 were read, for those runs and "
        "for comparing them with the stored ones: against the mean of the control's models "
        f"at training seeds {', '.join(map(str, ur.CONTROL_SEEDS))} on each data seed, more "
        f"than {analysis.MIN_EFFECT:.1f} points fewer false alarms on average and on at "
        "least 2 of the 3 data seeds, with a mean AP at most 1 point lower. "
        f"{analysis.MIN_EFFECT:.1f} points is the training-seed noise of the false alarms "
        "([uncertainty.md](uncertainty.md)).",
        "- **Data seed 0 scores a model the run did not pick:** the submitted image sets "
        f"trained again at training seed {ir.SEED0_TS}, against the control and the "
        "look-alikes chosen by hand at that training seed. The run picked its submitted "
        "model on D_dev and D_val, and a training at the same seeds can repeat that model "
        "to the last digit, as b6's did. "
        "The start set is at training seed 0 on every data seed.",
        "- **False alarms are at confidence 0.25,** the success rule's measure. These runs' "
        "models were not scored at equal recall, so the numbers here do not compare with "
        "the equal-recall column of the README's table.",
        "- **Starts:** a run that stopped on a round for which the planner gave no usable "
        "plan was started again with the same command and went on from that round. Where a "
        "run had more than one start, its section says so. Its hours leave out the time "
        "between the starts.",
        "",
        "## The groups",
        "",
        "D_test, mean of three data seeds per run. A group's number is the mean of its "
        "runs, with the lowest and the highest run.",
        "",
        "| group | runs | met the success rule | met the rule with a minimum effect | false "
        "alarms at 0.25 | AP | rounds | images in the submitted sets |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in GROUPS:
        of = [r for r in runs if group_of(r) == name and r.arm in scored]
        if not of:
            continue
        n_rounds = [len(rounds_of(r.arm)) for r in of]
        images = [sum(submitted_images(r.arm, load(ROOT / r.arm / "final.json"))) for r in of]
        lines.append(
            f"| {arms_text([r.arm for r in of])}: {name} | {len(of)} | "
            f"{sum(res[r.arm]['ok'] for r in of)} | {sum(strict[r.arm]['ok'] for r in of)} | "
            f"{span([fa[r.arm] for r in of], unit='%')} | "
            f"{span([ap[r.arm] for r in of])} | {between(n_rounds)} | {between(images)} |"
        )
    missing = [r.arm for r in runs if r.arm not in scored]
    lines += [
        "",
        "For comparison, with the range over the three data seeds: "
        + "; ".join(
            f"{label}: {span([v['fa'] for v in by.values()], unit='%')} false alarms, AP "
            f"{span([v['mean'] for v in by.values()])}"
            for label, by in ref.items()
        )
        + ".",
        "",
        *([f"Not scored on D_test, and in no table: {', '.join(missing)}.", ""] if missing else []),
        "## Every run on D_test",
        "",
        "The success rule, as in [rounds.md](rounds.md): against the control, fewer false "
        "alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 "
        "point lower. The rule with a minimum effect: against the mean of the control's "
        f"models, more than {analysis.MIN_EFFECT:.1f} points fewer false alarms on average "
        "and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. A run "
        "that did not meet a rule has the part it failed.",
        "",
        "| run | group | rounds | submitted | its images: with a box + with none | AP | "
        "false alarms at 0.25 | against the control: false alarms | data seeds with fewer | "
        "AP | success rule | against the control's mean: false alarms | AP | rule with a "
        "minimum effect |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        if r.arm not in scored:
            continue
        fin = load(ROOT / r.arm / "final.json")
        boxed, no_box = submitted_images(r.arm, fin)
        by, a, m = scored[r.arm], res[r.arm], strict[r.arm]
        lines.append(
            f"| {r.arm} | {group_of(r)} | {len(rounds_of(r.arm))} | {fin['model']} | "
            f"{boxed} + {no_box} | {span([v['mean'] for v in by.values()])} | "
            f"{span([v['fa'] for v in by.values()], unit='%')} | {span(a['dfa'], True)} | "
            f"{a['lower']} of 3 | {a['dap']:+.2f} | {verdict(a)} | {span(m['dfa'], True)} | "
            f"{m['dap']:+.2f} | {verdict(m)} |"
        )
    lines += [""]
    lines += naming_section(naming([r.arm for r in LATER if r.blind and r.check < 3]))
    lines += naming_later(naming(by_server))
    lines += boxed_section(runs)
    lines += [
        "## Each run's rounds",
        "",
        'D_dev and D_val are the numbers the run itself saw, on data seed 0. "Compared '
        'with" is the model the stop rule measured the round against. Under the first rule '
        f"the run ends when the rule is met; under v2 after {PATIENCE} weak rounds in a row. "
        "An open-loop run has one round and no stop rule.",
        "",
    ]
    for r in LATER:
        if (ROOT / r.arm).is_dir():
            lines += run_section(r, start, ctrl, models)
    return lines


def main() -> None:
    lines = report()
    (REPORTS_DIR / "blind.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
