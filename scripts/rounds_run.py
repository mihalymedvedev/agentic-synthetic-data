"""The data agent in rounds (Experiment B), step by step (each resumable). Like improve_run.py,
in runs/rounds, with D_val:

  reference  start0 (Experiment B's real50_synth, data seed 0) and start1 (training seed 1),
             scored on D_dev and D_val
  final A    agent A's submitted model on D_test (data seed 0); its image sets added to the start
             set of data seeds 1 and 2, trained with training seed 0, scored on D_test
  retrain A  agent A's image sets trained again on one data seed at one training seed
             (final/A_t<train seed>_d<data seed>; --data-seed, --train-seed). final/A_d0 scores
             the submitted model itself, which the run picked on D_dev and D_val; a training at
             the same seeds gives the same model again, so a fresh model on data seed 0 needs
             another training seed
  roundtest  every round's model (data seed 0) scored on D_test, after the runs ended, to see
             whether D_val ranked the rounds as D_test does; the agents never saw these scores
  report     reports/rounds.md: each agent's rounds (D_dev, D_val, the stop rule), and the D_test
             result next to the start set, the control, the hand-made look-alikes and the
             150-image runs (reports/improve.md)

Pre-registered success, per agent, as for the 150-image runs: on D_test over data seeds 0-2,
fewer look-alike false alarms than the control on average and on at least 2 of 3 seeds, with a
mean AP at most 1 point below the control's.

Usage: uv run python scripts/rounds_run.py reference | final c1 | roundtest | report
       uv run python scripts/rounds_run.py retrain c1 --data-seed 0 --train-seed 1
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import improve_run as ir  # noqa: E402

from agentic_synth.config import REPORTS_DIR, RUNS_DIR, run_registry  # noqa: E402
from agentic_synth.data.bears import NAMES  # noqa: E402
from agentic_synth.detector.yolo import PROJECT  # noqa: E402
from agentic_synth.improve import analysis  # noqa: E402
from agentic_synth.improve.jobs import IMPROVE_DIR, ITERS, Arm  # noqa: E402
from agentic_synth.improve.rules import STOP_AP, STOP_FA, stop_rule  # noqa: E402

ROOT = RUNS_DIR / "rounds"
RUNS = [r for r in run_registry().runs if r.folder == "rounds"]  # configs/runs.toml
AGENTS = tuple(r.arm for r in RUNS)  # c1, c2, q1 ... q5, w1 ... w4
ROUND_TEST = ("c1", "c2", "q1", "q2")  # every round's model also scored on D_test (roundtest)
CHECK_V2 = tuple(r.arm for r in RUNS if r.check == 2)  # image check v2; the rest used v1
MODEL = {"c": "Claude Code, Opus 5.5", "q": "Qwen3.5-9B, local",
         "w": "workflow mode, Qwen3.5-9B plans"}  # fmt: skip
SPLITS = ["dev", "val"]


def step_reference() -> None:
    for split in ("dev", "val", "test"):
        analysis.kinds(split)
    ref = Arm("reference", ROOT)
    w0 = PROJECT / "bears_real50_synth_s0" / "weights" / "last.pt"
    ir.ensure(ref, "start0", "analyze", {"weights": str(w0), "eval_splits": SPLITS, "data_seed": 0})
    ir.ensure(
        ref,
        "start1",
        "train",
        {
            "sets": [],
            "set_ids": [],
            "data_seed": 0,
            "train_seed": 1,
            "eval_splits": SPLITS,
            "iters": ITERS,
        },
    )


def step_final(name: str) -> None:
    f = ROOT / name / "final.json"
    if not f.exists():
        ir.log(f"{name}: no final.json, skipped")
        return
    fin = json.loads(f.read_text())
    src = Arm("reference" if fin["model"].startswith("start") else name, ROOT).job(fin["model"])
    out = Arm("final", ROOT)
    ir.ensure(
        out,
        f"{name}_d0",
        "analyze",
        {"weights": src.result["weights"], "eval_splits": ["test"], "data_seed": 0},
        model_of=src,
    )
    for ds in ir.SEEDS[1:]:
        ir.ensure(out, f"{name}_d{ds}", "train", retrain(fin, ds))


def retrain(fin: dict, ds: int, ts: int | None = None) -> dict:
    """A run's submitted image sets, added to the start set of data seed ds and trained at
    training seed ts (the run's own when None)."""
    return {
        "sets": fin["sets"],
        "set_ids": fin["set_ids"],
        "data_seed": ds,
        "train_seed": fin["train_seed"] if ts is None else ts,
        "eval_splits": ["dev", "val", "test"],
        "iters": ITERS,
    }


def step_retrain(name: str, ds: int, ts: int) -> None:
    """The run's image sets trained again on data seed ds at training seed ts
    (final/<run>_t<ts>_d<ds>)."""
    f = ROOT / name / "final.json"
    if not f.exists():
        ir.log(f"{name}: no final.json, skipped")
        return
    fin = json.loads(f.read_text())
    ir.ensure(Arm("final", ROOT), f"{name}_t{ts}_d{ds}", "train", retrain(fin, ds, ts))


def step_roundtest() -> None:
    out = Arm("roundtest", ROOT)
    w0 = Arm("reference", ROOT).job("start0").result["weights"]
    ir.ensure(out, "start0", "analyze", {"weights": w0, "eval_splits": ["test"], "data_seed": 0})
    for name in ROUND_TEST:
        f = ROOT / name / "final.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()).get("rounds", []):
            src = Arm(name, ROOT).job(r["model"])
            ir.ensure(
                out,
                f"{name}_{r['model']}",
                "analyze",
                {"weights": src.result["weights"], "eval_splits": ["test"], "data_seed": 0},
                model_of=src,
            )


def round_test(job_id: str) -> dict | None:
    rf = ROOT / "roundtest" / job_id / "result.json"
    res = json.loads(rf.read_text()) if rf.exists() else {}
    return res.get("test") if res.get("state") == "finished" else None


def val_vs_test() -> list[str]:
    """Each round's model on D_val and on D_test (data seed 0), and how often a round-to-round
    change has the same sign on both."""
    t0 = round_test("start0")
    if t0 is None:
        return []
    start = Arm("reference", ROOT).job("start0").result["val"]
    runs = ", ".join(ROUND_TEST[:-1]) + " and " + ROUND_TEST[-1]
    lines = [
        "## D_val against D_test, round by round",
        "",
        f"Every round's model of {runs} (data seed 0) scored on D_test after the runs ended; "
        "the agents never saw these numbers. A change counts as agreeing when D_val and "
        "D_test move the same way from the previous round's model.",
        "",
        "| agent | round | model | D_val AP | D_test AP | D_val false alarms | "
        "D_test false alarms |",
        "|---|---|---|---|---|---|---|",
    ]
    agree = {"AP": [0, 0], "false alarms": [0, 0]}
    big = {"AP": [0, 0], "false alarms": [0, 0]}  # D_val changes at least the stop rule's size
    picks = []
    for name in ROUND_TEST:
        f = ROOT / name / "final.json"
        if not f.exists():
            continue
        fin = json.loads(f.read_text())
        rows = [("0", "start0", start, t0)]
        rows += [
            (str(r["round"]), r["model"], r["val"], round_test(f"{name}_{r['model']}"))
            for r in fin.get("rounds", [])
            if r["val"].get("mean") is not None
        ]
        if any(t is None for *_, t in rows):
            continue
        for i, (rnd, model, v, t) in enumerate(rows):
            lines.append(
                f"| {name} | {rnd} | {model} | {v['mean']:.1f} | {t['mean']:.1f} | "
                f"{v['fa']:.1f}% | {t['fa']:.1f}% |"
            )
            if i:
                pv, pt = rows[i - 1][2], rows[i - 1][3]
                for key, k, size in (("AP", "mean", STOP_AP), ("false alarms", "fa", STOP_FA)):
                    same = (v[k] - pv[k]) * (t[k] - pt[k]) > 0
                    agree[key][0] += same
                    agree[key][1] += 1
                    if abs(v[k] - pv[k]) >= size:
                        big[key][0] += same
                        big[key][1] += 1
        trained = rows[1:]
        best = max(trained, key=lambda x: x[3]["mean"])[1] if trained else "-"
        picks.append(f"{name} submitted {fin['model']}; its best round on D_test AP: {best}")
    lines += [
        "",
        "- Round-to-round changes with the same sign on D_val and D_test: "
        + "; ".join(f"{k} {a} of {n}" for k, (a, n) in agree.items())
        + ".",
        f"- Of the changes at least as large as the stop rule's (D_val AP +/-{STOP_AP:g}, "
        f"false alarms +/-{STOP_FA:g} points): "
        + "; ".join(f"{k} {a} of {n}" for k, (a, n) in big.items())
        + ".",
        *(f"- {x}." for x in picks),
        "",
    ]
    return lines


def held_out(root: Path, name: str) -> dict[int, dict]:
    """improve_run.held_out: data seed 0 from a model the run did not pick."""
    return ir.held_out(root, name)


def sets_line(a: Arm) -> str:
    """Every image set a run generated: what it shows, and the images kept of those asked for."""
    out = []
    for r in a.jobs():
        sp = r.spec
        if sp["kind"] != "generate":
            continue
        what = sp["subject"]
        if what not in NAMES:
            animals = list(dict.fromkeys(sp.get("animals") or []))
            what = ("/".join(animals) if animals and animals != [what] else what) + ", no box"
        out.append(f"{r.run_id} {what} {(r.result or {}).get('n_kept', 0)}/{sp['n']}")
    return "Image sets (kept of asked for): " + ("; ".join(out) or "none") + "."


def workflow_lines(d: Path) -> list[str]:
    """A workflow-mode run (improve/workflow.py): the code's note at submission, how often the
    plan check sent the planner's answer back, and the run's length from its tool calls."""
    note = (d / "report.md").read_text().strip() if (d / "report.md").exists() else "none"
    answers = len(list((d / "workflow").glob("r*/planner_raw_*.txt")))
    plans = len(list((d / "workflow").glob("r*/plan.json")))
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
    hours = (max(c["t"] + c["seconds"] for c in calls) - min(c["t"] for c in calls)) / 3600
    return [
        f'The workflow\'s note: "{note}"',
        "",
        f"Planner answers: {answers} for {plans} rounds ({answers - plans} sent back by the "
        f"plan check); the run took {hours:.1f} h.",
        "",
    ]


def step_report() -> None:
    rows = {
        "start set (real50 + S)": ir.hand_made("real50_synth", 0),
        "+ 136 more bears and pandas (control)": ir.hand_made("real50_pos"),
        "+ 136 hand-made look-alikes": ir.hand_made("real50_neg"),
    }
    for name in ir.AGENTS:  # the 150-image runs
        by = held_out(IMPROVE_DIR, name)
        if len(by) == 3:
            rows[f"150 images, free use: {name} ({ir.MODEL[name[0]]})"] = by
    lines = [
        "# The data agent in rounds",
        "",
        "Each agent improved the start model (50 real images per class + S) in rounds: "
        "look at D_dev's failures, generate at most 30 images, train at training seed 0 "
        "(on everything kept so far, unless the agent names the sets). After each round "
        "it saw the new model on D_val, a second split "
        f"it never sees images of, and the stop rule: a round that adds less than "
        f"+{STOP_AP:g} AP on D_val and cuts its false alarms by less than {STOP_FA:g} points "
        "is the last. At most 5 rounds (150 images). c1, c2: Claude Code sessions; q1 to "
        "q5: Qwen3.5-9B running locally. w1 to w4: workflow mode, in which fixed code "
        "([workflow.py](../src/agentic_synth/improve/workflow.py)) calls the tools in this "
        "order and Qwen3.5-9B only writes each round's image sets. c1 to q2 used the image "
        "check v1, q3 to q5 and w1 to w4 the check v2 ([check.md](check.md)). q4 and w3 "
        "used the same generation seeds, and so did q5 and w4; q3 and w1 did too, both on "
        "the default seed base, 900. The submitted image "
        "sets were retrained on data seeds 1 and 2 and scored on D_test, as in "
        "[improve.md](improve.md).",
        "",
        "Data seed 0 scores a model the run did not pick: its submitted image sets trained "
        f"again at training seed {ir.SEED0_TS}, against the control and the hand-made "
        "look-alikes at that training seed. A training at the submitted model's own seeds "
        "can repeat that model to the last digit, as b6's did. q1 submitted no image set, and "
        "its model is the start set's at training seed 1. The start set's row is at training "
        "seed 0 on every data seed.",
        "",
    ]
    verdicts = []
    for name in AGENTS:
        a = Arm(name, ROOT)
        f = a.dir / "final.json"
        if not a.dir.is_dir():
            continue
        lines += [f"## {name} ({MODEL[name[0]]})", ""]
        if not f.exists():
            lines += ["No submission.", ""]
            continue
        fin = json.loads(f.read_text())
        start = Arm("reference", ROOT).job("start0").result
        lines += [
            "| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | "
            "D_val false alarms | stop rule |",
            "|---|---|---|---|---|---|---|---|",
            f"| 0 | start0 | | {start['dev']['mean']:.1f} | {start['dev']['fa']:.1f}% | "
            f"{start['val']['mean']:.1f} | {start['val']['fa']:.1f}% | |",
        ]
        prev = start["val"]
        for r in fin.get("rounds", []):
            d, v = r["dev"], r["val"]
            if v.get("mean") is None:
                lines.append(
                    f"| {r['round']} | {r['model']} | {', '.join(r['set_ids'])} | "
                    "not finished | | | | |"
                )
                continue
            lines.append(
                f"| {r['round']} | {r['model']} | {', '.join(r['set_ids'])} | "
                f"{d['mean']:.1f} | {d['fa']:.1f}% | {v['mean']:.1f} | {v['fa']:.1f}% | "
                f"{'met' if stop_rule(prev, v) else 'not met'} |"
            )
            prev = v
        sets = ", ".join(fin["set_ids"]) or "none"
        head = (
            f"Submitted {fin['model']} (sets: {sets}); {fin['images_used']} images, "
            f"{fin['trainings_used']} rounds."
        )
        if name.startswith("w"):  # workflow mode: the code wrote the submission's note
            lines += ["", head, "", *workflow_lines(a.dir)]
        else:
            lines += [
                "",
                f"{head} Its report: [rounds_{name}_report.md](rounds_{name}_report.md).",
                "",
            ]
        lines += [sets_line(a), ""]
        if (a.dir / "agent.jsonl").exists():
            xs = [json.loads(x) for x in (a.dir / "agent.jsonl").read_text().splitlines()]
            steps = [x for x in xs if x.get("kind") == "model"]
            end = next((x for x in xs if x.get("kind") == "end"), {})
            lines += [
                f"Model steps: {len(steps)}; the run took {end.get('hours', '?')} h and "
                f"ended by: {end.get('stop', '?')}.",
                "",
            ]
        if (a.dir / "report.md").exists() and not name.startswith("w"):
            shutil.copy(a.dir / "report.md", REPORTS_DIR / f"rounds_{name}_report.md")
        by = held_out(ROOT, name)
        v2 = ", check v2" if name in CHECK_V2 else ""
        rows[f"in rounds: {name} ({MODEL[name[0]]}{v2})"] = by
        ctrl = ir.hand_made("real50_pos", ir.seed0(ROOT, name)[1])
        if len(by) == 3:
            dfa = [by[ds]["fa"] - ctrl[ds]["fa"] for ds in ir.SEEDS]
            dap = sum(by[ds]["mean"] - ctrl[ds]["mean"] for ds in ir.SEEDS) / 3
            ok = analysis.success(dfa, dap)
            verdicts.append(
                f"- **{name}: {'success' if ok else 'no success'}** by the "
                f"rule fixed before the runs. Against the control: false alarms "
                f"{ir.agg(dfa, True)}, AP {dap:+.1f}."
            )
    lines += val_vs_test()
    lines += [
        "## D_test, data seeds 0, 1, 2 (mean, range)",
        "",
        "| training set | seeds | " + " | ".join(lab for _, lab in ir.KEYS) + " |",
        "|---|---|" + "---|" * len(ir.KEYS),
    ]
    for label, by in rows.items():
        lines.append(
            f"| {label} | {len(by)} | "
            + " | ".join(ir.agg([v[k] for v in by.values()]) for k, _ in ir.KEYS)
            + " |"
        )
    lines += ["", *verdicts]
    (REPORTS_DIR / "rounds.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["reference", "final", "retrain", "roundtest", "report"])
    p.add_argument("arm", nargs="?", default="c1")
    p.add_argument("--data-seed", type=int, choices=ir.SEEDS, default=0, help="retrain")
    p.add_argument("--train-seed", type=int, default=0, help="retrain")
    args = p.parse_args()
    if args.step == "reference":
        step_reference()
    elif args.step == "final":
        step_final(args.arm)
    elif args.step == "retrain":
        step_retrain(args.arm, args.data_seed, args.train_seed)
    elif args.step == "roundtest":
        step_roundtest()
    else:
        step_report()


if __name__ == "__main__":
    main()
