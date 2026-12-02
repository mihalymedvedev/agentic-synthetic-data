"""The data agent on Experiment B, step by step (each resumable):

  reference  the start model twice: start0 = Experiment B's real50_synth on data seed 0 (its
             weights, evaluated again), start1 = the same list with training seed 1
  final A    agent A's submitted model scored on D_test (data seed 0), and its image sets added to
             the start set of data seeds 1 and 2, trained with its training seed, scored on D_dev
             and D_test. A stored result is kept. A model whose file was trained over since
             (free q1's and q2's, by the rounds runs) is not scored again: the step stops
  seed0 A    agent A's image sets trained again at training seed 0 on data seeds 0-2, so they
             compare with the control at the same seed (a1 and a2 submitted seed-1 models).
             q2's sets too: the rounds-mode q2, with the same run names, overwrote its models
  retrain A  agent A's image sets trained again on one data seed at one training seed
             (final/A_t<train seed>_d<data seed>; --data-seed, --train-seed), as in rounds_run.py
  report     reports/improve.md: what each agent did, and its D_test result against the start
             set, the control (+136 more bears and pandas) and the hand-made look-alikes (+136)

Pre-registered success, per agent: on D_test over data seeds 0-2, fewer look-alike false alarms
than the control on average and on at least 2 of 3 seeds, with a mean AP at most 1 point below
the control's (improve/analysis.py: success). The false alarms are counted at confidence 0.25.
The report reads stored results only, no model.

a1, a2: Claude Code sessions; q1, q2: the local Qwen agent
(src/agentic_synth/improve/qwen_agent.py).

Usage: uv run python scripts/improve_run.py reference | final a1 | seed0 a1 | report
       uv run python scripts/improve_run.py retrain q2 --data-seed 0 --train-seed 1
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
from pathlib import Path

from agentic_synth.config import REPORTS_DIR, RUNS_DIR, SEED0_TS, run_registry
from agentic_synth.detector.bears_eval import rates
from agentic_synth.detector.yolo import PROJECT
from agentic_synth.improve import analysis
from agentic_synth.improve.jobs import BUSY, IMPROVE_DIR, ITERS, Arm, Run, model_overwritten

REG = run_registry()
AGENTS = tuple(r.arm for r in REG.runs if r.folder == "improve")  # a1, a2, q1, q2
MODEL = {"a": "Claude Code, Opus 5.5", "q": "Qwen3.5-9B, local"}
SEEDS = (0, 1, 2)
SEED_CHECK = ("a1", "a2")  # submitted models trained at seed 1, the control at seed 0
KEYS = (("mean", "AP"), ("fa", "look-alikes with a detection, %"), ("missed", "missed, %"))


def log(msg: str) -> None:
    print(f"[improve] {msg}", flush=True)


def ensure(
    arm: Arm, job_id: str, kind: str, payload: dict, model_of: Run | None = None, again: str = ""
) -> None:
    """Run a job unless its finished result is stored. A job that failed is run again in its
    folder; while a job runs, this one or any other, nothing is removed or started (Arm.start
    checks and empties the folder in one step). model_of: the job that trained the model this
    one scores; if that model's file has been trained over since, the job is refused. again: the
    command that trains the run's image sets again, for that refusal; rounds_run.py has none."""
    if (arm.dir / job_id / "result.json").exists():
        r = json.loads((arm.dir / job_id / "result.json").read_text())
        if r.get("state") == "finished":
            log(f"{arm.name}/{job_id}: done, skipped")
            return
    if model_of is not None and model_overwritten(model_of):
        how = (
            f"({again}), as was done for the free-mode q2"
            if again
            else f"in a job of their own: no step does that for the runs in {arm.root.name}/ "
            "(improve_run.py seed0 <run> is for the free-mode runs in improve/)"
        )
        raise SystemExit(
            f"[improve] {arm.name}/{job_id}: not scored. The model of {model_of.spec['arm']}/"
            f"{model_of.run_id} ({model_of.result['weights']}) was trained over after that job "
            "ended: the file holds a later training's model, and its score would go into the "
            f"report under this run's name. Train the run's image sets again instead {how}."
        )
    try:
        run = arm.start(kind, payload, charged=False, job_id=job_id, replace=True)
    except ValueError as e:
        if not str(e).endswith(BUSY):
            raise
        # a job has the GPU: maybe this one, started by an earlier call of this step
        raise SystemExit(
            f"[improve] {arm.name}/{job_id}: not started, and nothing removed: "
            f"{e}. Run this step again when that job has ended."
        ) from None
    log(f"{arm.name}/{job_id}: {arm.wait(run)}")


def step_reference() -> None:
    analysis.kinds("dev")
    analysis.kinds("test")
    ref = Arm("reference")
    w0 = PROJECT / "bears_real50_synth_s0" / "weights" / "last.pt"
    ensure(ref, "start0", "analyze", {"weights": str(w0), "eval_splits": ["dev"], "data_seed": 0})
    ensure(
        ref,
        "start1",
        "train",
        {
            "sets": [],
            "set_ids": [],
            "data_seed": 0,
            "train_seed": 1,
            "eval_splits": ["dev"],
            "iters": ITERS,
        },
    )


def step_final(name: str) -> None:
    f = IMPROVE_DIR / name / "final.json"
    if not f.exists():
        log(f"{name}: no final.json, skipped")
        return
    fin = json.loads(f.read_text())
    src = Arm("reference" if fin["model"].startswith("start") else name).job(fin["model"])
    out = Arm("final")
    ensure(
        out,
        f"{name}_d0",
        "analyze",
        {"weights": src.result["weights"], "eval_splits": ["test"], "data_seed": 0},
        model_of=src,
        again=f"improve_run.py seed0 {name}",
    )
    for ds in SEEDS[1:]:
        payload = {
            "sets": fin["sets"],
            "set_ids": fin["set_ids"],
            "data_seed": ds,
            "train_seed": fin["train_seed"],
            "eval_splits": ["dev", "test"],
            "iters": ITERS,
        }
        ensure(out, f"{name}_d{ds}", "train", payload)


def step_seed0(name: str) -> None:
    """The agent's image sets trained again at training seed 0 on data seeds 0-2: the control
    and the start set were trained at seed 0, and a1 and a2 submitted seed-1 models."""
    fin = json.loads((IMPROVE_DIR / name / "final.json").read_text())
    for ds in SEEDS:
        ensure(Arm("final"), f"{name}_t0_d{ds}", "train", retrain(fin, ds, 0))


def retrain(fin: dict, ds: int, ts: int) -> dict:
    """An agent's submitted image sets, added to the start set of data seed ds and trained at
    training seed ts."""
    return {
        "sets": fin["sets"],
        "set_ids": fin["set_ids"],
        "data_seed": ds,
        "train_seed": ts,
        "eval_splits": ["dev", "test"],
        "iters": ITERS,
    }


def step_retrain(name: str, ds: int, ts: int) -> None:
    """The agent's image sets trained again on data seed ds at training seed ts
    (final/<run>_t<ts>_d<ds>)."""
    fin = json.loads((IMPROVE_DIR / name / "final.json").read_text())
    ensure(Arm("final"), f"{name}_t{ts}_d{ds}", "train", retrain(fin, ds, ts))


def finished_test(job_ids: list[str]) -> dict[int, dict]:
    by = {}
    for ds, j in zip(SEEDS, job_ids, strict=True):
        rf = IMPROVE_DIR / "final" / j / "result.json"
        if rf.exists():
            res = json.loads(rf.read_text())
            if res.get("state") == "finished":
                by[ds] = res["test"]
    return by


def repeats(arm: Arm) -> list[str]:
    """Trainings of one arm with the same image sets and training seed: their D_dev spread is
    the run-to-run noise of training on this Mac (MPS is not bit-for-bit deterministic)."""
    groups: dict[tuple, list[tuple[str, float]]] = {}
    for r in arm.jobs():
        sp, res = r.spec, r.result or {}
        if sp["kind"] == "train" and res.get("dev"):
            key = (tuple(sp["set_ids"]), sp["train_seed"], sp.get("data_seed", 0))
            groups.setdefault(key, []).append((r.run_id, res["dev"]["mean"]))
    return [
        f"- {arm.name}: {', '.join(j for j, _ in g)} had the same sets and training seed; "
        f"D_dev AP {', '.join(f'{v:.1f}' for _, v in g)}."
        for g in groups.values()
        if len(g) > 1
    ]


def experiment_b(arm: str, ds: int, ts: int = 0) -> dict:
    """A hand-made arm of Experiment B (bears_run.py) on D_test: data seed ds, training seed ts."""
    stem = f"bears_{arm}_s{ds}" + (f"_t{ts}" if ts else "")
    r = json.loads((RUNS_DIR / "bears" / f"{stem}.json").read_text())
    t = r["test"]
    return {"mean": 50 * (t["bear"] + t["panda"])} | rates(r["test_confusion"])


def hand_made(arm: str, ts0: int = SEED0_TS) -> dict[int, dict]:
    """A hand-made arm on data seeds 0 to 2 as a run is compared with it: on data seed 0 at the
    training seed of the run's model there (seed0), on data seeds 1 and 2 at training seed 0."""
    return {ds: experiment_b(arm, ds, ts0 if ds == 0 else 0) for ds in SEEDS}


def seed0(root: Path, name: str) -> tuple[str, int]:
    """The job that scores a run on data seed 0, and its training seed: the run's seed0 in
    configs/runs.toml, a training it did not pick (config.AgentRun). A run with none keeps its
    own model on data seed 0 (q1: the start set's, at the training seed it submitted)."""
    run = next((r for r in REG.every if r.folder == root.name and r.arm == name), None)
    if run is not None and run.seed0:
        job = run.seed0.rsplit("/", 1)[1]
        return job, int(job.removeprefix(f"{name}_t").removesuffix("_d0"))
    f = root / name / "final.json"
    return f"{name}_d0", json.loads(f.read_text()).get("train_seed", 0) if f.exists() else 0


def held_out(root: Path, name: str) -> dict[int, dict]:
    """A run's finished D_test results by data seed: seed0's job on seed 0, and the run's sets
    trained again on seeds 1 and 2 (final/<run>_d1, _d2)."""
    jobs = [seed0(root, name)[0], *(f"{name}_d{ds}" for ds in SEEDS[1:])]
    by = {}
    for ds, j in zip(SEEDS, jobs, strict=True):
        rf = root / "final" / j / "result.json"
        if rf.exists():
            res = json.loads(rf.read_text())
            if res.get("state") == "finished":
                by[ds] = res["test"]
    return by


def agg(v: list[float], signed: bool = False) -> str:
    if not v:
        return "-"
    f = "{:+.1f}" if signed else "{:.1f}"
    m = f.format(sum(v) / len(v))
    return m if len(v) == 1 else f"{m} ({f.format(min(v))} to {f.format(max(v))})"


def step_report() -> None:
    rows = {
        "start set (real50 + S)": hand_made("real50_synth", 0),
        "+ 136 more bears and pandas (control)": hand_made("real50_pos"),
        "+ 136 hand-made look-alikes": hand_made("real50_neg"),
    }
    lines = [
        "# The data agent on Experiment B",
        "",
        "Each agent (a1, a2: fresh Claude Code sessions; q1, q2: Qwen3.5-9B running "
        "locally with the same task, prompt and tools) improved the start model (50 real "
        "images per class + the synthetic set S) through the asd-improve MCP tools. It saw "
        "D_dev only and had 150 generated images and 4 trainings. Its submitted image sets "
        "were then added to the start set of data seeds 1 and 2 and trained again. D_test, "
        "AP50-95 x 100; look-alikes: the share of D_test images without a bear or panda "
        "that get a detection at confidence 0.25.",
        "",
        "Data seed 0 scores a model the agent did not pick: its submitted image sets trained "
        f"again at training seed {SEED0_TS} (a1 and a2, whose submitted models are of training "
        f"seed {SEED0_TS}: at seed 0), against the control and the hand-made look-alikes at "
        "the same training seed. A training at the submitted model's own seeds can repeat "
        "that model to the last digit, as b6's did in rounds. q1 submitted no image set: its "
        "model is the start set's at training seed 1. The start set's row is at training "
        "seed 0 on every data seed.",
        "",
    ]
    verdicts = []
    for name in AGENTS:
        a = Arm(name)
        f = a.dir / "final.json"
        if not f.exists():
            if a.dir.is_dir():
                lines += [f"## {name} ({MODEL[name[0]]})", "", "No submission.", ""]
            continue
        fin = json.loads(f.read_text())
        with contextlib.suppress(KeyError):  # a notice only: the report reads no model
            src = Arm("reference" if fin["model"].startswith("start") else name).job(fin["model"])
            if model_overwritten(src):
                log(
                    f"{name}: the file of its submitted model ({fin['model']}) holds a later "
                    f"training's model. This report uses the stored D_test result, "
                    f"final/{name}_d0, which cannot be made again from that file: keep it."
                )
        lines += [
            f"## {name} ({MODEL[name[0]]})",
            "",
            "| job | what | result | note |",
            "|---|---|---|---|",
        ]
        for r in a.jobs():
            sp, res = r.spec, r.result or {}
            if sp["kind"] == "generate":
                what = f"generate {sp['n']} {sp['subject']} ({sp['mode']})"
                out = (
                    f"{res['n_kept']} kept"
                    if res.get("state") == "finished"
                    else res.get("state", r.state())
                )
            else:
                sets = ", ".join(sp["set_ids"]) or "nothing"
                what = f"train start + {sets}, seed {sp['train_seed']}"
                d = res.get("dev")
                out = f"D_dev AP {d['mean']:.1f}, false alarms {d['fa']:.1f}%" if d else r.state()
            lines.append(f"| {r.run_id} | {what} | {out} | {sp.get('note', '')[:140]} |")
        n_calls = (
            sum(1 for _ in (a.dir / "calls.jsonl").open())
            if (a.dir / "calls.jsonl").exists()
            else 0
        )
        lines += [
            "",
            f"Submitted {fin['model']} (sets: {', '.join(fin['set_ids']) or 'none'}); "
            f"{fin['images_used']} images and {fin['trainings_used']} trainings used; "
            f"{n_calls} tool calls. Its report: [improve_{name}_report.md]"
            f"(improve_{name}_report.md).",
            "",
        ]
        if (a.dir / "agent.jsonl").exists():  # the local agent's driver
            rows_ = [json.loads(x) for x in (a.dir / "agent.jsonl").read_text().splitlines()]
            steps = [x for x in rows_ if x.get("kind") == "model"]
            end = next((x for x in rows_ if x.get("kind") == "end"), {})
            secs = sum(x["seconds"] for x in steps)
            lines += [
                f"Model steps: {len(steps)} ({secs / 3600:.1f} h of the model's own time, "
                f"{sum(x['output_tokens'] for x in steps)} output tokens); the run took "
                f"{end.get('hours', '?')} h and ended by: {end.get('stop', '?')}.",
                "",
            ]
        if (a.dir / "report.md").exists():
            shutil.copy(a.dir / "report.md", REPORTS_DIR / f"improve_{name}_report.md")
        by = held_out(IMPROVE_DIR, name)
        rows[f"agent {name} ({MODEL[name[0]]})"] = by
        ctrl = hand_made("real50_pos", seed0(IMPROVE_DIR, name)[1])
        both = [ds for ds in by if ds in ctrl]
        if len(both) == 3:
            dfa = [by[ds]["fa"] - ctrl[ds]["fa"] for ds in both]
            dap = sum(by[ds]["mean"] - ctrl[ds]["mean"] for ds in both) / 3
            ok = analysis.success(dfa, dap)
            verdicts.append(
                f"- **{name}: {'success' if ok else 'no success'}** by the "
                f"rule fixed before the runs. Against the control: false alarms "
                f"{agg(dfa, True)}, AP {dap:+.1f}."
            )
    lines += [
        "## D_test, data seeds 0, 1, 2 (mean, range)",
        "",
        "| training set | seeds | " + " | ".join(lab for _, lab in KEYS) + " |",
        "|---|---|" + "---|" * len(KEYS),
    ]
    for label, by in rows.items():
        lines.append(
            f"| {label} | {len(by)} | "
            + " | ".join(agg([v[k] for v in by.values()]) for k, _ in KEYS)
            + " |"
        )
    lines += [
        "",
        "Pre-registered success: fewer look-alike false alarms than the control on "
        "average and on at least 2 of 3 data seeds, with mean AP at most 1 point below "
        "the control's.",
        "",
        *verdicts,
    ]
    lines += seed_check(rows)
    (REPORTS_DIR / "improve.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def seed_check(rows: dict[str, dict]) -> list[str]:
    """The training-seed check: the start set at both seeds, a1/a2's sets at seed 0 against the
    control (seed 0), and repeated trainings with the same inputs."""
    start, ctrl = rows["start set (real50 + S)"], hand_made("real50_pos", 0)
    out = [
        "",
        "## Training seed check",
        "",
        "On data seeds 1 and 2 the start set and the control were trained at training seed "
        "0, and an agent's sets at the training seed of the model it submitted, and so are "
        f"the verdicts above: {' and '.join(SEED_CHECK)} submitted models trained at seed 1. "
        "Their sets at seed 0 on all three data seeds follow, against the control at seed 0, "
        "with the same rule.",
        "",
    ]
    fin1 = IMPROVE_DIR / "q1" / "final.json"
    if fin1.exists() and not json.loads(fin1.read_text())["set_ids"]:
        s1 = finished_test([f"q1_d{ds}" for ds in SEEDS])
        if len(s1) == 3:
            d = [s1[ds]["mean"] - start[ds]["mean"] for ds in SEEDS]
            out += [
                f"- The start set alone at training seed 1 (q1 submitted start1, no sets): AP "
                f"{agg([v['mean'] for v in s1.values()])}, against "
                f"{agg([v['mean'] for v in start.values()])} at seed 0: {agg(d, True)} from "
                "the training seed alone."
            ]
    table = []
    for name in SEED_CHECK:
        by = finished_test([f"{name}_t0_d{ds}" for ds in SEEDS])
        if len(by) < 3:
            out.append(f"- {name}'s sets at training seed 0: not run yet.")
            continue
        table.append(
            f"| agent {name}'s sets, training seed 0 | 3 | "
            + " | ".join(agg([v[k] for v in by.values()]) for k, _ in KEYS)
            + " |"
        )
        dfa = [by[ds]["fa"] - ctrl[ds]["fa"] for ds in SEEDS]
        dap = [by[ds]["mean"] - ctrl[ds]["mean"] for ds in SEEDS]
        ok = analysis.success(dfa, sum(dap) / len(dap))
        out.append(
            f"- {name}'s sets at training seed 0, against the control (seed 0): false "
            f"alarms {agg(dfa, True)}, AP {agg(dap, True)}: "
            f"{'success' if ok else 'no success'} by the rule."
        )
    if table:
        out += [
            "",
            "| training set | seeds | " + " | ".join(lab for _, lab in KEYS) + " |",
            "|---|---|" + "---|" * len(KEYS),
            *table,
        ]
    reps = [x for name in AGENTS for x in repeats(Arm(name))]
    if reps:
        out += ["", "Same inputs, different results (D_dev, data seed 0):", "", *reps]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["reference", "final", "seed0", "retrain", "report"])
    p.add_argument("arm", nargs="?", default="a1")
    p.add_argument("--data-seed", type=int, choices=SEEDS, default=0, help="retrain")
    p.add_argument("--train-seed", type=int, default=0, help="retrain")
    args = p.parse_args()
    if args.step == "reference":
        step_reference()
    elif args.step == "final":
        step_final(args.arm)
    elif args.step == "seed0":
        step_seed0(args.arm)
    elif args.step == "retrain":
        step_retrain(args.arm, args.data_seed, args.train_seed)
    else:
        step_report()


if __name__ == "__main__":
    main()
