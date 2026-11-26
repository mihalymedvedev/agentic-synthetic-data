"""The training-supervisor experiment, step by step (each step resumable):

  reference  the default recipe on data seed 0, train seeds 0 and 1, with D_dev curves: both
             tuners' reference and false-alarm limit, charged to neither budget
  random     the baseline tuner: configs drawn from the agent's space (tune/space.py) until the
             budget is spent, then the selection rule (best D_dev AP within the limit)
  final      each tuner's submitted recipe on data seeds 1 and 2 (retrained, D_dev and D_test),
             and its data-seed-0 run scored on D_test
  report     reports/tune.md and reports/tune_runs.png

The agent itself runs as a Claude Code session with the asd-tune MCP server
(prompts/tune_agent.md); it writes runs/tune/agent/final.json and report.md.

Usage: uv run python scripts/tune_run.py reference|random|final|report [--budget-steps 8000]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from agentic_synth.config import REPORTS_DIR, RUNS_DIR
from agentic_synth.tune import runner, space

BUDGET = 8000
MARGIN = 3.0
ARMS = ("agent", "random")
SEEDS = (0, 1, 2)


def log(msg: str) -> None:
    print(f"[tune] {msg}", flush=True)


def step_reference() -> None:
    arm = runner.Arm("reference")
    for ts in (0, 1):
        rid = f"ref{ts}"
        if (arm.dir / rid / "result.json").exists():
            log(f"{rid}: done, skipped")
            continue
        if (arm.dir / rid).exists():
            shutil.rmtree(arm.dir / rid)  # cut off before its result: start again
        run = arm.start({}, train_seed=ts, note="default recipe", charged=False, run_id=rid)
        log(f"{rid}: {arm.wait(run)}")


def step_random(budget: int, seed: int) -> None:
    arm = runner.Arm("random", budget)
    if (arm.dir / "final.json").exists():
        log("random: done, skipped")
        return
    if arm.active() is not None:
        arm.wait(arm.active())
    rng = random.Random(seed)
    k = 0
    while True:
        cfg = space.sample(rng)
        k += 1
        if k <= len(arm.runs()):
            continue  # drawn and run before a restart
        per = space.plan(cfg, len(runner.train_list(cfg, 0))).per_epoch
        left = arm.left()
        if space.plan(cfg, len(runner.train_list(cfg, 0))).steps > left:
            fit = left // per * per
            if fit < space.SPACE["steps"].low:
                break
            cfg["steps"] = fit
        run = arm.start(cfg, note=f"draw {k}")
        log(f"random {run.run_id} ({space.diff(cfg)}): {arm.wait(run)}, {arm.left()} left")
    limit = runner.fa_limit(margin=MARGIN)
    cands = [(r, r.result) for a in (arm, runner.Arm("reference")) for r in a.runs()
             if r.result and "dev" in r.result]  # fmt: skip
    best = runner.pick([res | {"_run": r} for r, res in cands], limit)
    r = best["_run"]
    final = {"arm": "random", "run_id": r.run_id, "source_arm": r.spec["arm"],
             "config": r.spec["config"], "train_seed": r.spec["train_seed"],
             "stop_epoch": best["epochs_done"] if best["state"] == "stopped" else None,
             "dev": best["dev"], "steps_spent": arm.spent()}  # fmt: skip
    (arm.dir / "final.json").write_text(json.dumps(final, indent=1))
    log(f"random picks {r.run_id}: D_dev {best['dev']['mean']:.1f}, FA {best['dev']['fa']:.1f}")


def step_final() -> None:
    from agentic_synth.tune.worker import score

    out = runner.Arm("final")
    for name in ARMS:
        f = runner.TUNE_DIR / name / "final.json"
        if not f.exists():
            log(f"{name}: no final.json, skipped")
            continue
        fin = json.loads(f.read_text())
        src = runner.Arm(fin["source_arm"]).run(fin["run_id"])
        d0 = out.dir / f"{name}_d0"
        if not (d0 / "result.json").exists():
            d0.mkdir(parents=True, exist_ok=True)
            spec = src.spec | {"arm": "final", "run_id": d0.name, "source": fin["run_id"]}
            (d0 / "spec.json").write_text(json.dumps(spec, indent=1))
            res = src.result | {"test": score(Path(src.result["weights"]), "test", f"{d0.name}")}
            (d0 / "result.json").write_text(json.dumps(res, indent=1))
            log(f"{d0.name}: D_test {res['test']['mean']:.1f}")
        for ds in SEEDS[1:]:
            rid = f"{name}_d{ds}"
            if (out.dir / rid / "result.json").exists():
                continue
            if (out.dir / rid).exists():
                shutil.rmtree(out.dir / rid)
            run = out.start(fin["config"], train_seed=fin["train_seed"], curves=False,
                            stop_epoch=fin["stop_epoch"], data_seed=ds,
                            eval_splits=("dev", "test"), charged=False, run_id=rid,
                            note=f"{name}'s recipe, data seed {ds}")  # fmt: skip
            log(f"{rid}: {out.wait(run)}")


# --- report ---------------------------------------------------------------------------------

BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#d9822b", "#898781", "#0b0b0b", "#52514e"
GRID, SURFACE, AXIS = "#e1e0d9", "#fcfcfb", "#c3c2b7"
KEYS = (("mean", "AP"), ("bear", "bear AP"), ("panda", "panda AP"),
        ("fa", "look-alikes with a detection, %"), ("missed", "missed, %"))  # fmt: skip


def default_runs() -> dict[int, dict]:
    """The default recipe on each data seed: Experiment B's arm real50_neg (bears_run.py)."""
    from agentic_synth.detector.bears_eval import rates

    out = {}
    for ds in SEEDS:
        f = RUNS_DIR / "bears" / f"bears_real50_neg_s{ds}.json"
        if f.exists():
            r = json.loads(f.read_text())
            out[ds] = {sp: {c: 100 * v for c, v in r[sp].items()}
                       | {"mean": 50 * sum(r[sp].values())} | rates(r[f"{sp}_confusion"])
                       for sp in ("dev", "test")}  # fmt: skip
    return out


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def chart(limit: float, finals: dict, rows: dict) -> None:
    """Left: every tuning run, D_dev AP against look-alike false alarms, with the limit. Right:
    D_test AP of the default and of each pick on the three data seeds (lines join a data seed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"reference": GRAY, "agent": BLUE, "random": ORANGE}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
    for name in ("reference", *ARMS):
        pts = [(r.run_id, r.result["dev"]) for r in runner.Arm(name).runs()
               if r.result and "dev" in r.result]  # fmt: skip
        if not pts:
            continue
        a1.plot([d["fa"] for _, d in pts], [d["mean"] for _, d in pts], "o", markersize=8,
                color=colors[name], markeredgecolor=SURFACE, markeredgewidth=2,
                label="default recipe" if name == "reference" else name)  # fmt: skip
        for n, fin in finals.items():
            if fin["source_arm"] == name:
                d = fin["dev"]
                a1.annotate(f"{n}'s pick", (d["fa"], d["mean"]), xytext=(-8, 0),
                            textcoords="offset points", color=INK, fontsize=9, ha="right",
                            va="center")  # fmt: skip
    a1.axvline(limit, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    a1.annotate(f"false-alarm limit {limit:.1f}%", (limit, 0), xycoords=("data", "axes fraction"),
                xytext=(5, 4), textcoords="offset points", color=INK2, fontsize=9)  # fmt: skip
    a1.set_xlim(left=min(4.0, a1.get_xlim()[0]))
    _style(a1)
    a1.set_xlabel("D_dev look-alikes with a detection, %", color=INK2, fontsize=9)
    a1.set_ylabel("D_dev AP", color=INK2, fontsize=9)
    a1.set_title("Every tuning run (data seed 0)", color=INK, fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=9, loc="lower right")

    labels = list(rows)
    seeds = sorted({ds for by in rows.values() for ds in by})
    for ds in seeds:
        ys = [rows[lab][ds]["test"]["mean"] if ds in rows[lab] else None for lab in labels]
        xs = [i for i, y in enumerate(ys) if y is not None]
        a2.plot(xs, [ys[i] for i in xs], color=GRID, linewidth=1.5, zorder=1)
    for i, lab in enumerate(labels):
        ys = [by["test"]["mean"] for by in rows[lab].values() if "test" in by]
        c = colors["reference"] if i == 0 else colors[lab.split("'")[0]]
        a2.plot([i] * len(ys), ys, "o", markersize=8, color=c, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=2)  # fmt: skip
        if ys:
            m = sum(ys) / len(ys)
            a2.plot([i - 0.22, i + 0.22], [m, m], color=c, linewidth=2, zorder=2)
            a2.annotate(f"{m:.1f}", (i + 0.22, m), xytext=(4, 0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")  # fmt: skip
    a2.set_xticks(range(len(labels)), [lab.replace(" ", "\n", 1) if lab != "default recipe"
                                       else "default\nrecipe" for lab in labels])  # fmt: skip
    a2.set_xlim(-0.5, len(labels) - 0.3)
    _style(a2)
    a2.set_ylabel("D_test AP", color=INK2, fontsize=9)
    a2.set_title("Held-out test, data seeds 0-2", color=INK, fontsize=10, loc="left")
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "tune_runs.png", dpi=160, facecolor=SURFACE)


def agg(v: list[float], signed: bool = False) -> str:
    if not v:
        return "-"
    f = "{:+.1f}" if signed else "{:.1f}"
    m = f.format(sum(v) / len(v))
    return m if len(v) == 1 else f"{m} ({f.format(min(v))} … {f.format(max(v))})"


def step_report() -> None:
    limit = runner.fa_limit(margin=MARGIN)
    lines = ["# Training supervisor: an agent tunes the bear/panda recipe", "",
             f"Budget {BUDGET} optimizer steps per tuner; D_dev only while tuning; selection: "
             f"best D_dev AP with look-alike false alarms at most {limit:.1f}% (the default "
             f"recipe's {limit - MARGIN:.1f}% + {MARGIN:g}). Data seed 0 while tuning.", "",
             "## Every run on D_dev", "",
             "| tuner | run | config (changes from the default) | seed | steps | state | "
             "D_dev AP | bear | panda | false alarms % | missed % |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name in ("reference", *ARMS):
        for r in runner.Arm(name).runs():
            res, sp = r.result or {}, r.spec
            dev = res.get("dev")
            cells = (" | ".join(f"{dev[k]:.1f}" for k, _ in KEYS) if dev
                     else " | ".join("-" for _ in KEYS))  # fmt: skip
            cfg = ", ".join(f"{k}={v}" for k, v in space.diff(sp["config"]).items()) or "default"
            steps = f"{r.steps_done()}/{sp['planned_steps']}"
            lines.append(f"| {name} | {r.run_id} | {cfg} | {sp['train_seed']} | {steps} | "
                         f"{r.state()} | {cells} |")  # fmt: skip
    finals = {n: json.loads(f.read_text()) for n in ARMS
              if (f := runner.TUNE_DIR / n / "final.json").exists()}  # fmt: skip
    lines += ["", "## Picks", ""]
    for n, fin in finals.items():
        cfg = ", ".join(f"{k}={v}" for k, v in space.diff(fin["config"]).items()) or "default"
        stop = f", stopped at epoch {fin['stop_epoch']}" if fin["stop_epoch"] else ""
        dev = fin["dev"]
        line = (f"- **{n}**: {fin['run_id']} ({cfg}{stop}); D_dev {dev['mean']:.1f}, "
                f"false alarms {dev['fa']:.1f}%; {fin['steps_spent']} steps.")  # fmt: skip
        if fin["source_arm"] == "reference":
            own = [r.result for r in runner.Arm(n).runs() if r.result and "dev" in r.result]
            over = sum(r["dev"]["fa"] > limit for r in own)
            line += (f" {over} of its {len(own)} runs were over the false-alarm limit, so it "
                     "falls back to a reference run: its pick is the default recipe, and its "
                     "retrains show how much retraining alone moves the result.")  # fmt: skip
        lines.append(line)
    default = default_runs()
    rows = {"default recipe": {ds: v for ds, v in default.items()}}
    for n in finals:
        rows[f"{n}'s pick"] = {}
        for ds in SEEDS:
            f = runner.TUNE_DIR / "final" / f"{n}_d{ds}" / "result.json"
            if f.exists():
                rows[f"{n}'s pick"][ds] = json.loads(f.read_text())
    for split in ("test", "dev"):
        lines += ["", f"## D_{split}, data seeds 0, 1, 2 (mean, range)", "",
                  "| recipe | seeds | " + " | ".join(lab for _, lab in KEYS) + " |",
                  "|---|---|" + "---|" * len(KEYS)]  # fmt: skip
        for label, by in rows.items():
            ok = {ds: r[split] for ds, r in by.items() if split in r}
            cells = " | ".join(agg([v[k] for v in ok.values()]) for k, _ in KEYS)
            lines.append(f"| {label} | {len(ok)} | {cells} |")
        lines += ["", "Paired change from the default recipe, same data seed:", "",
                  "| recipe | seeds | " + " | ".join(lab for _, lab in KEYS) + " |",
                  "|---|---|" + "---|" * len(KEYS)]  # fmt: skip
        for label, by in list(rows.items())[1:]:
            ds_ok = [ds for ds in by if split in by[ds] and ds in default]
            lines.append(f"| {label} | {len(ds_ok)} | " + " | ".join(
                agg([by[ds][split][k] - default[ds][split][k] for ds in ds_ok], True)
                for k, _ in KEYS) + " |")  # fmt: skip
    calls = runner.TUNE_DIR / "agent" / "calls.jsonl"
    if calls.exists():
        c = [json.loads(x) for x in calls.read_text().splitlines()]
        hours = (c[-1]["t"] - c[0]["t"]) / 3600
        lines += ["", f"The agent made {len(c)} tool calls over {hours:.1f} h "
                  f"({sum(x['error'] for x in c)} refused). Its own report: "
                  "[tune_agent_report.md](tune_agent_report.md)."]  # fmt: skip
        rep = runner.TUNE_DIR / "agent" / "report.md"
        if rep.exists():
            shutil.copy(rep, REPORTS_DIR / "tune_agent_report.md")
    lines += ["", "![every tuning run on D_dev, and the picks on D_test](tune_runs.png)"]
    chart(limit, finals, rows)
    (REPORTS_DIR / "tune.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["reference", "random", "final", "report"])
    p.add_argument("--budget-steps", type=int, default=BUDGET)
    p.add_argument("--seed", type=int, default=0, help="random search draws")
    args = p.parse_args()
    {"reference": step_reference, "random": lambda: step_random(args.budget_steps, args.seed),
     "final": step_final, "report": step_report}[args.step]()  # fmt: skip


if __name__ == "__main__":
    main()
