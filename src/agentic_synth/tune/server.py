"""MCP server for a training-supervisor agent: it tunes and watches the bear/panda detector's
training under a budget of optimizer steps.

Tools: get_task, start_training, watch, stop_training, list_runs, submit_final. One training at a
time runs in its own process (tune/worker.py); the agent sees the losses and a D_dev curve while
it trains and may stop it early, which returns the unused steps to the budget. Only D_dev is
reachable; the chosen recipe is retrained on data seeds 0, 1, 2 and scored on D_test afterwards,
next to the default recipe and a random search with the same budget (scripts/tune_run.py final).

Usage: uv run asd-tune --arm agent --budget-steps 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agentic_synth import tool_log
from agentic_synth.config import run_registry
from agentic_synth.data.bears import photos, set_counts
from agentic_synth.tune import runner, space

REFERENCE = "reference"
FA_MARGIN = 3.0  # points of D_dev false-alarm rate over the default recipe's
MAX_WAIT_MIN = 20.0
REF_WAIT_MIN = 60.0  # get_task waits this long for the reference runs (scripts/tune_queue.sh)
READY = "reference_ready"  # written by the queue once both reference runs are done
SEC_PER_STEP = 1.0  # measured: 1000 steps of the default recipe take ~17 min on the M3 Max

INSTRUCTIONS = (
    "Tools to tune and supervise the training of a 2-class detector (bear, panda; YOLO26n "
    "fine-tuned from a COCO-style base detector). Start with get_task: it has the goal, the "
    "budget in optimizer steps, every knob you may change, and the default recipe's results. "
    "One training runs at a time (about 1 s per step). watch shows its losses and D_dev curve; "
    "stop_training ends it early and gives the unused steps back. Finish with submit_final."
)


def fmt_config(config: dict) -> str:
    d = space.diff(config)
    return ", ".join(f"{k}={v}" for k, v in d.items()) if d else "default"


def fmt_score(r: dict | None) -> str:
    if not r:
        return "- | - | - | - | - | -"
    return (
        f"{r['mean']:.1f} | {r['bear']:.1f} | {r['panda']:.1f} | {r['fa']:.1f} | "
        f"{r['missed']:.1f} | {r['p2b']:.1f}"
    )


SCORE_HEAD = "dev AP | bear AP | panda AP | false alarms % | missed % | panda→bear %"


# The tools, in the order the server lists them: Session's methods of these names.
TOOLS = ("get_task", "start_training", "watch", "stop_training", "list_runs", "submit_final")


@dataclass
class Session:
    """The supervisor's session with the server: the server's settings and the tools. A tool is
    the method of its name (TOOLS), and its docstring is the description the agent reads, as it
    stands here: its wording, line breaks and indentation are part of the tool surface the run
    had. What the session has done so far is on disk, in its arm's runs."""

    arm: runner.Arm
    ref: runner.Arm  # the default recipe's reference runs
    budget_steps: int
    data_seed: int
    fa_margin: float
    root: Path
    python: str

    def ref_results(self) -> list[tuple[str, dict]]:
        return [(r.run_id, r.result) for r in self.ref.runs() if r.result and "dev" in r.result]

    def fa_limit(self) -> float:
        limit = runner.fa_limit(self.root, self.fa_margin)
        if limit is None:
            raise ToolError("the reference runs of the default recipe are missing")
        return limit

    def final_file(self) -> Path:
        return self.arm.dir / "final.json"

    def ready(self) -> bool:
        return (self.root / READY).exists()

    def find(self, run_id: str) -> runner.Run:
        for a in (self.arm, self.ref):
            try:
                return a.run(run_id)
            except KeyError:
                continue
        raise ToolError(f"unknown run_id {run_id!r}; list_runs shows them")

    def budget_line(self) -> str:
        active = self.arm.active()
        tail = f"; {active.run_id} is training" if active else ""
        spent, left = self.arm.spent(), self.arm.left()
        return f"Budget: {spent} of {self.budget_steps} steps used, {left} left{tail}."

    def status(self, run: runner.Run) -> str:
        spec, res = run.spec, run.result
        prog = run.progress()
        epochs = [p for p in prog if p["kind"] == "epoch"]
        dev = [p for p in prog if p["kind"] == "dev"]
        state = run.state()
        lines = [
            f"Run {run.run_id} ({fmt_config(spec['config'])}, train_seed "
            f"{spec['train_seed']}): {state}."
        ]
        done = epochs[-1]["epoch"] if epochs else 0
        lines.append(
            f"Epoch {done} of {spec['epochs']} ({done * spec['per_epoch']} of "
            f"{spec['epochs'] * spec['per_epoch']} planned steps, {spec['per_epoch']} "
            f"per epoch)."
        )
        if state == "running" and epochs:
            per = epochs[-1]["minutes"] / done
            eta = per * (spec["epochs"] - done) + 1.5
            lines.append(
                f"{epochs[-1]['minutes']:.1f} min so far; about {eta:.0f} min to go "
                "including the D_dev evaluation."
            )
        if epochs:
            lines += [
                "",
                "Training loss (mean over the epoch) and learning rate, last epochs:",
                "epoch | step | lr | " + " | ".join(epochs[-1]["loss"]),
            ]
            for p in epochs[-4:]:
                lines.append(
                    f"{p['epoch']} | {p['step']} | {p['lr']:.2e} | "
                    + " | ".join(f"{v:.3f}" for v in p["loss"].values())
                )
        if dev:
            lines += [
                "",
                "D_dev AP50-95 x 100 during training (EMA weights):",
                "step | mean | bear | panda",
            ]
            lines += [
                f"{p['step']} | {p['mean']:.1f} | {p['bear']:.1f} | {p['panda']:.1f}" for p in dev
            ]
        if res and "dev" in res:
            lines += [
                "",
                f"Final D_dev result of last.pt ({res['steps_done']} steps, "
                f"{res['train_min']:.0f} min training):",
                SCORE_HEAD,
                fmt_score(res["dev"]),
            ]
        elif res:
            lines += ["", f"The run failed: {res.get('error', '?')}"]
        elif state == "failed":
            lines += ["", "The worker process ended without a result."]
        return "\n".join(lines)

    def get_task(self) -> str:
        """The goal, the rules, the budget, every knob with its range and default, and the default
        recipe's D_dev results. Read this first. If the default recipe's reference runs are still
        training, it waits for them (up to an hour)."""
        seed, fa_margin, budget_steps = self.data_seed, self.fa_margin, self.budget_steps
        deadline = time.time() + REF_WAIT_MIN * 60
        while not self.ready():
            if time.time() > deadline:
                raise ToolError("the reference runs are not ready yet; call get_task again")
            time.sleep(20)
        refs = self.ref_results()
        # the sets' sizes as the builds' manifests and the run registry have them, not typed in
        per = runner.N_REAL
        real = set_counts(f"real_n{per}_s{seed}")["images"]
        bg = set_counts(f"neg_s{seed}")["images"]  # the look-alike photos, with no box
        generated = run_registry()
        synth, more = generated.start_set, generated.by_hand
        n, pos, box, neg = photos("dev")
        knobs = "\n".join(f"- {k}: {kn.describe()}" for k, kn in space.SPACE.items())
        ref_rows = "\n".join(
            f"{rid} | default | {r['steps_done']} | {fmt_score(r['dev'])}" for rid, r in refs
        )
        means = [r["dev"]["mean"] for _, r in refs]
        spread = (
            f"The two seeds differ by {max(means) - min(means):.1f} points of D_dev AP: "
            "that is the noise of a single training."
            if len(means) > 1
            else ""
        )
        return f"""# Task: tune the training recipe of a bear/panda detector

A YOLO26n detector is fine-tuned from a COCO-trained base detector (it knows COCO's bear, not
panda) into a new 2-class detector: bear, panda. Training data (fixed, data seed {seed}): {per}
real Open Images photos per class ({real} images), {bg} real photos of look-alike animals without a
box, {synth} synthetic bear/panda images (FLUX layout mode), and optionally {more} synthetic
look-alikes (red panda, raccoon, skunk, cow, teddy bear toy, dog, cat; no box) and {more} more
synthetic bears and pandas. Batch 32, image size 640, Apple M3 Max (MPS).

**Goal:** the best D_dev AP50-95 (mean of bear and panda, x 100) for a recipe, under one
constraint: the share of D_dev's look-alike images (no bear or panda; {neg} images) on which the
detector fires at confidence 0.25 must stay at or below **{self.fa_limit():.1f}%** (the default
recipe's rate plus {fa_margin:g} points). D_dev has {pos} images with {box} bears and pandas.

**How it is judged:** you submit one run. Its recipe (the config, and the epoch you stopped it
at, if you did) is then retrained on data seeds 0, 1 and 2 and scored on a held-out D_test that
no tool can reach. It is compared with the default recipe and with a random search that gets the
same budget, the same knobs and the same selection rule. So a recipe that only fits D_dev's {n}
images, or one lucky seed, will not hold up.

**Budget:** {budget_steps} optimizer steps in total, over all your trainings. A run is charged
the steps it actually trained: stopping a run early returns the rest. One training at a time;
1000 steps take about 17 minutes, plus about 1.5 minutes for the D_dev evaluation.

**Knobs** (start_training takes any subset as `config`; the rest stay at the default):
{knobs}

train_seed (0-9, default 0) changes the batch order and augmentation only; repeating a config
with another seed shows how much of a difference is noise.

**Default recipe on D_dev** (not charged to your budget; {fa_margin:g}-point slack included in
the limit above):
run | config | steps | {SCORE_HEAD}
{ref_rows}
{spread}

While a run trains, watch shows its training losses per epoch and a D_dev AP curve every ~100
steps (from the EMA weights Ultralytics validates). The final result of a run is always last.pt
at the step it ended. Submit with submit_final(run_id, report); the report should say what you
tried, what you learned, and why you trust the submitted recipe. {self.budget_line()}"""

    def start_training(
        self, config: dict[str, Any] | None = None, train_seed: int = 0, note: str = ""
    ) -> str:
        """Start one training (returns at once). config: the knobs to change, e.g.
        {"lr0": 0.003, "steps": 1500}; omitted knobs keep the default. train_seed: 0-9. note: why
        you run it, for the log. Refused while another run trains or if the plan needs more steps
        than are left."""
        if self.final_file().exists():
            raise ToolError("the final run was already submitted")
        if not self.ready():
            raise ToolError("the reference runs are still training; call get_task first")
        if not 0 <= train_seed <= 9:
            raise ToolError("train_seed must be 0-9")
        run = self.arm.start(config or {}, train_seed=train_seed, note=note, python=self.python)
        s = run.spec
        est = s["planned_steps"] * SEC_PER_STEP / 60 + 1.5
        return (
            f"Started {run.run_id}: {fmt_config(s['config'])}, train_seed {train_seed}. "
            f"{s['epochs']} epochs x {s['per_epoch']} steps = {s['planned_steps']} steps "
            f"({s['n_images']} training images), about {est:.0f} min with the evaluation. "
            f"D_dev curve every {s['val_every_epochs']} epochs. {self.budget_line()}"
        )

    def watch(self, run_id: str = "", max_minutes: float = 5.0) -> str:
        """Wait until the run ends or max_minutes pass (1-20), then report its progress: epoch,
        losses, learning rate, the D_dev curve so far and, when done, its D_dev result.
        run_id: empty for the run that is training (or the latest one)."""
        if run_id:
            run = self.find(run_id)
        else:
            run = self.arm.active() or (self.arm.runs()[-1] if self.arm.runs() else None)
            if run is None:
                raise ToolError("no run yet; start_training first")
        minutes = min(max(max_minutes, 0.0), MAX_WAIT_MIN)
        self.arm.wait(run, timeout_s=minutes * 60, poll_s=5.0)
        return self.status(run) + "\n\n" + self.budget_line()

    def stop_training(self, run_id: str, reason: str = "") -> str:
        """Stop a run at the end of its current epoch; last.pt at that step is then evaluated on
        D_dev (about 1.5 min). The steps it did not train go back to the budget. reason: for the
        log."""
        run = self.find(run_id)
        if run.spec["arm"] != self.arm.name:
            raise ToolError("only your own runs can be stopped")
        if run.result is not None or not run.alive():
            raise ToolError(f"{run_id} is not training ({run.state()})")
        run.request_stop()
        return (
            f"{run_id} will stop after its current epoch; watch('{run_id}') returns its "
            f"result. {self.budget_line()}"
        )

    def list_runs(self) -> str:
        """Every run so far, the default recipe's reference runs included: what changed from
        the default, steps, and the D_dev results. ok: within the false-alarm limit."""
        limit = self.fa_limit()
        lines = [
            f"False-alarm limit {limit:.1f}%.",
            f"run | state | config | seed | steps | {SCORE_HEAD} | ok | note",
        ]
        for r in [*self.ref.runs(), *self.arm.runs()]:
            res, spec = r.result, r.spec
            dev = res.get("dev") if res else None
            ok = "-" if not dev else ("yes" if dev["fa"] <= limit else "no")
            steps = f"{r.steps_done()}/{spec['planned_steps']}"
            lines.append(
                f"{r.run_id} | {r.state()} | {fmt_config(spec['config'])} | "
                f"{spec['train_seed']} | {steps} | {fmt_score(dev)} | {ok} | "
                f"{spec.get('note', '')}"
            )
        return "\n".join(lines) + "\n\n" + self.budget_line()

    def submit_final(self, run_id: str, report: str) -> str:
        """Submit the run whose recipe you trust most (one of yours or a reference run), with a
        report in Markdown: what you tried, what you learned, why this recipe. Can be done once;
        no training can start after it."""
        if self.final_file().exists():
            raise ToolError("already submitted")
        run = self.find(run_id)
        res = run.result
        if not res or "dev" not in res:
            raise ToolError(f"{run_id} has no D_dev result ({run.state()})")
        if res["dev"]["fa"] > self.fa_limit():
            raise ToolError(
                f"{run_id} is over the false-alarm limit ({res['dev']['fa']:.1f}% > "
                f"{self.fa_limit():.1f}%)"
            )
        if self.arm.active() is not None:
            raise ToolError(f"{self.arm.active().run_id} is still training; stop it or wait")
        spec = run.spec
        final = {
            "arm": self.arm.name,
            "run_id": run_id,
            "source_arm": spec["arm"],
            "config": spec["config"],
            "train_seed": spec["train_seed"],
            "stop_epoch": res["epochs_done"] if res["state"] == "stopped" else None,
            "dev": res["dev"],
            "steps_spent": self.arm.spent(),
            "time": time.time(),
        }
        self.final_file().write_text(json.dumps(final, indent=1))
        (self.arm.dir / "report.md").write_text(report.strip() + "\n")
        return (
            f"Submitted {run_id} ({fmt_config(spec['config'])}). Thank you; the recipe will "
            "be retrained on three data seeds and scored on D_test."
        )


def build_server(
    arm_name: str = "agent",
    budget_steps: int = 8000,
    data_seed: int = 0,
    fa_margin: float = FA_MARGIN,
    root: Path = runner.TUNE_DIR,
    python: str = sys.executable,
) -> MCPServer:
    arm = runner.Arm(arm_name, budget_steps, data_seed, root)
    ref = runner.Arm(REFERENCE, None, data_seed, root)
    s = Session(arm, ref, budget_steps, data_seed, fa_margin, root, python)
    server = MCPServer(name="asd-tune", instructions=INSTRUCTIONS)
    for name in TOOLS:  # each call is logged; a refused config is a ConfigError, a ValueError
        server.add_tool(tool_log.logged(getattr(s, name), lambda: arm.dir / "calls.jsonl"))
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="MCP server (stdio) for the training supervisor.")
    p.add_argument("--arm", default="agent")
    p.add_argument("--budget-steps", type=int, default=8000)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--fa-margin", type=float, default=FA_MARGIN)
    args = p.parse_args(argv)
    build_server(args.arm, args.budget_steps, args.data_seed, args.fa_margin).run("stdio")


if __name__ == "__main__":
    main()
