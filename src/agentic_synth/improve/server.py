"""MCP server asd-improve: an agent improves the bear/panda detector with generated data.

The agent sees D_dev only, through what a model gets wrong there (numbers and image sheets),
generates image sets (checked by OWLv2), trains the start set plus chosen sets, and submits one
model. Outside the agent (scripts/improve_run.py) its sets are retrained on two other data seeds
and scored on D_test. Two agents (arms a1, a2) run one after another; each waits in get_task for
its gate file, runs/improve/ready_<arm>, which the queue writes (scripts/improve_queue.sh).

A blind-discovery run (blind = true in configs/runs.toml; rounds only) gets BlindSession: the
same tools, but none of them says what is in the photos behind the false alarms. `evaluate` and
`wait` give the false alarms as one number, `show_failures` shows the photos with a number each
and no kind, and the task text names no look-alike. What each shown photo is, by Open Images,
goes to runs/rounds/<arm>/blind/shown.jsonl, which no tool reads out.

Stop rule v2 (stop = 2 in configs/runs.toml; rounds only): one weak round no longer ends the
run. Each round is compared on D_val with the best model so far, and the run ends after two weak
rounds in a row (round_verdict2). The task text and `wait`'s round report say so for these arms;
the tools and their descriptions are the same. Both stop rules, their constants and the submit
rule are in improve/rules.py; this module reads the job folders and words the reports.

Usage (Claude Code, .mcp.json): asd-improve --budget-images 150 --budget-trainings 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agentic_synth import tool_log
from agentic_synth.config import run_registry
from agentic_synth.data.bears import NAMES, photos, set_counts
from agentic_synth.improve import analysis, check
from agentic_synth.improve.jobs import IMPROVE_DIR, ITERS, N_REAL, Arm, Run, result_of
from agentic_synth.improve.rules import BEST_AP, PATIENCE, STOP_AP, STOP_FA, compare, verdicts

# The runs are listed in configs/runs.toml. Free mode: a1, a2 are Claude Code sessions, q1, q2
# the local Qwen agent. Round-based runs (--rounds, runs/rounds): c1, c2 are Claude Code
# sessions, q1-q5 the Qwen agent, w1-w4 the workflow mode (improve/workflow.py).
REGISTRY = run_registry()
ARMS = tuple(r.arm for r in REGISTRY.runs if r.mode == "free")  # the default --arms
REFS = ("start0", "start1")
GATE_WAIT_MIN = 50
MAX_WAIT_MIN = 15
MAX_SET = 60
SEC_PER_IMAGE = {"free": 25, "layout": 45}
TRAIN_MIN = 19
# An arm's image sets get the generation seeds SEED_BASE[arm] + 0, 1, 2, ... An arm that is not
# in the registry has none, and build_server refuses it.
SEED_BASE = REGISTRY.seed_bases()
BLIND_ARMS = REGISTRY.blind_arms()  # the blind-discovery runs: BlindSession's tools
OPEN_ARMS = REGISTRY.open_arms()  # the open-loop runs: OpenSession's
# The blind runs from b11 on (check 3) also get show_photo: the workflow's photos come from the
# server, and the client never reads shown.jsonl. b1-b10 had the tools without it.
PHOTO_ARMS = {r.arm for r in REGISTRY.known if r.blind and r.check >= 3}
PHOTO_PX = 640  # show_photo's photo, as large as the workflow drew it for b1-b10 (LOOK_PX)
ROUND_SEED_OFFSET = 1000  # round-based runs: other generation seeds than the 150-image runs
DATA_SEED = 0  # the real photos the agent's trainings use; the scoring outside it adds 1 and 2
# The stop rules and their constants (STOP_AP, STOP_FA, PATIENCE, BEST_AP) are improve/rules.py's.
# Stop rule v2 is for the arms with stop = 2 in configs/runs.toml; the others have the first.
STOP2_ARMS = REGISTRY.stop2_arms()


def fmt_pct(v: list[int]) -> str:
    return f"{v[0]}/{v[1]} ({100 * v[0] / max(1, v[1]):.0f}%)"


def model_block(name: str, r: dict, by_kind: bool = True) -> str:
    """A model's D_dev results. by_kind=False (a blind run): the false alarms as one number,
    without the breakdown by what Open Images says is in the photos."""
    dev = r["dev"]
    kinds = ", ".join(f"{k} {fmt_pct(v)}" for k, v in dev["fa_by_kind"].items())
    miss = ", ".join(f"{k} {fmt_pct(v)}" for k, v in dev["missed_by"].items() if "," in k)
    mixed = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in dev["mixed"].items())
    return (
        f"## {name}\n"
        f"- AP: mean {dev['mean']:.1f} (bear {dev['bear']:.1f}, panda {dev['panda']:.1f})\n"
        f"- false alarms: {dev['fa']:.1f}% of images without a bear or panda "
        f"({fmt_pct(dev['fa_n'])})" + (f"; by what is in them: {kinds}" if by_kind else "") + "\n"
        f"- missed bears and pandas: {dev['missed']:.1f}% ({fmt_pct(dev['missed_n'])}); "
        f"by class and size: {miss}\n"
        f"- mixed up: {mixed}\n"
    )


def val_line(r: dict) -> str:
    v = r.get("val")
    if not v:
        return ""
    return (
        f"- **D_val** (numbers only; decide on these): AP {v['mean']:.1f}, false alarms "
        f"{v['fa']:.1f}% ({fmt_pct(v['fa_n'])}), missed {v['missed']:.1f}%\n"
    )


def trainings(a: Arm) -> list[Run]:
    """Every training an arm started, oldest first, the failed ones too."""
    return sorted(
        (r for r in a.jobs() if r.spec["kind"] == "train" and r.spec["charged"]),
        key=lambda r: r.spec["started"],
    )


def start_val(a: Arm) -> dict:
    """start0's D_val result, the round-based runs' round 0."""
    return Arm("reference", a.root).job("start0").result["val"]


def round_verdict2(a: Arm, run: Run) -> dict:
    """Stop rule v2 for a round's model, on D_val (rules.verdicts, version 2). The round is
    compared with the best model so far, not with the previous round's: the best
    (rules.best_on_val) of start0 and the earlier rounds' models, so a round that made things
    worse does not lower the bar for the next one. A round that fails the per-round rule against
    it (rules.stop_rule: less than STOP_AP points of AP added and the false alarms cut by less
    than STOP_FA points) is a weak round, and the run stops after PATIENCE weak rounds in a row.
    A failed training is no round.

    round_verdict's keys, with the best model so far as `prev`, and: weak (this round),
    weak_run (the weak rounds in a row that end with this one), best (the best model now, this
    round's among them) and submit (the model to submit if the run ends here: the best of the
    rounds' models, start0 if none is within BEST_AP of start0's AP)."""
    earlier = [r for r in trainings(a) if r.spec["started"] < run.spec["started"]]
    rounds = [r for r in earlier if (r.result or {}).get("state") == "finished"]
    v = verdicts([(r.run_id, r.result["val"]) for r in [*rounds, run]], start_val(a), 2)[-1]
    keys = ("prev", "prev_val", "val", "gain", "cut", "stop", "weak", "weak_run", "best", "submit")
    return {"round": run.spec.get("round", len(earlier) + 1)} | {k: v[k] for k in keys}


def round_verdict(a: Arm, run: Run) -> dict:
    """A round's model against the previous round's (start0 before round 1) on D_val, and the
    stop rule (improve/rules.py). The `wait` tool words its round report from this, workflow
    mode reads it, and the rounds' report (scripts/rounds_run.py) uses the same rule. For an arm
    with stop rule v2 (STOP2_ARMS): round_verdict2, against the best model so far."""
    if a.name in STOP2_ARMS:
        return round_verdict2(a, run)
    t = [r for r in trainings(a) if r.spec["started"] < run.spec["started"]]
    prev = next((r for r in reversed(t) if (r.result or {}).get("state") == "finished"), None)
    bar = (prev.run_id, prev.result["val"]) if prev else ("start0", start_val(a))
    v = compare(bar, run.result["val"])
    return {
        "round": run.spec.get("round", len(t) + 1),
        "prev": v["prev"],
        "prev_val": v["prev_val"],
        "val": v["val"],
        "gain": v["gain"],
        "cut": v["cut"],
        "stop": v["weak"],  # the first rule: a weak round is the last
    }


# Stop rule v2 in the task text: the two passages of the rounds text (Session.budget_text) that
# are on the stop rule, each from its first words to the words before the next passage, and what
# an arm of STOP2_ARMS reads in their place. The other arms' text is not touched.
STOP2_PASSAGES = (
    (
        "next to the\nprevious round's model.",
        "\n\n**D_val**",
        "next to the\nbest model so far on D_val (start0 before round 1).",
    ),
    (
        "**Stop rule:**",
        "\n\n**Budget:**",
        """**Stop rule:** each round's model is compared on D_val with the best model so far: of
start0 and the earlier rounds' models whose AP is at most {best:g} point below start0's, the one
with the fewest false alarms (of equal ones, the higher AP). A round that adds less than +{ap:g} AP
to it and does not cut its false alarms by {fa:g} points or more is a weak round. One weak round
does not end the run: after {patience} weak rounds in a row, stop and submit. Otherwise go on, up
to {rounds} rounds.

**What to submit:** not the last model as such: the round's model with the fewest D_val false
alarms among the rounds' models whose D_val AP is at most {best:g} point below start0's (of equal
ones, the higher AP, then the earlier round), and start0 if no round's model is. The round
report names it when the run ends.""",
    ),
)


# Check v3 (check = 3 in configs/runs.toml): the task text's sentence on the bear and panda
# images, as an arm with that check reads it. The other arms' text is not touched.
CHECK3_FROM = (
    "- Every image is checked. A bear or panda image is kept only if OWLv2 finds the animal, and "
    "its\n  boxes become the labels."
)
CHECK3_TO = """- Every image is checked. A bear or panda set's captions must show a bear (or a giant
  panda) and no other animal; a caption that names another animal is refused. A bear or panda
  image is kept only if OWLv2 finds the animal and the VLM (Qwen3.5-9B) also sees it (a bear
  image: a bear and no giant panda), and its boxes become the labels."""


def check3_text(text: str) -> str:
    """The task text of an arm with check v3: CHECK3_TO in place of CHECK3_FROM."""
    if text.count(CHECK3_FROM) != 1:
        raise RuntimeError("the task text has no sentence on the check for check v3 to replace")
    return text.replace(CHECK3_FROM, CHECK3_TO)


def stop2_text(text: str, rounds: int) -> str:
    """The rounds text of the task with stop rule v2 in place of the first rule."""
    for first, after, new in STOP2_PASSAGES:
        if text.count(first) != 1 or after not in text[text.index(first) :]:
            raise RuntimeError("the task text has no place for stop rule v2")
        i = text.index(first)
        new = new.format(best=BEST_AP, ap=STOP_AP, fa=STOP_FA, patience=PATIENCE, rounds=rounds)
        text = text[:i] + new + text[text.index(after, i) :]
    return text


INSTRUCTIONS = (
    "Improve a bear/panda detector with generated training data. Call get_task first, with the "
    "arm your instructions name."
)
# The tools, in the order the server lists them: Session's methods of these names.
TOOLS = (
    "get_task",
    "evaluate",
    "show_failures",
    "generate_images",
    "show_images",
    "train",
    "wait",
    "status",
    "submit_final",
)


@dataclass
class Session:
    """One agent's session with the server: the server's settings, what the session has done so
    far, and the tools. A tool is the method of its name (TOOLS), and its docstring is the
    description the agent reads, as it stands here: its wording, line breaks and indentation are
    part of the tool surface the runs had."""

    budget_images: int
    budget_trainings: int
    root: Path
    python: str
    iters: int
    arms: tuple[str, ...]
    gate_wait_s: float
    rounds: int
    round_images: int
    asked: str | None = None  # the arm get_task was called with, which names the log
    opened: str | None = None  # the same once its gate is open: the other tools need it
    unreported: str | None = None  # the job started last, until `wait` has said how it ended
    n_sheet: int = 0
    last_sheet: str | None = None  # the sheet the tool call that runs has saved
    # the animal the texts give as an example of a look-alike's name (BlindSession: another)
    example: ClassVar[str] = check.EXAMPLE

    def block(self, name: str, r: dict) -> str:
        """A model's D_dev results, as `evaluate` and `wait` word them."""
        return model_block(name, r)

    def arm(self) -> Arm:
        if self.opened is None:
            if self.asked is not None:
                raise ToolError("your run is not open yet; call get_task again")
            raise ToolError("call get_task first, with the arm your instructions name")
        return Arm(self.opened, self.root, self.budget_images, self.budget_trainings)

    def calls_path(self) -> Path:
        d = self.root / (self.opened or self.asked or "unassigned")
        d.mkdir(parents=True, exist_ok=True)
        return d / "calls.jsonl"

    def take_sheet(self) -> dict:
        """For the call log: the sheet the call saved, if any; the next call starts with none."""
        sheet, self.last_sheet = self.last_sheet, None
        return {"sheet": sheet}

    def job(self, job_id: str) -> Run:
        """One of the arm's jobs, an image set or a model, by the id the agent gives. A
        ToolError that says so for an id that is no job: once the agent got the bare id back,
        in quotes, the text of the KeyError."""
        try:
            return self.arm().job(job_id)
        except KeyError:
            raise ToolError(f"no job {job_id}; status lists your image sets and models") from None

    def get_model(self, name: str) -> tuple[Run, dict]:
        """A finished training (or reference) with its D_dev predictions."""
        a = self.arm()  # the start models too are shown only once the run is open
        if name in REFS:
            run = Arm("reference", self.root).job(name)
        else:
            try:
                run = a.job(name)
            except KeyError:
                raise ToolError(f"unknown model {name!r}; status lists them") from None
            if run.spec["kind"] != "train":
                raise ToolError(f"{name} is an image set, not a model")
        res = run.result
        if not res or res.get("state") != "finished" or "dev" not in res:
            raise ToolError(f"{name} has no D_dev result (state: {run.state()})")
        return run, res

    def save_sheet(self, png: bytes, label: str) -> Image:
        self.n_sheet += 1
        d = self.root / self.opened / "sheets"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.n_sheet:03d}_{label}.png"
        path.write_bytes(png)
        self.last_sheet = str(path)
        return Image(data=png, format="png")

    def budget_line(self) -> str:
        a = self.arm()
        return (
            f"Budget: {a.images_used()} of {self.budget_images} images and "
            f"{a.trainings_used()} of {self.budget_trainings} trainings used."
        )

    def ended_unreported(self, a: Arm) -> Run | None:
        """For `wait` with no job id when no job runs: a job that has ended since the agent last
        heard of it, so that its report is not lost behind "No job is running". The job this
        session started last, if `wait` has not reported its end yet; else a job whose worker
        died without a result, the newest one: result_of gives it its failed result, so it is
        reported once."""
        if self.unreported:
            try:
                return a.job(self.unreported)
            except KeyError:  # its folder is gone
                self.unreported = None
        died = [r for r in a.jobs() if r.result is None]  # no job runs: these have no worker
        return max(died, key=lambda r: r.spec["started"], default=None)

    def round_report(self, a: Arm, run: Run) -> str:
        """This round's model against the previous round's (start0 before round 1), on D_val.
        With stop rule v2 (STOP2_ARMS): against the best model so far, in round_report2's
        words."""
        rv = round_verdict(a, run)
        k, pname, pv, v = rv["round"], rv["prev"], rv["prev_val"], rv["val"]
        gain, cut = rv["gain"], rv["cut"]
        out = (
            f"**Round {k} on D_val** ({pname} → {run.run_id}): AP {pv['mean']:.1f} → "
            f"{v['mean']:.1f} ({gain:+.1f}); false alarms {pv['fa']:.1f}% → {v['fa']:.1f}% "
            f"({-cut:+.1f} points).\n"
        )
        if "weak_run" in rv:
            return out + self.round_report2(rv)
        if rv["stop"]:
            out += (
                f"The stop rule is met: this round added less than +{STOP_AP:g} AP and cut "
                f"false alarms by less than {STOP_FA:g} points. Submit."
            )
        elif k >= self.rounds:
            out += "That was the last round: submit."
        else:
            out += f"The stop rule is not met; {self.rounds - k} rounds are left."
        return out

    def round_report2(self, rv: dict) -> str:
        """Stop rule v2's words on a round, after the round's line on D_val (round_verdict2)."""
        left = self.rounds - rv["round"]
        weak = (
            f"it added less than +{STOP_AP:g} AP to the best model so far ({rv['prev']}) and "
            f"cut its false alarms by less than {STOP_FA:g} points"
        )
        submit = f"Submit {rv['submit']}: " + (
            f"no round's model is within {BEST_AP:g} AP of start0 on D_val."
            if rv["submit"] == "start0"
            else f"the fewest D_val false alarms among the rounds' models within {BEST_AP:g} AP "
            "of start0."
        )
        if rv["stop"]:
            return f"The stop rule is met: weak round {rv['weak_run']} in a row ({weak}). {submit}"
        if left <= 0:
            return f"That was the last round. {submit}"
        best = f"The best model on D_val so far: {rv['best']}."
        if rv["weak"]:
            return (
                f"A weak round: {weak}. The stop rule is not met: it takes {PATIENCE} weak "
                f"rounds in a row; {left} rounds are left. {best}"
            )
        return f"The stop rule is not met; {left} rounds are left. {best}"

    def ref_text(self) -> str:
        rows = []
        for rid in REFS:
            r = Arm("reference", self.root).job(rid).result
            rows.append((rid, r["dev"]))
        means, fas = [d["mean"] for _, d in rows], [d["fa"] for _, d in rows]
        table = "\n".join(
            f"| {rid} | {d['mean']:.1f} | {d['bear']:.1f} | {d['panda']:.1f} | "
            f"{d['fa']:.1f}% | {d['missed']:.1f}% |"
            for rid, d in rows
        )
        out = (
            "| model | AP | bear | panda | false alarms | missed |\n|---|---|---|---|---|---|\n"
            f"{table}\n\nThe two training seeds differ by {max(means) - min(means):.1f} points "
            f"of AP and {max(fas) - min(fas):.1f} points of false alarms: that is the noise of "
            "one training on D_dev."
        )
        if self.rounds:
            vals = [(rid, Arm("reference", self.root).job(rid).result["val"]) for rid in REFS]
            vm, vf = [v["mean"] for _, v in vals], [v["fa"] for _, v in vals]
            out += (
                "\n\nOn D_val:\n\n| model | AP | false alarms | missed |\n|---|---|---|---|\n"
                + "\n".join(
                    f"| {rid} | {v['mean']:.1f} | {v['fa']:.1f}% | {v['missed']:.1f}% |"
                    for rid, v in vals
                )
                + f"\n\nOn D_val the two seeds differ by {max(vm) - min(vm):.1f} points of AP "
                f"and {max(vf) - min(vf):.1f} points of false alarms."
            )
        return out

    def budget_text(self) -> str:
        rounds, round_images = self.rounds, self.round_images
        budget_images, budget_trainings = self.budget_images, self.budget_trainings
        if not rounds:
            return (
                f"**Budget:** {budget_images} generated images (every generated image counts, "
                f"kept or not) and {budget_trainings} trainings. The start model was trained "
                "twice for free (start0, start1: training seeds 0 and 1):"
            )
        n, pos, box, neg = photos("val")
        text = f"""**This run works in rounds,** up to {rounds} of them. In each round:
1. find out what the current model gets wrong on D_dev (`evaluate`, `show_failures`);
2. generate at most {round_images} images for it, in one or more sets (every generated image
   counts, kept or not);
3. train once. A training uses the start set plus every image set you have kept so far, unless
   you name the sets to use. The training seed is fixed at 0, so rounds differ only in their
   data. The training ends the round.

After each training, `wait` reports the new model on D_dev and on **D_val**, next to the
previous round's model.

**D_val** is a second labelled split, for deciding: {n} Open Images photos, {pos} with {box} bears
and pandas, {neg} without. None of them is in D_dev. You get D_val's numbers, never its images.
Decide on D_val whether a round helped; use D_dev to find out why.

**Stop rule:** if a round adds less than +{STOP_AP:g} AP on D_val and does not cut D_val's false
alarms by {STOP_FA:g} points or more, it is the last round: submit. Otherwise go on, up to
{rounds} rounds.

**Budget:** {rounds} rounds, {round_images} generated images and one training each
({budget_images} images in all). The start model was trained twice for free (start0, start1:
training seeds 0 and 1); start0 is round 0:"""
        return stop2_text(text, rounds) if self.opened in STOP2_ARMS else text

    def get_task(self, arm: str) -> str:
        """The task, the rules, the budget and the start model's D_dev results. Call it first,
        with the arm your instructions name. It waits until your run may start (up to 50 minutes
        per call); if it says the run is not open yet, call it again."""
        if arm not in self.arms:
            raise ToolError(f"arm must be one of {self.arms}")
        if self.asked not in (None, arm):
            raise ToolError(f"this session is arm {self.asked}")
        self.asked = arm
        deadline = time.time() + self.gate_wait_s
        while not (self.root / f"ready_{arm}").exists():
            if time.time() > deadline:
                return (
                    "Your run is not open yet (the GPU is busy with an earlier run). "
                    "Call get_task again."
                )
            time.sleep(20)
        self.opened = arm  # only now: until the gate is open, the other tools refuse
        real = set_counts(f"real_n{N_REAL}_s{DATA_SEED}")["images"]
        negs = set_counts(f"neg_s{DATA_SEED}")["images"]
        synth = REGISTRY.start_set
        n, pos, box, neg = photos("dev")
        free_s, layout_s = SEC_PER_IMAGE["free"], SEC_PER_IMAGE["layout"]
        example = self.example
        text = f"""# Task: improve a bear/panda detector with generated training data

A YOLO26n detector with two classes, bear and panda, is fine-tuned from a base detector that
learned 77 COCO classes (it knows COCO's "bear", not "panda").

**The start model** is trained on:
- {N_REAL} real Open Images photos per class ({real} images);
- {negs} real Open Images photos with no bear or panda in them;
- {synth} synthetic bear and panda images (FLUX 3 Klein layout mode, boxes from OWLv2).

Every training uses the same fixed recipe: 1000 optimizer steps from the base detector (about
17 minutes), batch 32, 640 px. You change the data: you add image sets that you generate.

**Goal:** a better detector on photos it has not seen. Two numbers count:
- AP50-95, the mean of bear and panda, x 100: higher is better;
- false alarms: the share of photos without a bear or panda on which the detector fires (any box
  at confidence 0.25): lower is better.

**D_dev** is the only labelled split you see: {n} Open Images photos, {pos} with {box} bears and
pandas, {neg} without. `evaluate` and `show_failures` show what a model gets wrong there.

**How it is judged:** you submit one model. The image sets it was trained on are added to the
start set of two other data seeds (other real photos), trained again, and scored on a held-out
test set, next to other ways of adding images. Your D_dev numbers are not the score.

{self.budget_text()}

{self.ref_text()}

**Generation** (`generate_images`, one set per call, at most {MAX_SET} images):
- subject "bear" or "panda": images with a box, mode "free" (Z-Image-Turbo, about {free_s} s per
  image) or "layout" (FLUX 3 Klein, the box placed by the prompt, about {layout_s} s per image).
  Without `scenes` the prompts come from templates (varied wild and zoo settings, light,
  viewpoints, photo styles); with `scenes`, each caption is one image's prompt.
- any other subject (a look-alike animal, an object): images with no box, free mode. `scenes`
  are required: one caption per image (cycled). `animals` names what each caption shows, one
  per caption, or one for all (the default is the subject), and each caption must name it:
  "{example}" for "A {example} on a log". A group word such as "animal" is refused.
- Every image is checked. A bear or panda image is kept only if OWLv2 finds the animal, and its
  boxes become the labels. An image with no box is kept only if OWLv2 finds its animal, and it
  is dropped if OWLv2 scores a box as a bear or giant panda above its animal and the VLM
  (Qwen3.5-9B) also sees a bear or giant panda in it. `show_images` shows a set, kept or
  dropped.

**Known from earlier experiments in this project** (another detector: fire hydrant, stop sign,
parking meter): image sets aimed narrowly at the dev split's weak slices raised the dev score
but not the test scores; broad sets did better there. One training's score moves by a few
points with the training seed alone.

Only one job (generation or training) runs at a time; `wait` follows it.
"""
        return check3_text(text) if REGISTRY.check_of(arm) == 3 else text

    def evaluate(self, models: list[str]) -> str:
        """D_dev results of one or more models side by side: AP, false alarms (overall and by
        what Open Images says is in each photo), missed bears and pandas by class and size, and
        bear/panda mix-ups. Models: start0, start1, or your trainings (t01, ...)."""
        if not models:
            raise ToolError("name at least one model")
        return "\n".join(self.block(m, r := self.get_model(m)[1]) + val_line(r) for m in models)

    def show_failures(
        self, model: str, what: str = "false_alarms", kind: str = "", n: int = 12
    ) -> list:
        """An image sheet of a model's worst D_dev cases. what: false_alarms (photos without a
        bear or panda that got a detection, most confident first), missed (bears and pandas
        with no detection, largest first) or confused (a bear detected as panda or the other way
        round). kind narrows it: a kind from evaluate's false-alarm list, or a class or size for
        missed. Green: true boxes; red: detected as bear; orange: detected as panda."""
        if what not in ("false_alarms", "missed", "confused"):
            raise ToolError("what must be false_alarms, missed or confused")
        run, _ = self.get_model(model)
        preds = json.loads((run.dir / "preds_dev.json").read_text())
        items = analysis.failures(preds, analysis.kinds("dev"), what, kind)
        n = max(1, min(int(n), 16))
        if not items:
            return [
                f"{model}: no {what.replace('_', ' ')}" + (f" for {kind}" if kind else "") + "."
            ]
        shown = items[:n]
        text = (
            f"{model}: {len(items)} {what.replace('_', ' ')}"
            + (f" ({kind})" if kind else "")
            + f", the first {len(shown)} shown. Captions: "
            + "; ".join(f"{k + 1}. {it['why']}" for k, it in enumerate(shown))
        )
        title = f"{model} on D_dev: {what.replace('_', ' ')}" + (f", {kind}" if kind else "")
        return [text, self.save_sheet(analysis.sheet(shown, title), f"{model}_{what}")]

    def generate_images(
        self,
        subject: str,
        n: int,
        mode: str = "free",
        scenes: list[str] | None = None,
        animals: list[str] | None = None,
        note: str = "",
    ) -> str:
        """Generate one image set (at most 60 images), then the check. subject: "bear" or
        "panda" for images with a box, anything else for images with no box (then scenes are
        required). mode: free or layout (bear and panda only). scenes: captions, one per image,
        cycled. animals: for images with no box, the animal each caption shows (one per caption,
        or one for all; default: subject); each caption must name it. note: why you want this
        set (kept in the log). Returns a job id; follow it with wait. Every generated image
        counts against the budget."""
        a = self.arm()
        subject = subject.strip().lower()  # "Bear" is a bear: it gets its box, like "bear"
        if not subject:
            raise ToolError("subject is empty")
        n = int(n)
        if not 1 <= n <= MAX_SET:
            raise ToolError(f"n must be 1-{MAX_SET}")
        if mode not in ("free", "layout"):
            raise ToolError("mode must be free or layout")
        if subject in NAMES and animals:
            raise ToolError(
                "animals are for images with no box; a bear or panda image is "
                "checked for its subject"
            )
        v3 = REGISTRY.check_of(a.name) == 3
        if subject in NAMES and v3:
            for k, caption in enumerate(scenes or []):
                why = check.positive_problem(caption, subject)
                if why:
                    raise ToolError(f"caption {k + 1}: {why}")
        if subject not in NAMES:
            if mode != "free":
                raise ToolError("images without a box are free mode only")
            animals = [x.strip() for x in (animals or [subject])]
            what, k, why = check.set_problem(scenes or [], animals, self.example) or ("", 0, "")
            if what == "scenes":
                raise ToolError(f"scenes are required for {subject!r}: one caption per image")
            if what == "animals":
                raise ToolError(
                    f"animals: one per caption ({len(scenes)}) or one for all, not {len(animals)}"
                )
            if what == "caption":
                raise ToolError(
                    f"caption {k + 1}: {why}. The check looks for each image's animal: name it "
                    "in the caption and in `animals`."
                )
        rounds, round_images, budget_images = self.rounds, self.round_images, self.budget_images
        if rounds:
            if a.trainings_used() >= rounds:
                raise ToolError(f"all {rounds} rounds are used; submit")
            left = round_images - a.round_images_used()
            if n > left:
                raise ToolError(
                    f"{n} images do not fit into this round: {left} of {round_images} "
                    "are left. Train to end the round."
                )
        if a.images_used() + n > budget_images:
            raise ToolError(f"{n} images do not fit: {budget_images - a.images_used()} are left")
        k = sum(1 for r in a.jobs() if r.spec["kind"] == "generate")
        payload = {
            "subject": subject,
            "n": n,
            "mode": mode,
            "scenes": scenes or [],
            "animals": animals if subject not in NAMES else [],
            "note": note,
            "seed": SEED_BASE[a.name] + k + (ROUND_SEED_OFFSET if rounds else 0),
        }
        if v3:
            payload["check"] = 3
        run = a.start("generate", payload, python=self.python)
        self.unreported = run.run_id
        eta = n * SEC_PER_IMAGE[mode] / 60 + 2
        return (
            f"Started {run.run_id}: {n} {subject} images, {mode} mode, about {eta:.0f} min "
            f"with the check. Follow it with wait. {self.budget_line()}"
        )

    def show_images(self, image_set: str, n: int = 12, dropped: bool = False) -> list:
        """An image sheet of a generated set: kept images with their boxes (green), or with
        dropped=true the images the check dropped, with the reason."""
        run = self.job(image_set)
        if run.spec["kind"] != "generate":
            raise ToolError(f"{image_set} is not an image set")
        res = run.result
        if not res or res.get("state") != "finished":
            raise ToolError(f"{image_set} is not finished (state: {run.state()})")
        n = max(1, min(int(n), 16))
        from agentic_synth.tools.generate import label_path, read_yolo

        if dropped:
            items = [{"image": p, "why": why} for p, why in res["dropped_images"][:n]]
        else:
            kept = Path(res["kept_list"]).read_text().split()[:n]
            items = [
                {
                    "image": p,
                    "gt": [[c, list(b)] for c, b in read_yolo(label_path(Path(p)))],
                    "why": Path(p).stem,
                }
                for p in kept
            ]
        if not items:
            return [f"{image_set}: no {'dropped' if dropped else 'kept'} images."]
        spec = run.spec
        title = f"{image_set}: {spec['subject']}, {'dropped' if dropped else 'kept'}"
        text = (
            f"{image_set}: {res['n_kept']} of {res['n_generated']} kept; "
            f"{len(items)} {'dropped' if dropped else 'kept'} shown."
        )
        return [
            text,
            self.save_sheet(
                analysis.sheet(items, title), f"{image_set}_{'dropped' if dropped else 'kept'}"
            ),
        ]

    def train(
        self, image_sets: list[str] | None = None, train_seed: int = 0, note: str = ""
    ) -> str:
        """Train the start set plus the given image sets (your generation job ids) with the fixed
        recipe, then evaluate. An empty list trains the start set alone; leaving image_sets out
        uses every finished image set you have. About 19
        minutes. Returns a job id (the model's name); follow it with wait."""
        a = self.arm()
        if image_sets is None:
            done = [
                r.run_id
                for r in a.jobs()
                if r.spec["kind"] == "generate" and (r.result or {}).get("state") == "finished"
            ]
            image_sets = done
        rounds, budget_trainings = self.rounds, self.budget_trainings
        if rounds and int(train_seed) != 0:
            raise ToolError("the training seed is fixed at 0 in this run")
        lists = []
        for s in dict.fromkeys(image_sets):
            r = self.job(s)
            res = r.result
            if r.spec["kind"] != "generate" or not res or res.get("state") != "finished":
                raise ToolError(f"{s} is not a finished image set")
            lists.append(res["kept_list"])
        if a.trainings_used() + 1 > budget_trainings:
            raise ToolError(f"no trainings left ({budget_trainings} used)")
        if not 0 <= int(train_seed) <= 9:
            raise ToolError("train_seed must be 0-9")
        payload = {
            "sets": lists,
            "set_ids": list(dict.fromkeys(image_sets)),
            "data_seed": DATA_SEED,
            "train_seed": int(train_seed),
            "iters": self.iters,
            "note": note,
            "eval_splits": ["dev", "val"] if rounds else ["dev"],
        }
        if rounds:
            payload["round"] = a.trainings_used() + 1
        run = a.start("train", payload, python=self.python)
        self.unreported = run.run_id
        return (
            f"Started {run.run_id}: the start set + {', '.join(image_sets) or 'nothing'}, "
            f"training seed {train_seed}, about {TRAIN_MIN} min. Follow it with wait. "
            f"{self.budget_line()}"
        )

    def wait(self, job_id: str = "", max_minutes: float = 10) -> str:
        """Wait for a job (default: the running one) to finish, up to max_minutes (at most 15),
        then report it: a set's kept and dropped counts, or a model's D_dev results."""
        a = self.arm()
        run = (
            self.job(job_id)
            if job_id
            else next((r for r in reversed(a.jobs()) if r.result is None and r.alive()), None)
        )
        if run is None and not job_id:  # none runs: one that ended and was not reported yet
            run = self.ended_unreported(a)
        if run is None:
            return "No job is running. " + self.budget_line()
        a.wait(run, timeout_s=60 * min(float(max_minutes), MAX_WAIT_MIN), poll_s=10)
        res, spec = result_of(run), run.spec  # a worker that died has a failed result by now
        mins = (time.time() - spec["started"]) / 60
        if res is None:
            return f"{run.run_id} is still running ({mins:.0f} min so far)."
        if self.unreported == run.run_id:
            self.unreported = None
        if res["state"] == "failed":
            return f"{run.run_id} failed: {res.get('error', '')[-600:]}\n{self.budget_line()}"
        if spec["kind"] == "generate":
            why = ", ".join(f"{k}: {v}" for k, v in res["dropped"].items()) or "none"
            return (
                f"{run.run_id} done: {res['n_kept']} of {res['n_generated']} {spec['subject']} "
                f"images kept (dropped: {why}). Use it in train as {run.run_id}. "
                f"{self.budget_line()}"
            )
        out = f"{run.run_id} done.\n\n" + self.block(run.run_id, res) + val_line(res)
        if self.rounds and "val" in res:
            out += "\n" + self.round_report(a, run)
        return out + "\n" + self.budget_line()

    def status(self) -> str:
        """Your image sets and models so far, and the budget."""
        a = self.arm()
        lines = ["| job | kind | what | state | result |", "|---|---|---|---|---|"]
        for r in a.jobs():
            sp, res = r.spec, r.result or {}
            if sp["kind"] == "generate":
                what = f"{sp['n']} {sp['subject']} ({sp['mode']})"
                out = f"{res['n_kept']} kept" if res.get("state") == "finished" else ""
            else:
                what = (
                    "start + "
                    + (", ".join(sp["set_ids"]) or "nothing")
                    + f", seed {sp['train_seed']}"
                )
                d, v = res.get("dev"), res.get("val")
                out = f"AP {d['mean']:.1f}, false alarms {d['fa']:.1f}%" if d else ""
                if v:
                    out += f"; D_val AP {v['mean']:.1f}, false alarms {v['fa']:.1f}%"
            lines.append(f"| {r.run_id} | {sp['kind']} | {what} | {r.state()} | {out} |")
        if self.rounds:
            k = a.trainings_used()
            used = a.round_images_used()
            lines.append(
                f"\nRound {min(k + 1, self.rounds)} of {self.rounds}: "
                f"{used} of {self.round_images} images used in it."
            )
        return "\n".join(lines) + "\n\n" + self.budget_line()

    def submit_final(self, model: str, report: str) -> str:
        """Submit the model you trust most (a training of yours, or start0) with a report in
        Markdown. Its image sets are what gets retrained and tested. Once only; nothing may be
        running."""
        a = self.arm()
        if (a.dir / "final.json").exists():
            raise ToolError("already submitted")
        if any(r.result is None and r.alive() for r in a.jobs()):
            raise ToolError("a job is still running; wait for it first")
        run, res = self.get_model(model)
        sp = run.spec
        final = {
            "arm": a.name,
            "model": model,
            "sets": sp.get("sets", []),
            "set_ids": sp.get("set_ids", []),
            "train_seed": sp.get("train_seed", 0),
            "dev": res["dev"],
            "images_used": a.images_used(),
            "trainings_used": a.trainings_used(),
            "time": time.time(),
        }
        if self.rounds:
            final["val"] = res.get("val")
            final["rounds"] = [
                {
                    "model": r.run_id,
                    "round": r.spec.get("round"),
                    "set_ids": r.spec["set_ids"],
                    "dev": {
                        k: (r.result or {}).get("dev", {}).get(k) for k in ("mean", "fa", "missed")
                    },
                    "val": {
                        k: (r.result or {}).get("val", {}).get(k) for k in ("mean", "fa", "missed")
                    },
                }
                for r in trainings(a)
            ]
        (a.dir / "final.json").write_text(json.dumps(final, indent=1))
        (a.dir / "report.md").write_text(report)
        return (
            f"Submitted {model} (image sets: {', '.join(final['set_ids']) or 'none'}). Thank you."
        )


# The blind task text: BLIND_NOTE, a paragraph of its own, after the sentence BLIND_AFTER.
BLIND_AFTER = "`evaluate` and `show_failures` show what a model gets wrong there.\n"
BLIND_NOTE = """
**What sets off the false alarms is not given.** `evaluate` counts the false alarms, and
`show_failures` shows the photos behind them, each with its number, but nothing names what is in
them. Look at the photos, name what the detector took for a bear or a panda, and decide from
that what to generate.
"""


@dataclass
class BlindSession(Session):
    """The session of a blind-discovery run: Session's tools, but none of them says what is in
    the photos behind the false alarms. Where a tool's words differ, the tool is written out
    here with its own description; the others are Session's, to the byte. What `show_failures`
    showed, with each photo's kind by Open Images, is kept for the scoring of the run's own
    naming, in <arm>/blind/shown.jsonl; no tool reads that file out."""

    example: ClassVar[str] = check.BLIND_EXAMPLE

    def block(self, name: str, r: dict) -> str:
        return model_block(name, r, by_kind=False)

    def note_shown(self, row: dict) -> None:
        """One line per show_failures call: the cases shown, and for a false alarm the photo's
        kind. For the scoring after the run, and for the workflow's naming log."""
        d = self.root / self.opened / "blind"
        d.mkdir(parents=True, exist_ok=True)
        with (d / "shown.jsonl").open("a") as f:
            f.write(json.dumps({"t": time.time()} | row) + "\n")

    def get_task(self, arm: str) -> str:
        task = super().get_task(arm)
        if self.opened is None:  # the gate is closed: the answer is not the task yet
            return task
        if task.count(BLIND_AFTER) != 1:  # the text was changed: the note has lost its place
            raise RuntimeError("the task text has no place for the blind run's note")
        return task.replace(BLIND_AFTER, BLIND_AFTER + BLIND_NOTE)

    get_task.__doc__ = Session.get_task.__doc__

    def evaluate(self, models: list[str]) -> str:
        """D_dev results of one or more models side by side: AP, false alarms (one number:
        nothing says what is in the photos), missed bears and pandas by class and size, and
        bear/panda mix-ups. Models: start0, start1, or your trainings (t01, ...)."""
        return super().evaluate(models)

    def show_failures(
        self, model: str, what: str = "false_alarms", kind: str = "", n: int = 12, page: int = 1
    ) -> list:
        """An image sheet of a model's worst D_dev cases. what: false_alarms (photos without a
        bear or panda that got a detection, most confident first), missed (bears and pandas
        with no detection, largest first) or confused (a bear detected as panda or the other way
        round). Each case has its number, and a false alarm's caption says only what it was
        detected as: what the photo shows, you have to see. kind narrows missed and confused to
        a class or size; false alarms have none. page: the cases after the first n (page 2 of
        n=12: cases 13-24). Green: true boxes; red: detected as bear; orange: detected as
        panda."""
        if what not in ("false_alarms", "missed", "confused"):
            raise ToolError("what must be false_alarms, missed or confused")
        kind = kind.strip()
        if what == "false_alarms" and kind:
            raise ToolError(
                "kind narrows missed and confused to a class or size; false alarms come "
                "with no kind in this run"
            )
        run, _ = self.get_model(model)
        preds = json.loads((run.dir / "preds_dev.json").read_text())
        items = analysis.failures(preds, analysis.kinds("dev"), what, kind)
        n = max(1, min(int(n), 16))
        pages = max(1, math.ceil(len(items) / n))
        page = int(page)
        if not 1 <= page <= pages:
            raise ToolError(f"page must be 1-{pages}: {model} has {len(items)} such cases")
        first = (page - 1) * n
        shown = [it | {"case": first + k + 1} for k, it in enumerate(items[first : first + n])]
        words = what.replace("_", " ")
        row = {"model": model, "what": what, "kind": kind, "page": page, "pages": pages}
        row |= {"total": len(items), "sheet": None, "cases": []}
        if not items:
            self.note_shown(row)
            return [f"{model}: no {words}" + (f" for {kind}" if kind else "") + "."]
        captions = []
        for it in shown:
            if what == "false_alarms":  # it["why"] is the photo's kind: not for the agent
                c, conf, _ = max(it["dets"], key=lambda d: d[1])
                captions.append(f"detected as {NAMES[c]} {conf:.2f}")
            else:
                captions.append(it["why"])
        text = (
            f"{model}: {len(items)} {words}"
            + (f" ({kind})" if kind else "")
            + f", cases {first + 1}-{first + len(shown)} shown (page {page} of {pages}). "
            + "Captions: "
            + "; ".join(f"{it['case']}. {c}" for it, c in zip(shown, captions, strict=True))
        )
        title = f"{model} on D_dev: {words}" + (f", {kind}" if kind else "")
        tiles = [it | {"why": f"{it['case']}. {c}"} for it, c in zip(shown, captions, strict=True)]
        image = self.save_sheet(analysis.sheet(tiles, title), f"{model}_{what}")
        row["sheet"] = Path(self.last_sheet).name
        row["cases"] = [
            {"case": it["case"], "image": it["image"], "dets": it["dets"]}
            | ({"kind": it["why"]} if what == "false_alarms" else {"why": it["why"]})
            for it in shown
        ]
        self.note_shown(row)
        return [text, image]

    def show_photo(self, model: str, case: int) -> list:
        """One false-alarm photo of a model on D_dev on its own, larger than on a sheet: the
        photo with the detector's boxes drawn in (red: detected as bear; orange: detected as
        panda), and what each box was detected as, the most confident first. case: the photo's
        number on show_failures' false-alarm sheets (1: the most confident). Nothing says what
        the photo shows."""
        run, _ = self.get_model(model)
        preds = json.loads((run.dir / "preds_dev.json").read_text())
        items = analysis.failures(preds, analysis.kinds("dev"), "false_alarms", "")
        case = int(case)
        if not items:
            raise ToolError(f"{model} has no false alarms")
        if not 1 <= case <= len(items):
            raise ToolError(f"case must be 1-{len(items)}: {model} has {len(items)} false alarms")
        it = items[case - 1]
        dets = sorted(it["dets"], key=lambda d: d[1], reverse=True)
        text = f"{model}, false alarm {case} of {len(items)}: " + "; ".join(
            f"detected as {NAMES[c]} {conf:.2f}" for c, conf, _ in dets
        )
        tile = {"image": it["image"], "dets": it["dets"], "why": ""}
        png = analysis.sheet([tile], "", tile=PHOTO_PX, cols=1)
        self.note_shown(
            {"model": model, "what": "photo", "case": case, "total": len(items)}
            | {"image": it["image"], "kind": it["why"]}
        )
        return [text, Image(data=png, format="png")]


# Open loop (mode "open" in configs/runs.toml): the task's rounds paragraph, as the open-loop arm
# reads it in place of the rounds text. One round, and no model's results before the plan.
OPEN_TEXT = """**This run plans once.** It has one round: generate at most {round_images} images, in
one or more sets (every generated image counts, kept or not), then train once with every set
kept. The training seed is fixed at 0. No model's failures are shown before you plan: plan from
the task and from what you know of what a bear/panda detector mistakes for a bear or a panda.

**What to submit:** the round's model if its D_val AP is at most 1 point below start0's, else
start0.

**Budget:** one round of {round_images} generated images and one training. The start model was
trained twice for free (start0, start1: training seeds 0 and 1); start0 is round 0:"""


@dataclass
class OpenSession(BlindSession):
    """The session of an open-loop run: BlindSession's tools, so that no text names a
    look-alike, and the task text without the blind run's note, with OPEN_TEXT for its rounds
    paragraph. The workflow calls neither evaluate nor show_failures for it."""

    def budget_text(self) -> str:
        return OPEN_TEXT.format(round_images=self.round_images)

    def get_task(self, arm: str) -> str:
        return Session.get_task(self, arm)

    get_task.__doc__ = Session.get_task.__doc__


def build_server(
    budget_images: int = 150,
    budget_trainings: int = 4,
    root: Path = IMPROVE_DIR,
    python: str = sys.executable,
    iters: int = ITERS,
    arms: tuple[str, ...] = ARMS,
    gate_wait_s: float = GATE_WAIT_MIN * 60,
    rounds: int = 0,
    round_images: int = 30,
) -> MCPServer:
    """rounds = 0: one budget of images and trainings, used as the agent likes. rounds > 0: up
    to `rounds` rounds of at most `round_images` generated images and one training each; every
    training is scored on D_val too, and the agent stops when a round no longer helps there
    (an arm of STOP2_ARMS: after two such rounds in a row, stop rule v2).
    ValueError for an arm with no seed base: its image sets would have no generation seeds.
    Blind-discovery arms (BLIND_ARMS, from configs/runs.toml) get BlindSession's tools. A
    server has one tool surface: ValueError for blind arms next to others, or without rounds."""
    unknown = [a for a in arms if a not in SEED_BASE]
    if unknown:
        raise ValueError(
            f"no seed base for {', '.join(unknown)}: a run needs its entry in configs/runs.toml "
            "before it starts"
        )
    blind = [a for a in arms if a in BLIND_ARMS]
    if blind and (len(blind) != len(arms) or not rounds):
        raise ValueError(
            f"{', '.join(blind)}: a blind run needs a server of its own, with --rounds "
            "(blind = true in configs/runs.toml)"
        )
    opened = [a for a in arms if a in OPEN_ARMS]
    if opened and (len(opened) != len(arms) or rounds != 1):
        raise ValueError(
            f"{', '.join(opened)}: an open-loop run needs a server of its own, with --rounds 1"
        )
    budget = (rounds * round_images, rounds) if rounds else (budget_images, budget_trainings)
    session = OpenSession if opened else BlindSession if blind else Session
    s = session(*budget, root, python, iters, arms, gate_wait_s, rounds, round_images)
    server = MCPServer("asd-improve", instructions=INSTRUCTIONS)
    # Each call is logged, however it ends (tool_log). A ValueError is a bad argument found
    # deeper down (a failure kind, a busy GPU): the agent gets its text. Anything else, a
    # KeyError too, is a bug or a broken file, and is logged as unexpected.
    photo = bool(blind) and all(a in PHOTO_ARMS for a in arms)
    for name in (*TOOLS, "show_photo") if photo else TOOLS:
        server.add_tool(tool_log.logged(getattr(s, name), s.calls_path, extra=s.take_sheet))
    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="MCP server (stdio): improve the bear/panda detector.")
    p.add_argument("--budget-images", type=int, default=150)
    p.add_argument("--budget-trainings", type=int, default=4)
    p.add_argument("--iters", type=int, default=ITERS, help="optimizer steps (smoke tests)")
    p.add_argument("--root", type=Path, default=IMPROVE_DIR, help="jobs directory (smoke tests)")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--rounds", type=int, default=0, help="round-based run: the number of rounds")
    p.add_argument("--round-images", type=int, default=30)
    args = p.parse_args(argv)
    build_server(
        args.budget_images,
        args.budget_trainings,
        root=args.root,
        iters=args.iters,
        arms=tuple(args.arms),
        rounds=args.rounds,
        round_images=args.round_images,
    ).run("stdio")


if __name__ == "__main__":
    main()
