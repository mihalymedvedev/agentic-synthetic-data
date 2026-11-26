"""MCP server asd-improve: an agent improves the bear/panda detector with generated data.

The agent sees D_dev only, through what a model gets wrong there (numbers and image sheets),
generates image sets (checked by OWLv2), trains the start set plus chosen sets, and submits one
model. Outside the agent (scripts/improve_run.py) its sets are retrained on two other data seeds
and scored on D_test. Two agents (arms a1, a2) run one after another; each waits in get_task for
its gate file, runs/improve/ready_<arm>, which the queue writes (scripts/improve_queue.sh).

Usage (Claude Code, .mcp.json): asd-improve --budget-images 150 --budget-trainings 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agentic_synth.data.bears import NAMES
from agentic_synth.improve import analysis, check
from agentic_synth.improve.jobs import IMPROVE_DIR, ITERS, Arm, Run, result_of

ARMS = ("a1", "a2", "q1", "q2")  # a: Claude Code sessions; q: the local Qwen agent
# round-based runs (--rounds, runs/rounds): c1, c2 are Claude Code sessions, q1-q5 the Qwen
# agent, w1-w4 the workflow mode (improve/workflow.py)
REFS = ("start0", "start1")
GATE_WAIT_MIN = 50
MAX_WAIT_MIN = 15
MAX_SET = 60
SEC_PER_IMAGE = {"free": 25, "layout": 45}
TRAIN_MIN = 19
SEED_BASE = {"a1": 100, "a2": 200, "q1": 300, "q2": 400, "c1": 500, "c2": 600,
             "w2": 700, "q3": 900, "w1": 900,  # q3 and w1 ran with the default, 900
             "q4": 1100, "w3": 1100, "q5": 1200, "w4": 1200}  # pairs: same seeds  # fmt: skip
ROUND_SEED_OFFSET = 1000  # round-based runs: other generation seeds than the 150-image runs
STOP_AP, STOP_FA = 1.5, 3.0  # round-based runs: a round that adds less than both is the last


def fmt_pct(v: list[int]) -> str:
    return f"{v[0]}/{v[1]} ({100 * v[0] / max(1, v[1]):.0f}%)"


def model_block(name: str, r: dict) -> str:
    dev = r["dev"]
    kinds = ", ".join(f"{k} {fmt_pct(v)}" for k, v in dev["fa_by_kind"].items())
    miss = ", ".join(f"{k} {fmt_pct(v)}" for k, v in dev["missed_by"].items() if "," in k)
    mixed = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in dev["mixed"].items())
    return (f"## {name}\n"
            f"- AP: mean {dev['mean']:.1f} (bear {dev['bear']:.1f}, panda {dev['panda']:.1f})\n"
            f"- false alarms: {dev['fa']:.1f}% of images without a bear or panda "
            f"({fmt_pct(dev['fa_n'])}); by what is in them: {kinds}\n"
            f"- missed bears and pandas: {dev['missed']:.1f}% ({fmt_pct(dev['missed_n'])}); "
            f"by class and size: {miss}\n"
            f"- mixed up: {mixed}\n")  # fmt: skip


def val_line(r: dict) -> str:
    v = r.get("val")
    if not v:
        return ""
    return (f"- **D_val** (numbers only; decide on these): AP {v['mean']:.1f}, false alarms "
            f"{v['fa']:.1f}% ({fmt_pct(v['fa_n'])}), missed {v['missed']:.1f}%\n")  # fmt: skip


def trainings(a: Arm) -> list[Run]:
    """Every training an arm started, oldest first, the failed ones too."""
    return sorted((r for r in a.jobs() if r.spec["kind"] == "train" and r.spec["charged"]),
                  key=lambda r: r.spec["started"])  # fmt: skip


def round_verdict(a: Arm, run: Run) -> dict:
    """A round's model against the previous round's (start0 before round 1) on D_val, and the
    stop rule: a round that adds less than STOP_AP points of AP and cuts the false alarms by
    less than STOP_FA points is the last. The `wait` tool words its round report from this, and
    workflow mode reads it."""
    t = [r for r in trainings(a) if r.spec["started"] < run.spec["started"]]
    prev = next((r for r in reversed(t) if (r.result or {}).get("state") == "finished"), None)
    pv = (prev.result if prev else Arm("reference", a.root).job("start0").result)["val"]
    v = run.result["val"]
    gain, cut = v["mean"] - pv["mean"], pv["fa"] - v["fa"]
    return {"round": run.spec.get("round", len(t) + 1), "prev": prev.run_id if prev else "start0",
            "prev_val": pv, "val": v, "gain": gain, "cut": cut,
            "stop": gain < STOP_AP and cut < STOP_FA}  # fmt: skip


def build_server(budget_images: int = 150, budget_trainings: int = 4, root: Path = IMPROVE_DIR,
                 python: str = sys.executable, iters: int = ITERS, arms: tuple[str, ...] = ARMS,
                 gate_wait_s: float = GATE_WAIT_MIN * 60, rounds: int = 0,
                 round_images: int = 30) -> MCPServer:  # fmt: skip
    """rounds = 0: one budget of images and trainings, used as the agent likes. rounds > 0: up
    to `rounds` rounds of at most `round_images` generated images and one training each; every
    training is scored on D_val too, and the agent stops when a round no longer helps there."""
    if rounds:
        budget_images, budget_trainings = rounds * round_images, rounds
    server = MCPServer(
        "asd-improve",
        instructions="Improve a bear/panda detector with generated training data. Call get_task "
        "first, with the arm your instructions name.",
    )
    # "asked": the arm get_task was called with, which names the log; "arm": the same once its
    # gate is open. The other tools need the open one. "unreported": the job this session
    # started last, until `wait` has reported how it ended.
    state: dict = {"asked": None, "arm": None, "n_sheet": 0, "unreported": None}

    def arm() -> Arm:
        if state["arm"] is None:
            if state["asked"] is not None:
                raise ToolError("your run is not open yet; call get_task again")
            raise ToolError("call get_task first, with the arm your instructions name")
        return Arm(state["arm"], root, budget_images, budget_trainings)

    def calls_path() -> Path:
        d = root / (state["arm"] or state["asked"] or "unassigned")
        d.mkdir(parents=True, exist_ok=True)
        return d / "calls.jsonl"

    def logged(fn):
        def inner(**kwargs):
            t0 = time.time()
            err, crash, out = False, False, ""
            try:
                out = fn(**kwargs)
            except ToolError as e:
                out, err = str(e), True
                raise
            except (ValueError, KeyError) as e:
                out, err = str(e), True
                raise ToolError(str(e)) from e
            except Exception as e:  # a bug or a broken file: logged as an error, with its text
                out, err, crash = f"{type(e).__name__}: {e}", True, True
                raise
            finally:
                text = out if isinstance(out, str) else " ".join(
                    x if isinstance(x, str) else "[image]" for x in out)  # fmt: skip
                row = {"t": t0, "seconds": round(time.time() - t0, 1), "tool": fn.__name__,
                       "args": kwargs, "error": err, "result": text[:8000],
                       "sheet": state.get("last_sheet")}  # fmt: skip
                if crash:  # the agent got the SDK's "Error executing tool", not this text
                    row["unexpected"] = True
                with calls_path().open("a") as f:
                    f.write(json.dumps(row) + "\n")
                state["last_sheet"] = None
            return out

        inner.__name__ = fn.__name__
        inner.__doc__ = fn.__doc__
        inner.__annotations__ = fn.__annotations__
        inner.__wrapped__ = fn
        return inner

    def get_model(name: str) -> tuple[Run, dict]:
        """A finished training (or reference) with its D_dev predictions."""
        a = arm()  # the start models too are shown only once the run is open
        if name in REFS:
            run = Arm("reference", root).job(name)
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

    def save_sheet(png: bytes, label: str) -> Image:
        state["n_sheet"] += 1
        d = root / state["arm"] / "sheets"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{state['n_sheet']:03d}_{label}.png"
        path.write_bytes(png)
        state["last_sheet"] = str(path)
        return Image(data=png, format="png")

    def budget_line() -> str:
        a = arm()
        return (f"Budget: {a.images_used()} of {budget_images} images and {a.trainings_used()} of "
                f"{budget_trainings} trainings used.")  # fmt: skip

    def ended_unreported(a: Arm) -> Run | None:
        """For `wait` with no job id when no job runs: a job that has ended since the agent last
        heard of it, so that its report is not lost behind "No job is running". The job this
        session started last, if `wait` has not reported its end yet; else a job whose worker
        died without a result, the newest one: result_of gives it its failed result, so it is
        reported once."""
        if state["unreported"]:
            try:
                return a.job(state["unreported"])
            except KeyError:  # its folder is gone
                state["unreported"] = None
        died = [r for r in a.jobs() if r.result is None]  # no job runs: these have no worker
        return max(died, key=lambda r: r.spec["started"], default=None)

    def round_report(a: Arm, run: Run) -> str:
        """This round's model against the previous round's (start0 before round 1), on D_val."""
        rv = round_verdict(a, run)
        k, pname, pv, v, gain, cut = (rv[x] for x in ("round", "prev", "prev_val", "val", "gain",
                                                      "cut"))  # fmt: skip
        out = (f"**Round {k} on D_val** ({pname} → {run.run_id}): AP {pv['mean']:.1f} → "
               f"{v['mean']:.1f} ({gain:+.1f}); false alarms {pv['fa']:.1f}% → {v['fa']:.1f}% "
               f"({-cut:+.1f} points).\n")  # fmt: skip
        if rv["stop"]:
            out += (f"The stop rule is met: this round added less than +{STOP_AP:g} AP and cut "
                    f"false alarms by less than {STOP_FA:g} points. Submit.")  # fmt: skip
        elif k >= rounds:
            out += "That was the last round: submit."
        else:
            out += f"The stop rule is not met; {rounds - k} rounds are left."
        return out

    def ref_text() -> str:
        rows = []
        for rid in REFS:
            r = Arm("reference", root).job(rid).result
            rows.append((rid, r["dev"]))
        means, fas = [d["mean"] for _, d in rows], [d["fa"] for _, d in rows]
        table = "\n".join(f"| {rid} | {d['mean']:.1f} | {d['bear']:.1f} | {d['panda']:.1f} | "
                          f"{d['fa']:.1f}% | {d['missed']:.1f}% |" for rid, d in rows)  # fmt: skip
        out = ("| model | AP | bear | panda | false alarms | missed |\n|---|---|---|---|---|---|\n"
               f"{table}\n\nThe two training seeds differ by {max(means) - min(means):.1f} points "
               f"of AP and {max(fas) - min(fas):.1f} points of false alarms: that is the noise of "
               "one training on D_dev.")  # fmt: skip
        if rounds:
            vals = [(rid, Arm("reference", root).job(rid).result["val"]) for rid in REFS]
            vm, vf = [v["mean"] for _, v in vals], [v["fa"] for _, v in vals]
            out += ("\n\nOn D_val:\n\n| model | AP | false alarms | missed |\n|---|---|---|---|\n"
                    + "\n".join(f"| {rid} | {v['mean']:.1f} | {v['fa']:.1f}% | {v['missed']:.1f}% |"
                                 for rid, v in vals)
                    + f"\n\nOn D_val the two seeds differ by {max(vm) - min(vm):.1f} points of AP "
                    f"and {max(vf) - min(vf):.1f} points of false alarms.")  # fmt: skip
        return out

    def budget_text() -> str:
        if not rounds:
            return (f"**Budget:** {budget_images} generated images (every generated image counts, "
                    f"kept or not) and {budget_trainings} trainings. The start model was trained "
                    "twice for free (start0, start1: training seeds 0 and 1):")  # fmt: skip
        return f"""**This run works in rounds,** up to {rounds} of them. In each round:
1. find out what the current model gets wrong on D_dev (`evaluate`, `show_failures`);
2. generate at most {round_images} images for it, in one or more sets (every generated image
   counts, kept or not);
3. train once. A training uses the start set plus every image set you have kept so far, unless
   you name the sets to use. The training seed is fixed at 0, so rounds differ only in their
   data. The training ends the round.

After each training, `wait` reports the new model on D_dev and on **D_val**, next to the
previous round's model.

**D_val** is a second labelled split, for deciding: 380 Open Images photos, 180 with 218 bears
and pandas, 200 without. None of them is in D_dev. You get D_val's numbers, never its images.
Decide on D_val whether a round helped; use D_dev to find out why.

**Stop rule:** if a round adds less than +{STOP_AP:g} AP on D_val and does not cut D_val's false
alarms by {STOP_FA:g} points or more, it is the last round: submit. Otherwise go on, up to
{rounds} rounds.

**Budget:** {rounds} rounds, {round_images} generated images and one training each
({budget_images} images in all). The start model was trained twice for free (start0, start1:
training seeds 0 and 1); start0 is round 0:"""

    @server.tool()
    @logged
    def get_task(arm: str) -> str:
        """The task, the rules, the budget and the start model's D_dev results. Call it first,
        with the arm your instructions name. It waits until your run may start (up to 50 minutes
        per call); if it says the run is not open yet, call it again."""
        if arm not in arms:
            raise ToolError(f"arm must be one of {arms}")
        if state["asked"] not in (None, arm):
            raise ToolError(f"this session is arm {state['asked']}")
        state["asked"] = arm
        deadline = time.time() + gate_wait_s
        while not (root / f"ready_{arm}").exists():
            if time.time() > deadline:
                return (
                    "Your run is not open yet (the GPU is busy with an earlier run). "
                    "Call get_task again."
                )
            time.sleep(20)
        state["arm"] = arm  # only now: until the gate is open, the other tools refuse
        return f"""# Task: improve a bear/panda detector with generated training data

A YOLO26n detector with two classes, bear and panda, is fine-tuned from a base detector that
learned 77 COCO classes (it knows COCO's "bear", not "panda").

**The start model** is trained on:
- 50 real Open Images photos per class (92 images);
- 200 real Open Images photos with no bear or panda in them;
- 396 synthetic bear and panda images (FLUX 3 Klein layout mode, boxes from OWLv2).

Every training uses the same fixed recipe: 1000 optimizer steps from the base detector (about
17 minutes), batch 32, 640 px. You change the data: you add image sets that you generate.

**Goal:** a better detector on photos it has not seen. Two numbers count:
- AP50-95, the mean of bear and panda, x 100: higher is better;
- false alarms: the share of photos without a bear or panda on which the detector fires (any box
  at confidence 0.25): lower is better.

**D_dev** is the only labelled split you see: 194 Open Images photos, 90 with 106 bears and
pandas, 104 without. `evaluate` and `show_failures` show what a model gets wrong there.

**How it is judged:** you submit one model. The image sets it was trained on are added to the
start set of two other data seeds (other real photos), trained again, and scored on a held-out
test set, next to other ways of adding images. Your D_dev numbers are not the score.

{budget_text()}

{ref_text()}

**Generation** (`generate_images`, one set per call, at most {MAX_SET} images):
- subject "bear" or "panda": images with a box, mode "free" (Z-Image-Turbo, about 25 s per
  image) or "layout" (FLUX 3 Klein, the box placed by the prompt, about 45 s per image).
  Without `scenes` the prompts come from templates (varied wild and zoo settings, light,
  viewpoints, photo styles); with `scenes`, each caption is one image's prompt.
- any other subject (a look-alike animal, an object): images with no box, free mode. `scenes`
  are required: one caption per image (cycled). `animals` names what each caption shows, one
  per caption, or one for all (the default is the subject), and each caption must name it:
  "raccoon" for "A raccoon on a log". A group word such as "animal" is refused.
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

    @server.tool()
    @logged
    def evaluate(models: list[str]) -> str:
        """D_dev results of one or more models side by side: AP, false alarms (overall and by
        what Open Images says is in each photo), missed bears and pandas by class and size, and
        bear/panda mix-ups. Models: start0, start1, or your trainings (t01, ...)."""
        if not models:
            raise ToolError("name at least one model")
        return "\n".join(model_block(m, r := get_model(m)[1]) + val_line(r) for m in models)

    @server.tool()
    @logged
    def show_failures(model: str, what: str = "false_alarms", kind: str = "", n: int = 12) -> list:
        """An image sheet of a model's worst D_dev cases. what: false_alarms (photos without a
        bear or panda that got a detection, most confident first), missed (bears and pandas
        with no detection, largest first) or confused (a bear detected as panda or the other way
        round). kind narrows it: a kind from evaluate's false-alarm list, or a class or size for
        missed. Green: true boxes; red: detected as bear; orange: detected as panda."""
        if what not in ("false_alarms", "missed", "confused"):
            raise ToolError("what must be false_alarms, missed or confused")
        run, _ = get_model(model)
        preds = json.loads((run.dir / "preds_dev.json").read_text())
        items = analysis.failures(preds, analysis.kinds("dev"), what, kind)
        n = max(1, min(int(n), 16))
        if not items:
            return [
                f"{model}: no {what.replace('_', ' ')}" + (f" for {kind}" if kind else "") + "."
            ]
        shown = items[:n]
        text = (f"{model}: {len(items)} {what.replace('_', ' ')}" + (f" ({kind})" if kind else "")
                + f", the first {len(shown)} shown. Captions: "
                + "; ".join(f"{k + 1}. {it['why']}" for k, it in enumerate(shown)))  # fmt: skip
        title = f"{model} on D_dev: {what.replace('_', ' ')}" + (f", {kind}" if kind else "")
        return [text, save_sheet(analysis.sheet(shown, title), f"{model}_{what}")]

    @server.tool()
    @logged
    def generate_images(subject: str, n: int, mode: str = "free",
                        scenes: list[str] | None = None, animals: list[str] | None = None,
                        note: str = "") -> str:  # fmt: skip
        """Generate one image set (at most 60 images), then the check. subject: "bear" or
        "panda" for images with a box, anything else for images with no box (then scenes are
        required). mode: free or layout (bear and panda only). scenes: captions, one per image,
        cycled. animals: for images with no box, the animal each caption shows (one per caption,
        or one for all; default: subject); each caption must name it. note: why you want this
        set (kept in the log). Returns a job id; follow it with wait. Every generated image
        counts against the budget."""
        a = arm()
        subject = subject.strip().lower()  # "Bear" is a bear: it gets its box, like "bear"
        if not subject:
            raise ToolError("subject is empty")
        n = int(n)
        if not 1 <= n <= MAX_SET:
            raise ToolError(f"n must be 1-{MAX_SET}")
        if mode not in ("free", "layout"):
            raise ToolError("mode must be free or layout")
        if subject in NAMES and animals:
            raise ToolError("animals are for images with no box; a bear or panda image is "
                            "checked for its subject")  # fmt: skip
        if subject not in NAMES:
            if mode != "free":
                raise ToolError("images without a box are free mode only")
            if not scenes:
                raise ToolError(f"scenes are required for {subject!r}: one caption per image")
            animals = [x.strip() for x in (animals or [subject])]
            if len(animals) not in (1, len(scenes)):
                raise ToolError(f"animals: one per caption ({len(scenes)}) or one for all, "
                                f"not {len(animals)}")  # fmt: skip
            for k, caption in enumerate(scenes):
                why = check.caption_problem(caption, animals[k % len(animals)])
                if why:
                    raise ToolError(f"caption {k + 1}: {why}. The check looks for each "
                                    "image's animal: name it in the caption and in "
                                    "`animals`.")  # fmt: skip
        if rounds:
            if a.trainings_used() >= rounds:
                raise ToolError(f"all {rounds} rounds are used; submit")
            left = round_images - a.round_images_used()
            if n > left:
                raise ToolError(f"{n} images do not fit into this round: {left} of {round_images} "
                                "are left. Train to end the round.")  # fmt: skip
        if a.images_used() + n > budget_images:
            raise ToolError(f"{n} images do not fit: {budget_images - a.images_used()} are left")
        k = sum(1 for r in a.jobs() if r.spec["kind"] == "generate")
        payload = {"subject": subject, "n": n, "mode": mode, "scenes": scenes or [],
                   "animals": animals if subject not in NAMES else [], "note": note,
                   "seed": SEED_BASE.get(a.name, 900) + k
                           + (ROUND_SEED_OFFSET if rounds else 0)}  # fmt: skip
        run = a.start("generate", payload, python=python)
        state["unreported"] = run.run_id
        eta = n * SEC_PER_IMAGE[mode] / 60 + 2
        return (f"Started {run.run_id}: {n} {subject} images, {mode} mode, about {eta:.0f} min "
                f"with the check. Follow it with wait. {budget_line()}")  # fmt: skip

    @server.tool()
    @logged
    def show_images(image_set: str, n: int = 12, dropped: bool = False) -> list:
        """An image sheet of a generated set: kept images with their boxes (green), or with
        dropped=true the images the check dropped, with the reason."""
        run = arm().job(image_set)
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
            items = [{"image": p, "gt": [[c, list(b)] for c, b in read_yolo(label_path(Path(p)))],
                      "why": Path(p).stem} for p in kept]  # fmt: skip
        if not items:
            return [f"{image_set}: no {'dropped' if dropped else 'kept'} images."]
        spec = run.spec
        title = f"{image_set}: {spec['subject']}, {'dropped' if dropped else 'kept'}"
        text = (f"{image_set}: {res['n_kept']} of {res['n_generated']} kept; "
                f"{len(items)} {'dropped' if dropped else 'kept'} shown.")  # fmt: skip
        return [
            text,
            save_sheet(
                analysis.sheet(items, title), f"{image_set}_{'dropped' if dropped else 'kept'}"
            ),
        ]

    @server.tool()
    @logged
    def train(image_sets: list[str] | None = None, train_seed: int = 0, note: str = "") -> str:
        """Train the start set plus the given image sets (your generation job ids) with the fixed
        recipe, then evaluate. An empty list trains the start set alone; leaving image_sets out
        uses every finished image set you have. About 19
        minutes. Returns a job id (the model's name); follow it with wait."""
        a = arm()
        if image_sets is None:
            done = [r.run_id for r in a.jobs() if r.spec["kind"] == "generate"
                    and (r.result or {}).get("state") == "finished"]  # fmt: skip
            image_sets = done
        if rounds and int(train_seed) != 0:
            raise ToolError("the training seed is fixed at 0 in this run")
        lists = []
        for s in dict.fromkeys(image_sets):
            r = a.job(s)
            res = r.result
            if r.spec["kind"] != "generate" or not res or res.get("state") != "finished":
                raise ToolError(f"{s} is not a finished image set")
            lists.append(res["kept_list"])
        if a.trainings_used() + 1 > budget_trainings:
            raise ToolError(f"no trainings left ({budget_trainings} used)")
        if not 0 <= int(train_seed) <= 9:
            raise ToolError("train_seed must be 0-9")
        payload = {"sets": lists, "set_ids": list(dict.fromkeys(image_sets)), "data_seed": 0,
                   "train_seed": int(train_seed), "iters": iters, "note": note,
                   "eval_splits": ["dev", "val"] if rounds else ["dev"]}  # fmt: skip
        if rounds:
            payload["round"] = a.trainings_used() + 1
        run = a.start("train", payload, python=python)
        state["unreported"] = run.run_id
        return (f"Started {run.run_id}: the start set + {', '.join(image_sets) or 'nothing'}, "
                f"training seed {train_seed}, about {TRAIN_MIN} min. Follow it with wait. "
                f"{budget_line()}")  # fmt: skip

    @server.tool()
    @logged
    def wait(job_id: str = "", max_minutes: float = 10) -> str:
        """Wait for a job (default: the running one) to finish, up to max_minutes (at most 15),
        then report it: a set's kept and dropped counts, or a model's D_dev results."""
        a = arm()
        run = a.job(job_id) if job_id else next(
            (r for r in reversed(a.jobs()) if r.result is None and r.alive()), None)  # fmt: skip
        if run is None and not job_id:  # none runs: one that ended and was not reported yet
            run = ended_unreported(a)
        if run is None:
            return "No job is running. " + budget_line()
        a.wait(run, timeout_s=60 * min(float(max_minutes), MAX_WAIT_MIN), poll_s=10)
        res, spec = result_of(run), run.spec  # a worker that died has a failed result by now
        mins = (time.time() - spec["started"]) / 60
        if res is None:
            return f"{run.run_id} is still running ({mins:.0f} min so far)."
        if state["unreported"] == run.run_id:
            state["unreported"] = None
        if res["state"] == "failed":
            return f"{run.run_id} failed: {res.get('error', '')[-600:]}\n{budget_line()}"
        if spec["kind"] == "generate":
            why = ", ".join(f"{k}: {v}" for k, v in res["dropped"].items()) or "none"
            return (f"{run.run_id} done: {res['n_kept']} of {res['n_generated']} {spec['subject']} "
                    f"images kept (dropped: {why}). Use it in train as {run.run_id}. "
                    f"{budget_line()}")  # fmt: skip
        out = f"{run.run_id} done.\n\n" + model_block(run.run_id, res) + val_line(res)
        if rounds and "val" in res:
            out += "\n" + round_report(a, run)
        return out + "\n" + budget_line()

    @server.tool()
    @logged
    def status() -> str:
        """Your image sets and models so far, and the budget."""
        a = arm()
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
        if rounds:
            k = a.trainings_used()
            used = a.round_images_used()
            lines.append(f"\nRound {min(k + 1, rounds)} of {rounds}: "
                         f"{used} of {round_images} images used in it.")  # fmt: skip
        return "\n".join(lines) + "\n\n" + budget_line()

    @server.tool()
    @logged
    def submit_final(model: str, report: str) -> str:
        """Submit the model you trust most (a training of yours, or start0) with a report in
        Markdown. Its image sets are what gets retrained and tested. Once only; nothing may be
        running."""
        a = arm()
        if (a.dir / "final.json").exists():
            raise ToolError("already submitted")
        if any(r.result is None and r.alive() for r in a.jobs()):
            raise ToolError("a job is still running; wait for it first")
        run, res = get_model(model)
        sp = run.spec
        final = {"arm": a.name, "model": model, "sets": sp.get("sets", []),
                 "set_ids": sp.get("set_ids", []), "train_seed": sp.get("train_seed", 0),
                 "dev": res["dev"], "images_used": a.images_used(),
                 "trainings_used": a.trainings_used(), "time": time.time()}  # fmt: skip
        if rounds:
            final["val"] = res.get("val")
            final["rounds"] = [{"model": r.run_id, "round": r.spec.get("round"),
                                "set_ids": r.spec["set_ids"],
                                "dev": {k: (r.result or {}).get("dev", {}).get(k)
                                        for k in ("mean", "fa", "missed")},
                                "val": {k: (r.result or {}).get("val", {}).get(k)
                                        for k in ("mean", "fa", "missed")}}
                               for r in trainings(a)]  # fmt: skip
        (a.dir / "final.json").write_text(json.dumps(final, indent=1))
        (a.dir / "report.md").write_text(report)
        return (
            f"Submitted {model} (image sets: {', '.join(final['set_ids']) or 'none'}). Thank you."
        )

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
    build_server(args.budget_images, args.budget_trainings, root=args.root, iters=args.iters,
                 arms=tuple(args.arms), rounds=args.rounds,
                 round_images=args.round_images).run("stdio")  # fmt: skip


if __name__ == "__main__":
    main()
