"""Experiment B in workflow mode: the rounds setup of the asd-improve server (the same task text,
tools, budget, image check and stop rule as the agents' rounds runs), driven by a fixed loop.
Qwen3.5-9B only writes each round's image sets; the code calls the tools.

Each round r = 1..5:
1. the current model (start0 before round 1) on D_dev: `evaluate`, and `show_failures` sheets of
   its false alarms, misses and bear/panda mix-ups;
2. the plan: Qwen3.5-9B (thinking on, an 8192-token thinking budget, then a forced close) reads
   the task text (`get_task`), the rounds so far with their D_val reports, the D_dev numbers and
   the sheets, and answers with the round's image sets (at most 30 images). An answer that
   `generate_images` would refuse goes back with the reason, at most three answers in all;
3. `generate_images` for each set, `wait`;
4. `train` (every set kept so far, training seed 0), `wait`: D_dev, D_val, the server's round
   report;
5. stop when the server's stop rule is met (less than +1.5 AP on D_val and less than 3 points
   fewer false alarms than the previous round's model), or after round 5.
Submit (fixed before the runs): the round with the fewest D_val false alarms among the rounds
whose D_val AP is at most 1 point below start0's; none: start0. Scoring as for the agents' runs:
scripts/rounds_run.py final <arm> (the sets trained again on data seeds 1 and 2, D_test).

The tools' texts go to the planner. What the code itself decides on, it reads from the job
records the server keeps on disk (spec.json, result.json): which job a call started, what a set
kept, and the stop rule (server.round_verdict, which also words the server's round report).

Resumable: a round's prompt, plan and started jobs are kept in runs/rounds/<arm>/workflow/r<k>/.
A set that the server refuses, or whose generation fails, is noted with the reason in the
round's jobs.json and in the next round's prompt, and the round goes on without it. A failed
training stops the run; it is not counted against the budget, and a restart trains again.
While another run's job has the GPU, the server starts nothing ("... is still running; one at a
time"). That says nothing about the set, so it is not noted: the loop waits for that job and
makes the call again (start_job).

Usage: HF_HUB_OFFLINE=1 uv run python -m agentic_synth.improve.workflow run --arm w1
       uv run python -m agentic_synth.improve.workflow plan --dir <round dir>   (used by run)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import re
import subprocess
import sys
from pathlib import Path

from agentic_synth.config import REPO_ROOT, RUNS_DIR, load_registry
from agentic_synth.data.bears import NAMES
from agentic_synth.improve import check
from agentic_synth.improve.jobs import BUSY, Arm, any_active, result_of
from agentic_synth.improve.server import MAX_SET, round_verdict

ROOT = RUNS_DIR / "rounds"
ROUNDS, ROUND_IMAGES = 5, 30
POLL_S = 10.0  # between two `wait` calls, when one came back before the job had ended
# The end of a refusal that only says another job has the GPU (Arm.start). At the end, and with
# the job's name before it: a refusal that quotes a caption does not end so.
BUSY_END = re.compile(rf"\bjob \S+/\S+ {re.escape(BUSY)}$")
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen's thinking-mode settings
THINK_TOKENS, ANSWER_TOKENS = 8192, 3000  # 8192 as in improve/qwen_agent.py
FORCE = ("\n\nConsidering the limited time, I have to give the answer based on the thinking "
         "directly now.\n</think>\n\n")  # Qwen's recipe for a thinking budget  # fmt: skip

EXAMPLE = ('{"sets": [{"subject": "...", "n": 10, "mode": "free", "animals": ["..."], '
           '"scenes": ["...", "..."]}], "reason": "<one or two sentences>"}')  # fmt: skip
PREAMBLE = f"""You plan the image sets for one round of the task below. A fixed workflow runs the
tools for you. It has already called get_task, and evaluate and show_failures for the current
model: their results are below, and the attached images are the failure sheets. After your
answer it calls generate_images once for each set you write, then train (with every image set
kept so far, training seed 0), then reports the round on D_val. You call no tools: you only
write this round's sets.

Answer with JSON only, no other text:
{EXAMPLE}
- subject: "bear" or "panda" for images with a box; any other subject for images with no box.
- n: the images in the set; all sets together at most {ROUND_IMAGES} this round.
- mode: "free", or "layout" for bear and panda only.
- scenes: one caption per image (cycled if there are fewer than n). Required for subjects other
  than bear and panda, and each caption must name its animal.
- animals: for images with no box, the animal each caption shows (one per caption, or one for
  all). Leave it out for bear and panda."""


class ToolFailed(Exception):
    pass


class JobFailed(RuntimeError):
    pass


# --- the planner (a subprocess per round, so its memory is free while jobs run) -----------------


def load_planner():
    from mlx_vlm import load

    return load(load_registry()["vlm"]["judge"]["hf_repo"])


def ask_planner(model, proc, text: str, images: list[str]) -> str:
    """Thinking, </think>, answer. Thinking past THINK_TOKENS is closed (FORCE) and the model
    answers from it; an answer cut at the limit is continued once."""
    import mlx.core as mx
    from mlx_vlm import generate

    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=True)  # fmt: skip

    def gen(p: str, n: int) -> tuple[str, bool]:
        r = generate(model, proc, p, image=images, max_tokens=n, verbose=False, **SAMPLING)
        return getattr(r, "text", r), getattr(r, "generation_tokens", 0) >= n

    out, cut = gen(prompt, THINK_TOKENS)
    if "</think>" not in out:
        out += FORCE
        out += gen(prompt + out, ANSWER_TOKENS)[0]
    elif cut:
        out += gen(prompt + out, ANSWER_TOKENS)[0]
    mx.clear_cache()
    return out


def parse_plan(answer: str) -> dict:
    """The planner's JSON, checked as generate_images would check it; raises ValueError with the
    reason, which goes back to the planner."""
    m = re.search(r"\{.*\}", answer, flags=re.S)
    if not m:
        raise ValueError("no JSON object")
    p = json.loads(m.group(0))
    raw = p.get("sets", [])
    if not isinstance(raw, list) or not all(isinstance(s, dict) for s in raw):
        raise ValueError('"sets" must be a list of objects')
    sets = []
    for k, s in enumerate(raw):
        subject = str(s.get("subject") or "").strip().lower()
        if not subject:
            raise ValueError(f"set {k + 1}: the subject is empty")
        for key in ("scenes",) if subject in NAMES else ("scenes", "animals"):
            if not isinstance(s.get(key) or [], list):  # a string would be read letter by letter
                raise ValueError(f"set {k + 1} ({subject}): {key} must be a list")
            if not all(isinstance(x, str) for x in s.get(key) or []):
                # str() of a number, a list or an object would go to the generator as a caption
                raise ValueError(f"set {k + 1} ({subject}): {key} must be a list of strings")
        try:
            n = int(s.get("n", 0))
        except (TypeError, ValueError, OverflowError):  # OverflowError: 1e999, JSON's Infinity
            n = 0
        if n < 1:  # generate_images refuses it; leaving the set out would hide that
            raise ValueError(f"set {k + 1} ({subject}): n must be 1-{MAX_SET}, "
                             f"not {s.get('n')!r}")  # fmt: skip
        mode = str(s.get("mode", "free")).strip().lower()
        scenes = [str(x).strip() for x in s.get("scenes") or [] if str(x).strip()]
        if mode not in ("free", "layout") or (mode == "layout" and subject not in NAMES):
            mode = "free"
        out = {"subject": subject, "n": min(n, MAX_SET), "mode": mode, "scenes": scenes}
        if subject not in NAMES:
            animals = [str(x).strip() for x in s.get("animals") or [] if str(x).strip()]
            animals = animals or [subject]
            if not scenes:
                raise ValueError(f"set {k + 1} ({subject}): scenes are required")
            n_a, n_s = len(animals), len(scenes)
            if n_a not in (1, n_s):
                raise ValueError(f"set {k + 1} ({subject}): animals must be one per caption or "
                                 f"one for all, not {n_a} for {n_s} captions")  # fmt: skip
            for i, caption in enumerate(scenes):
                why = check.caption_problem(caption, animals[i % len(animals)])
                if why:
                    raise ValueError(f"set {k + 1} ({subject}), caption {i + 1}: {why}")
            out["animals"] = animals
        sets.append(out)
    if not sets:
        raise ValueError("no usable set")
    if len(sets) > ROUND_IMAGES:  # scaled down, a set would be left with no image
        raise ValueError(f"{len(sets)} sets for a round of {ROUND_IMAGES} images")
    total = sum(s["n"] for s in sets)
    if total > ROUND_IMAGES:  # scale down to the round's budget, each set keeping at least 1
        for s in sets:
            s["n"] = max(1, s["n"] * ROUND_IMAGES // total)
        while sum(s["n"] for s in sets) > ROUND_IMAGES:
            max(sets, key=lambda s: s["n"])["n"] -= 1
    return {"sets": sets, "reason": str(p.get("reason", ""))[:600]}


def step_plan(d: Path) -> None:
    text = (d / "prompt.txt").read_text()
    sheets = json.loads((d / "sheets.json").read_text())
    model, proc = load_planner()
    err = ""
    for attempt in range(3):
        ask = text + (f"\n\nYour last answer was not usable: {err}. Answer with the JSON only."
                      if err else "")  # fmt: skip
        raw = ask_planner(model, proc, ask, sheets)
        (d / f"planner_raw_{attempt}.txt").write_text(raw)
        try:
            plan = parse_plan(raw.split("</think>")[-1])
            break
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            err = str(e)
    else:
        raise RuntimeError(f"no usable plan after 3 answers ({err})")
    (d / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"plan {d.name}:", json.dumps(plan)[:1500], flush=True)


# --- the loop -----------------------------------------------------------------------------------


async def tool(session, name: str, **args) -> tuple[str, list[bytes]]:
    res = await session.call_tool(name, args, read_timeout_seconds=3600)
    texts, images = [], []
    for item in res.content or []:
        if getattr(item, "type", "") == "image":
            images.append(base64.b64decode(item.data))
        elif getattr(item, "text", None):
            texts.append(item.text)
    text = "\n".join(texts)
    if getattr(res, "is_error", False):  # the SDK puts its own words before the tool's reason
        raise ToolFailed(f"{name}: {text.removeprefix(f'Error executing tool {name}: ')}")
    return text, images


async def wait_job(session, arm: str, job_id: str) -> tuple[str, dict]:
    """Wait until a job has ended: the `wait` tool's report and the job's result. JobFailed if
    it failed; a worker that ended without a result has failed too (jobs.result_of)."""
    while True:
        text, _ = await tool(session, "wait", job_id=job_id, max_minutes=15)
        res = job_result(arm, job_id)
        if res is not None:
            if res.get("state") != "finished":
                raise JobFailed(f"{job_id}: {text[-600:]}")
            return text, res
        await asyncio.sleep(POLL_S)  # `wait` came back before the job ended: do not spin on it


def job_ids(arm: str) -> set[str]:
    return {r.run_id for r in Arm(arm, ROOT).jobs()}


def new_job(arm: str, before: set[str], kind: str) -> str:
    """The job a tool call has just started: the one job of this kind that the arm did not have
    before the call. The server writes a job's spec.json as it starts it."""
    new = [r.run_id for r in Arm(arm, ROOT).jobs()
           if r.run_id not in before and r.spec["kind"] == kind]  # fmt: skip
    if len(new) != 1:
        raise RuntimeError(f"one new {kind} job expected after the call, found {new or 'none'}")
    return new[0]


def job_result(arm: str, job_id: str) -> dict | None:
    return result_of(Arm(arm, ROOT).job(job_id))


async def start_job(session, arm: str, name: str, kind: str, /, **args) -> str:
    """Call a tool that starts a job (generate_images, train): the new job's id, from the job
    records. The server runs one job at a time over the whole jobs folder. While another job
    has the GPU its refusal is no answer to this request, so it is not passed on: the call waits
    until no job runs and is made again. Any other refusal is ToolFailed, as from `tool`."""
    while True:
        before = job_ids(arm)
        try:
            await tool(session, name, **args)
        except ToolFailed as e:
            if not BUSY_END.search(str(e)):
                raise
            print(f"{e}: waiting for that job, then calling {name} again", flush=True)
            await asyncio.sleep(POLL_S)  # at least once: never spin on the refusal
            while any_active(ROOT) is not None:
                await asyncio.sleep(POLL_S)
            continue
        return new_job(arm, before, kind)


def note_kept(arm: str, s: dict) -> None:
    """What a set of the round's jobs.json kept, from its job's result. A set that the server
    refused (no job) or whose generation failed kept nothing, and says so."""
    res = job_result(arm, s["job"]) if s["job"] else None
    done = res is not None and res.get("state") == "finished"
    s["kept"] = res["n_kept"] if done else 0
    if s["job"] and res is not None and not done:
        s["failed"] = str(res.get("error", ""))[-300:]


def set_text(s: dict) -> str:
    """A set of an earlier round, for the planner: what was asked for and what came of it."""
    if s.get("refused"):
        return f"{s['subject']} {s['n']} (refused by the server: {s['refused']})"
    if s.get("failed"):
        return f"{s['subject']} {s['n']} (its generation failed: kept 0)"
    return f"{s['subject']} {s['n']} (kept {s['kept']})"


def history_text(rounds: list[dict]) -> str:
    if not rounds:
        return "No rounds yet: this is round 1, and the current model is start0."
    lines = []
    for h in rounds:
        sets = ", ".join(set_text(s) for s in h["sets"])
        lines.append(f"Round {h['round']}: sets {sets or 'none'}; model {h['model']}.\n"
                     f"{h['report']}")  # fmt: skip
    return "\n\n".join(lines)


def pick_round(rounds: list[dict], start_val: dict) -> dict | None:
    """The round to submit, by the rule fixed before the runs: the fewest D_val false alarms
    among the rounds whose D_val AP is at most 1 point below start0's (of equal ones, the higher
    AP). None if no round is: start0 is submitted."""
    ok = [h for h in rounds if h["val"]["mean"] >= start_val["mean"] - 1.0]
    return min(ok, key=lambda h: (h["val"]["fa"], -h["val"]["mean"])) if ok else None


async def run(arm: str) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    d = ROOT / arm / "workflow"
    d.mkdir(parents=True, exist_ok=True)
    (ROOT / f"ready_{arm}").touch()
    server = StdioServerParameters(
        command=sys.executable, cwd=REPO_ROOT,
        args=["-m", "agentic_synth.improve.server", "--root", str(ROOT), "--rounds", str(ROUNDS),
              "--round-images", str(ROUND_IMAGES), "--arms", arm],
    )  # fmt: skip
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        task, _ = await tool(session, "get_task", arm=arm)
        (d / "task.txt").write_text(task)
        hist_path = d / "rounds.json"
        rounds = json.loads(hist_path.read_text()) if hist_path.exists() else []
        model = rounds[-1]["model"] if rounds else "start0"
        stop = rounds[-1]["stop"] if rounds else False
        for r in range(len(rounds) + 1, ROUNDS + 1):
            if stop:
                break
            rd = d / f"r{r}"
            rd.mkdir(exist_ok=True)
            jobs_path = rd / "jobs.json"
            new = {"sets": [], "train": None}
            jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else new
            if not (rd / "plan.json").exists():
                ev, _ = await tool(session, "evaluate", models=[model])
                sheets, caps = [], []
                for what in ("false_alarms", "missed", "confused"):
                    txt, imgs = await tool(session, "show_failures", model=model, what=what, n=12)
                    caps.append(txt)
                    for i, b in enumerate(imgs):
                        p = rd / f"{what}_{i}.png"
                        p.write_bytes(b)
                        sheets.append(str(p))
                text = (PREAMBLE + "\n\n# The task (get_task)\n\n" + task
                        + "\n\n# The rounds so far\n\n" + history_text(rounds)
                        + f"\n\n# The current model ({model}) on D_dev (evaluate)\n\n" + ev
                        + "\n\n# The failure sheets (show_failures), in the order of the images\n\n"
                        + "\n\n".join(caps))  # fmt: skip
                (rd / "prompt.txt").write_text(text)
                (rd / "sheets.json").write_text(json.dumps(sheets))
                subprocess.run([sys.executable, "-m", "agentic_synth.improve.workflow", "plan",
                                "--dir", str(rd)], check=True, cwd=REPO_ROOT)  # fmt: skip
            plan = json.loads((rd / "plan.json").read_text())
            for k, s in enumerate(plan["sets"]):
                fresh = k == len(jobs["sets"])  # else: started before a restart
                if fresh:
                    args = {key: s[key] for key in ("subject", "n", "mode")}
                    args |= {"scenes": s["scenes"] or None, "note": f"workflow round {r}"}
                    if "animals" in s:
                        args["animals"] = s["animals"]
                    entry = {"subject": s["subject"], "n": s["n"], "job": None}
                    try:
                        entry["job"] = await start_job(session, arm, "generate_images",
                                                       "generate", **args)  # fmt: skip
                    except ToolFailed as e:  # the round goes on without the set, and says why
                        entry["refused"] = str(e).removeprefix("generate_images: ")[:300]
                        print(f"round {r} set {k + 1} refused: {e}", flush=True)
                    jobs["sets"].append(entry)
                    jobs_path.write_text(json.dumps(jobs, indent=1))
                entry = jobs["sets"][k]
                if entry["job"] and (fresh or job_result(arm, entry["job"]) is None):
                    with contextlib.suppress(JobFailed):  # note_kept records a failure
                        await wait_job(session, arm, entry["job"])
                note_kept(arm, entry)
                if entry.get("failed"):
                    print(f"round {r} set {k + 1} ({entry['job']}) failed: {entry['failed']}",
                          flush=True)  # fmt: skip
            if (jobs["train"] and (job_result(arm, jobs["train"]) or {}).get("state")
                    not in (None, "finished")):  # fmt: skip
                # found failed after a restart: it was not counted, so the round trains again
                jobs.setdefault("failed_trainings", []).append(jobs["train"])
                jobs["train"] = None
            if not jobs["train"]:
                jobs["train"] = await start_job(session, arm, "train", "train",
                                                note=f"workflow round {r}")  # fmt: skip
                jobs_path.write_text(json.dumps(jobs, indent=1))
            report, res = await wait_job(session, arm, jobs["train"])
            a = Arm(arm, ROOT)
            stop = round_verdict(a, a.job(jobs["train"]))["stop"] or r == ROUNDS
            rounds.append({"round": r, "sets": jobs["sets"], "model": jobs["train"],
                           "dev": res["dev"], "val": res["val"], "report": report,
                           "stop": stop})  # fmt: skip
            hist_path.write_text(json.dumps(rounds, indent=1))
            model = jobs["train"]
            print(f"round {r}: {model}, D_val AP {res['val']['mean']:.1f}, false alarms "
                  f"{res['val']['fa']:.1f}%, stop {stop}", flush=True)  # fmt: skip
        if not (ROOT / arm / "final.json").exists():
            pick = pick_round(rounds, Arm("reference", ROOT).job("start0").result["val"])
            name = pick["model"] if pick else "start0"
            why = (f"round {pick['round']}: the fewest D_val false alarms "
                   f"({pick['val']['fa']:.1f}%) among the rounds within 1 AP of start0 on D_val "
                   f"(AP {pick['val']['mean']:.1f})"
                   if pick else "no round within 1 AP of start0 on D_val")  # fmt: skip
            report = (f"Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. "
                      f"{len(rounds)} rounds. Submitted {name}: {why}.")  # fmt: skip
            txt, _ = await tool(session, "submit_final", model=name, report=report)
            (d / "submitted.txt").write_text(txt)
            print("submitted", name, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "plan"])
    ap.add_argument("--arm", help="run: the arm, e.g. w1")
    ap.add_argument("--dir", type=Path, help="plan: the round's directory")
    a = ap.parse_args()
    if a.step == "plan":
        if a.dir is None:
            ap.error("plan needs --dir")
        step_plan(a.dir)
    else:
        if not a.arm:
            ap.error("run needs --arm")
        asyncio.run(run(a.arm))


if __name__ == "__main__":
    main()
