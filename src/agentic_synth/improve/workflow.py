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
Submit (fixed before the runs; rules.pick_round): the round with the fewest D_val false alarms
among the rounds whose D_val AP is at most 1 point below start0's; none: start0. Scoring as for
the agents' runs:
scripts/rounds_run.py final <arm> (the sets trained again on data seeds 1 and 2, D_test).

Stop rule v2 (an arm with stop = 2 in configs/runs.toml, e.g. b6, w5): step 5 stops after two
weak rounds in a row, or after round 5. A weak round is one that fails the same rule against the
best D_val model so far, start0 among them, not against the previous round's
(rules.verdicts). The rest is the same loop, and the submit rule is the same: it already
picked the best round on D_val, not the last one. A restart reads each round's stop from
rounds.json, which has the v2 verdict of every round (weak, weak rounds in a row, best model).

The tools' texts go to the planner. What the code itself decides on, it reads from the job
records the server keeps on disk (spec.json, result.json): which job a call started, what a set
kept, and the stop rule (server.round_verdict, which also words the server's round report;
the rule itself is improve/rules.py's).

Resumable: a round's prompt, plan and started jobs are kept in runs/rounds/<arm>/workflow/r<k>/.
A set that the server refuses, or whose generation fails, is noted with the reason in the
round's jobs.json and in the next round's prompt, and the round goes on without it. A failed
training stops the run; it is not counted against the budget, and a restart trains again.
While another run's job has the GPU, the server starts nothing ("... is still running; one at a
time"). That says nothing about the set, so it is not noted: the loop waits for that job and
makes the call again (start_job).

A blind-discovery run (an arm with blind = true in configs/runs.toml, e.g. b1): the server's
tools do not say what is in the photos behind the false alarms (server.BlindSession), so step 1
finds it out. The loop pages through the false alarms (`show_failures`, up to BLIND_PAGES pages
of 12), shows each photo on its own to Qwen3.5-9B with the question LOOK, and gives the planner
the answers, one line per photo and counted by name, after the sheets (of the false alarms, the
first page's). The rest is the same loop. The naming log, for scoring the names after the run:
runs/rounds/<arm>/blind/naming_r<k>.json has, per photo, what the VLM said; for b1-b10 also what
Open Images says (true_kind), which the loop read from the server's shown.jsonl. The planner got
the first and never the second.

From b11 on (the next queue), the photos come from the server: `show_photo` gives each one on
its own with the detector's boxes drawn in, and what it was detected as, and nothing else. The
loop no longer reads shown.jsonl, and its naming log has the photo's case and no kind:
scripts/blind_kinds.py, the scorer, adds the kinds from shown.jsonl after the run.

LOOK asks for a description without the box, since 2026-12-02, after b13. Up to then it asked
for "what it is and where it is", and the VLM often answered "A raccoon is in the red bounding
box" or "... in the center of the image"; the planner copied such answers into 25 image sets'
captions in b1-b13, and the generator drew, for one, a raccoon in a red crate. On 64 stored
look photos of b11-b13 (scratch study), the new question's descriptions named the box or the
image in none (the old ones in 24), and gave the same name for 55.

Check v3 (check = 3 in configs/runs.toml, b11-b15): the plan check also refuses a bear or panda
set whose caption names another animal (check.positive_problem), as the server does.

An open-loop run (mode "open", o1-o5): one round of up to OPEN_IMAGES images and one training.
The planner gets the task text and OPEN_PREAMBLE, and no model's results: the loop calls neither
`evaluate` nor `show_failures` (run with open_loop). The rest is the same: the plan check, the
sets, the training and the submit rule.

Usage: HF_HUB_OFFLINE=1 uv run python -m agentic_synth.improve.workflow run --arm w1
       uv run python -m agentic_synth.improve.workflow plan --dir <round dir>   (used by run)
       uv run python -m agentic_synth.improve.workflow look --dir <round dir>   (blind runs)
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
from collections import Counter
from pathlib import Path

from agentic_synth.config import REPO_ROOT, RUNS_DIR, hub_pin, load_registry
from agentic_synth.data.bears import NAMES
from agentic_synth.improve import check
from agentic_synth.improve.jobs import BUSY, Arm, any_active, result_of
from agentic_synth.improve.rules import BEST_AP, pick_round
from agentic_synth.improve.server import (
    BLIND_ARMS,
    MAX_SET,
    OPEN_ARMS,
    PHOTO_PX,
    REGISTRY,
    STOP2_ARMS,
    round_verdict,
)

ROOT = RUNS_DIR / "rounds"
ROUNDS, ROUND_IMAGES = 5, 30
OPEN_IMAGES = ROUNDS * ROUND_IMAGES  # an open-loop run's one round: the rounds runs' budget
POLL_S = 10.0  # between two `wait` calls, when one came back before the job had ended
# The end of a refusal that only says another job has the GPU (Arm.start). At the end, and with
# the job's name before it: a refusal that quotes a caption does not end so.
BUSY_END = re.compile(rf"\bjob \S+/\S+ {re.escape(BUSY)}$")
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen's thinking-mode settings
THINK_TOKENS, ANSWER_TOKENS = 8192, 3000  # 8192 as in improve/qwen_agent.py
FORCE = (
    "\n\nConsidering the limited time, I have to give the answer based on the thinking "
    "directly now.\n</think>\n\n"
)  # Qwen's recipe for a thinking budget

EXAMPLE = (
    '{"sets": [{"subject": "...", "n": 10, "mode": "free", "animals": ["..."], '
    '"scenes": ["...", "..."]}], "reason": "<one or two sentences>"}'
)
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

# --- a blind-discovery run's words ---------------------------------------------------------------
# Its second paragraph is on the plan check's rules, in the words of PREAMBLE's list below it.
# The other runs' planner copied the animals' names from `evaluate`; a blind run's planner
# makes them up, and b1's first three answers were all sent back: 10 animals for 30 captions,
# then "red_panda" and "ring_tailed_lemur" for captions with "red panda" and "ring-tailed
# lemur". No stored answer of w1-w4 has such a name.
BLIND_AT = "write this round's sets.\n"  # PREAMBLE's first paragraph ends here
BLIND_PREAMBLE = PREAMBLE.replace(
    BLIND_AT,
    BLIND_AT
    + """
This is a blind run: no tool says what is in the photos behind the false alarms. The workflow
has shown each of those photos, on its own, to a VLM and asked what the detector's box holds.
Its answers are below, after the sheets; nobody checked them. Find out from them and from the
sheets what the detector takes for a bear or a panda, and plan the sets from that.

The animals' names are yours to write here, so mind the check of your answer: a name is plain
words, written the same way in `animals` and in its captions ("grey heron" for "A grey heron on
a log", never "grey_heron"); every caption is a full sentence that has its animal's name in it;
and `animals` has one name for the whole set or exactly one per caption.
""",
)
if BLIND_PREAMBLE.count("This is a blind run") != 1:
    raise RuntimeError("PREAMBLE has no place for the blind run's paragraph")
# --- an open-loop run's words: its first paragraph in place of PREAMBLE's, the blind run's on the
# names, and PREAMBLE's list with the budget of its one round.
OPEN_FIRST = """You plan every image set for the task below, all at once. A fixed workflow runs
the tools for you. It has called get_task, and it shows you no model's results and no failure
sheets. After your answer it calls generate_images once for each set you write, then train
once (with every image set kept), and the run ends: there is no second round. You call no
tools: you only write the sets.

Plan from the task and from what you know: what a detector of bears and giant pandas, trained
on few real photos, may take for a bear or a panda, and which bears and pandas it may miss.
"""
OPEN_PREAMBLE = OPEN_FIRST + BLIND_PREAMBLE[
    BLIND_PREAMBLE.index("\nThe animals' names are yours") :
].replace(
    f"all sets together at most {ROUND_IMAGES} this round",
    f"all sets together at most {OPEN_IMAGES}",
)
if f"at most {OPEN_IMAGES}." not in OPEN_PREAMBLE or "this round" in OPEN_PREAMBLE:
    raise RuntimeError("PREAMBLE's budget line has changed: OPEN_PREAMBLE cannot take it")
BLIND_PAGES, PAGE_N = 4, 12  # the false alarms a blind run names: the 48 most confident
LOOK_PX, NAME_TOKENS = PHOTO_PX, 160
LOOK = (
    "A detector drew the red or orange box in this photo and called what is in it a bear or a "
    "giant panda. That is wrong: the photo shows no bear and no giant panda. What is in the "
    "box? Answer with JSON only, no other text: "
    '{"name": "<what it is, one to three words>", '
    '"description": "<one sentence: what it is and what is around it, as a caption for a '
    'photo of it; do not mention the box, the image or where in the image it is>"}'
)


class ToolFailed(Exception):
    pass


class JobFailed(RuntimeError):
    pass


# --- the planner (a subprocess per round, so its memory is free while jobs run) -----------------


def load_planner():
    from mlx_vlm import load

    repo = load_registry()["vlm"]["judge"]["hf_repo"]
    return load(repo, **hub_pin(repo))


def ask_planner(model, proc, text: str, images: list[str]) -> str:
    """Thinking, </think>, answer. Thinking past THINK_TOKENS is closed (FORCE) and the model
    answers from it; an answer cut at the limit is continued once."""
    import mlx.core as mx
    from mlx_vlm import generate

    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    prompt = proc.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )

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


# A caption may name its animal otherwise than the plan does (Open Images' "cattle" in a caption
# saying "a cow"). Only a plan the check would refuse is changed: for such a caption the planner
# (NAMER_TEXT) says which words of the caption name the animal, and the check then looks for
# those words. What it says is taken only if the words are in the caption, as they are, and are
# neither a bear or panda nor a group word; else the plan is refused as before.
NAMER_TEXT = (
    "An image will be generated from this caption alone: {caption!r}\n"
    "Is the animal in it one of these, perhaps by another name: {animals}? If it is, answer "
    "with the words of the caption that name it, copied exactly. If it is not, answer NONE."
)


def name_in(caption: str, animals: list[str], namer=None) -> str:
    """The words of `caption` that name one of `animals`, or "": the animal's own name if the
    caption has it (the longest first, so "red panda" wins over "panda"), else what namer(caption,
    animals) says, if it passes the checks above. namer: None in tests and outside a planner."""
    low = caption.lower()
    for a in sorted(animals, key=len, reverse=True):
        if a.strip() and a.lower() in low:
            return a
    if namer is None:
        return ""
    w = " ".join(str(namer(caption, animals) or "").strip().strip(".\"'").split())
    if not w or w.upper() == "NONE" or w.lower() not in low:
        return ""
    return "" if check.caption_problem(caption, w) else w


def mend_names_in(scenes: list[str], animals: list[str], namer=None) -> list[str]:
    """animals, mended where the check would refuse them: a caption that does not name its animal
    word for word gets the words it uses (name_in), and animals neither one per caption nor one
    for all are matched to the captions when every caption names one of them. Unchanged if the
    check takes them as they are, or if a caption names none."""
    if not scenes:
        return animals
    one = len(animals) in (1, len(scenes))
    per = [animals[k % len(animals)] for k in range(len(scenes))] if one else None
    if per and all(a.lower() in c.lower() for a, c in zip(per, scenes, strict=True)):
        return animals
    found = [
        a if per and a.lower() in c.lower() else name_in(c, [a] if per else animals, namer)
        for c, a in zip(scenes, per or scenes, strict=True)
    ]
    return found if all(found) else animals


def parse_plan(
    answer: str,
    example: str = check.EXAMPLE,
    mend_names: bool = False,
    namer=None,
    check3: bool = False,
    budget: int = ROUND_IMAGES,
) -> dict:
    """The planner's JSON, checked as generate_images would check it; raises ValueError with the
    reason, which goes back to the planner. A set with no box is refused by the server's own
    rule (check.set_problem); what the server would refuse and the code can mend, a mode or a
    count out of range, is mended here. example: the animal a reason names as an example.
    mend_names (blind runs, from b2 on): a label-like name, red_panda, is read as red panda.
    namer: asked when a caption names its animal otherwise (mend_names_in).
    check3 (check v3): a bear or panda set's caption that names another animal is refused, as
    the server refuses it (check.positive_problem). budget: the round's images (OPEN_IMAGES in
    an open-loop run)."""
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
            raise ValueError(f"set {k + 1} ({subject}): n must be 1-{MAX_SET}, not {s.get('n')!r}")
        mode = str(s.get("mode", "free")).strip().lower()
        scenes = [str(x).strip() for x in s.get("scenes") or [] if str(x).strip()]
        if mode not in ("free", "layout") or (mode == "layout" and subject not in NAMES):
            mode = "free"
        out = {"subject": subject, "n": min(n, MAX_SET), "mode": mode, "scenes": scenes}
        if subject in NAMES and check3:
            for i, caption in enumerate(scenes):
                why = check.positive_problem(caption, subject)
                if why:
                    raise ValueError(f"set {k + 1} ({subject}), caption {i + 1}: {why}")
        if subject not in NAMES:
            animals = [str(x).strip() for x in s.get("animals") or [] if str(x).strip()]
            if mend_names:  # a blind planner invents the names and may write them as labels
                animals = [" ".join(a.replace("_", " ").split()) for a in animals]
            animals = mend_names_in(scenes, animals, namer)
            animals = animals or [subject]
            what, i, why = check.set_problem(scenes, animals, example) or ("", 0, "")
            if what == "scenes":
                raise ValueError(f"set {k + 1} ({subject}): scenes are required")
            if what == "animals":
                raise ValueError(
                    f"set {k + 1} ({subject}): animals must be one per caption or one for all, "
                    f"not {len(animals)} for {len(scenes)} captions"
                )
            if what == "caption":
                raise ValueError(f"set {k + 1} ({subject}), caption {i + 1}: {why}")
            out["animals"] = animals
        sets.append(out)
    if not sets:
        raise ValueError("no usable set")
    if len(sets) > budget:  # scaled down, a set would be left with no image
        raise ValueError(f"{len(sets)} sets for a round of {budget} images")
    total = sum(s["n"] for s in sets)
    if total > budget:  # scale down to the round's budget, each set keeping at least 1
        for s in sets:
            s["n"] = max(1, s["n"] * budget // total)
        while sum(s["n"] for s in sets) > budget:
            max(sets, key=lambda s: s["n"])["n"] -= 1
    return {"sets": sets, "reason": str(p.get("reason", ""))[:600]}


PLAN_ANSWERS = 5  # the planner's answers per round before the run stops
PLAN_HINT = (
    'Fix only that: every set needs its scenes (full-sentence captions); "animals" is one '
    "name for all captions or one per caption, as many as the captions; and each caption must "
    "contain its animal's name word for word."
)
PLAN_HINT_V3 = PLAN_HINT.removesuffix(".") + (
    "; and a bear or panda set's captions show a bear or a giant panda and no other animal."
)


def step_plan(
    d: Path, blind: bool = False, check3: bool = False, budget: int = ROUND_IMAGES
) -> None:
    """The round's plan (plan.json) from prompt.txt and the sheets. blind: a blind or an
    open-loop run, whose planner writes the names itself. check3, budget: as parse_plan's."""
    example = check.BLIND_EXAMPLE if blind else check.EXAMPLE
    hint = PLAN_HINT_V3 if check3 else PLAN_HINT
    text = (d / "prompt.txt").read_text()
    sheets = json.loads((d / "sheets.json").read_text())
    model, proc = load_planner()
    named: dict = {}

    def namer(caption: str, animals: list[str]) -> str:  # one question per caption and animals
        key = (caption, tuple(animals))
        if key not in named:
            q = NAMER_TEXT.format(caption=caption, animals=", ".join(animals))
            named[key] = ask_planner(model, proc, q, []).split("</think>")[-1].strip()
            with (d / "namer.jsonl").open("a") as f:
                f.write(
                    json.dumps({"caption": caption, "animals": animals, "said": named[key]}) + "\n"
                )
        return named[key]

    err = ""
    for attempt in range(PLAN_ANSWERS):
        ask = text + (
            f"\n\nYour last answer was not usable: {err}. {hint} Answer with the JSON only."
            if err
            else ""
        )
        raw = ask_planner(model, proc, ask, sheets)
        (d / f"planner_raw_{attempt}.txt").write_text(raw)
        try:
            plan = parse_plan(
                raw.split("</think>")[-1], example, blind, namer, check3=check3, budget=budget
            )
            break
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            err = str(e)
    else:
        raise RuntimeError(f"no usable plan after {PLAN_ANSWERS} answers ({err})")
    (d / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"plan {d.name}:", json.dumps(plan)[:1500], flush=True)


# --- a blind run: what the false-alarm photos show (a subprocess per round, as the planner) -------


def ask_look(model, proc, image: str) -> str:
    """The VLM's answer to LOOK for one photo: no thinking, no sampling."""
    import mlx.core as mx
    from mlx_vlm import generate

    content = [{"type": "image"}, {"type": "text", "text": LOOK}]
    prompt = proc.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    r = generate(
        model, proc, prompt, image=[image], max_tokens=NAME_TOKENS, temperature=0.0, verbose=False
    )
    mx.clear_cache()
    return getattr(r, "text", r)


def parse_name(answer: str) -> dict:
    """{"name", "description"} from the VLM's answer about one photo. An answer that is not
    that JSON has no name, and its text is the description: the planner reads it as it is."""
    text = answer.split("</think>")[-1].strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        p = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        p = None
    if not isinstance(p, dict):
        return {"name": "", "description": " ".join(text.split())[:300]}
    name, desc = (p.get(k) if isinstance(p.get(k), str) else "" for k in ("name", "description"))
    return {"name": " ".join(name.split())[:60], "description": " ".join(desc.split())[:300]}


def step_look(d: Path) -> None:
    """look.json's photos, each with the detector's boxes drawn in (look/case_<n>.png, as
    show_photo gave it), shown to the VLM one at a time: its answers to looked.json."""
    cases = json.loads((d / "look.json").read_text())
    model, proc = load_planner()
    out = []
    for c in cases:
        png = d / "look" / f"case_{c['case']:02d}.png"
        raw = ask_look(model, proc, str(png))
        out.append({"case": c["case"], "raw": raw} | parse_name(raw))
        print(f"look {d.name} case {c['case']}: {out[-1]['name']!r}", flush=True)
    (d / "looked.json").write_text(json.dumps(out, indent=1))


def name_key(name: str) -> str:
    """A name as it is counted: lower case, without an article."""
    return re.sub(r"^(a|an|the)\s+", "", " ".join(name.lower().split()).strip(" ."))


def seen_text(cases: list[dict], looked: list[dict], total: int) -> str:
    """For the planner: what the VLM said of each false-alarm photo, and its names counted.
    cases: each photo's number and what it was detected as ("bear 0.87", show_photo's most
    confident box)."""
    if not cases:
        return "The current model has no false alarms on D_dev: there was no photo to look at."
    lines = []
    for c, x in zip(cases, looked, strict=True):
        lines.append(
            f"{c['case']}. {x['name'] or '(no name)'}: {x['description'] or '(no description)'} "
            f"(detected as {c['detected']})"
        )
    counts = Counter(name_key(x["name"]) or "(no name)" for x in looked)
    which = (
        f"All {total} false alarms"
        if len(cases) == total
        else f"The {len(cases)} most confident of the {total} false alarms"
    )
    return (
        f"{which}, the most confident first (the false-alarm sheet shows cases 1-"
        f"{min(PAGE_N, len(cases))}):\n\n"
        + "\n".join(lines)
        + "\n\nThe names counted: "
        + ", ".join(f"{k} {v}" for k, v in counts.most_common())
        + "."
    )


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
    new = [
        r.run_id for r in Arm(arm, ROOT).jobs() if r.run_id not in before and r.spec["kind"] == kind
    ]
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
        lines.append(
            f"Round {h['round']}: sets {sets or 'none'}; model {h['model']}.\n{h['report']}"
        )
    return "\n\n".join(lines)


# show_failures' text on a page of false alarms, and show_photo's on its most confident box
FA_PAGE = re.compile(r": (\d+) false alarms, cases (\d+)-(\d+) shown \(page (\d+) of (\d+)\)")
DETECTED = re.compile(r"detected as (\w+ [0-9.]+)")


async def look_at_failures(session, arm: str, model: str, rd: Path, r: int) -> tuple:
    """Step 1 of a blind run's round, after `evaluate`: the sheets and their captions for the
    planner, as in the other runs (of the false alarms, the first page's), and the text of what
    the VLM saw in every false-alarm photo of up to BLIND_PAGES pages (seen_text). The photos
    come from show_photo, one call each, and nothing of what the server knows about them goes
    further than its tools' answers. Writes the naming log, <arm>/blind/naming_r<r>.json: each
    photo's case with the VLM's name and description; scripts/blind_kinds.py adds the kinds."""
    sheets, caps, numbers, total = [], [], [], 0
    for page in range(1, BLIND_PAGES + 1):
        txt, imgs = await tool(
            session, "show_failures", model=model, what="false_alarms", n=PAGE_N, page=page
        )
        m = FA_PAGE.search(txt)
        if page == 1:
            caps.append(txt)
        if m is None:  # "<model>: no false alarms."
            break
        total, first, last, pages = int(m[1]), int(m[2]), int(m[3]), int(m[5])
        numbers += range(first, last + 1)
        for b in imgs:
            p = rd / ("false_alarms_0.png" if page == 1 else f"false_alarms_p{page}.png")
            p.write_bytes(b)
            if page == 1:
                sheets.append(str(p))
        if page >= pages:
            break
    for what in ("missed", "confused"):
        txt, imgs = await tool(session, "show_failures", model=model, what=what, n=PAGE_N)
        caps.append(txt)
        for i, b in enumerate(imgs):
            p = rd / f"{what}_{i}.png"
            p.write_bytes(b)
            sheets.append(str(p))
    (rd / "look").mkdir(exist_ok=True)
    cases = []
    for case in numbers:
        txt, imgs = await tool(session, "show_photo", model=model, case=case)
        m = DETECTED.search(txt)
        if m is None or len(imgs) != 1:
            raise RuntimeError(f"show_photo {model} {case}: no photo or no detection in {txt!r}")
        (rd / "look" / f"case_{case:02d}.png").write_bytes(imgs[0])
        cases.append({"case": case, "detected": m[1]})
    (rd / "look.json").write_text(json.dumps(cases))
    done = rd / "looked.json"
    looked = json.loads(done.read_text()) if done.exists() else None
    if not cases:  # no false alarm: no photo to show, and no model to load
        looked = []
    elif looked is None or [x["case"] for x in looked] != numbers:
        # not after a restart that finds the same photos already named
        cmd = [sys.executable, "-m", "agentic_synth.improve.workflow", "look", "--dir", str(rd)]
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        looked = json.loads(done.read_text())
    naming = [
        {
            "round": r,
            "model": model,
            "case": c["case"],
            "detected": c["detected"],
            "vlm_name": x["name"],
            "vlm_description": x["description"],
        }
        for c, x in zip(cases, looked, strict=True)
    ]
    log = ROOT / arm / "blind" / f"naming_r{r}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(naming, indent=1))
    names = Counter(name_key(x["name"]) or "(no name)" for x in looked)
    print(f"round {r}: {len(cases)} of {total} false alarms named:", dict(names), flush=True)
    return sheets, caps, seen_text(cases, looked, total)


async def run(arm: str) -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    d = ROOT / arm / "workflow"
    d.mkdir(parents=True, exist_ok=True)
    blind = arm in BLIND_ARMS  # the server gives such an arm its blind tools
    open_loop = arm in OPEN_ARMS  # one round, planned without any model's results
    stop2 = arm in STOP2_ARMS  # the server's verdict on a round is stop rule v2's
    check3 = REGISTRY.check_of(arm) == 3
    n_rounds, round_images = (1, OPEN_IMAGES) if open_loop else (ROUNDS, ROUND_IMAGES)
    (ROOT / f"ready_{arm}").touch()
    server = StdioServerParameters(
        command=sys.executable, cwd=REPO_ROOT,
        args=["-m", "agentic_synth.improve.server", "--root", str(ROOT), "--rounds", str(n_rounds),
              "--round-images", str(round_images), "--arms", arm],
    )  # fmt: skip
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        task, _ = await tool(session, "get_task", arm=arm)
        (d / "task.txt").write_text(task)
        hist_path = d / "rounds.json"
        rounds = json.loads(hist_path.read_text()) if hist_path.exists() else []
        model = rounds[-1]["model"] if rounds else "start0"
        stop = rounds[-1]["stop"] if rounds else False
        for r in range(len(rounds) + 1, n_rounds + 1):
            if stop:
                break
            rd = d / f"r{r}"
            rd.mkdir(exist_ok=True)
            jobs_path = rd / "jobs.json"
            new = {"sets": [], "train": None}
            jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else new
            if not (rd / "plan.json").exists() and open_loop:
                (rd / "prompt.txt").write_text(
                    OPEN_PREAMBLE + "\n\n# The task (get_task)\n\n" + task
                )
                (rd / "sheets.json").write_text("[]")
            elif not (rd / "plan.json").exists():
                ev, _ = await tool(session, "evaluate", models=[model])
                sheets, caps, seen = [], [], ""
                if blind:
                    sheets, caps, seen = await look_at_failures(session, arm, model, rd, r)
                else:
                    for what in ("false_alarms", "missed", "confused"):
                        txt, imgs = await tool(
                            session, "show_failures", model=model, what=what, n=12
                        )
                        caps.append(txt)
                        for i, b in enumerate(imgs):
                            p = rd / f"{what}_{i}.png"
                            p.write_bytes(b)
                            sheets.append(str(p))
                text = (
                    (BLIND_PREAMBLE if blind else PREAMBLE)
                    + "\n\n# The task (get_task)\n\n"
                    + task
                    + "\n\n# The rounds so far\n\n"
                    + history_text(rounds)
                    + f"\n\n# The current model ({model}) on D_dev (evaluate)\n\n"
                    + ev
                    + "\n\n# The failure sheets (show_failures), in the order of the images\n\n"
                    + "\n\n".join(caps)
                )
                if blind:
                    text += (
                        "\n\n# What the false-alarm photos show (the VLM's answers, one photo "
                        "at a time; not checked)\n\n" + seen
                    )
                (rd / "prompt.txt").write_text(text)
                (rd / "sheets.json").write_text(json.dumps(sheets))
            if not (rd / "plan.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "agentic_synth.improve.workflow",
                        "plan",
                        "--dir",
                        str(rd),
                        *(["--blind"] if blind or open_loop else []),
                        *(["--check3"] if check3 else []),
                        *(["--budget", str(round_images)] if open_loop else []),
                    ],
                    check=True,
                    cwd=REPO_ROOT,
                )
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
                        entry["job"] = await start_job(
                            session, arm, "generate_images", "generate", **args
                        )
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
                    print(
                        f"round {r} set {k + 1} ({entry['job']}) failed: {entry['failed']}",
                        flush=True,
                    )
            if jobs["train"] and (job_result(arm, jobs["train"]) or {}).get("state") not in (
                None,
                "finished",
            ):
                # found failed after a restart: it was not counted, so the round trains again
                jobs.setdefault("failed_trainings", []).append(jobs["train"])
                jobs["train"] = None
            if not jobs["train"]:
                jobs["train"] = await start_job(
                    session, arm, "train", "train", note=f"workflow round {r}"
                )
                jobs_path.write_text(json.dumps(jobs, indent=1))
            report, res = await wait_job(session, arm, jobs["train"])
            a = Arm(arm, ROOT)
            rv = round_verdict(a, a.job(jobs["train"]))
            stop = rv["stop"] or r == n_rounds
            rounds.append(
                {
                    "round": r,
                    "sets": jobs["sets"],
                    "model": jobs["train"],
                    "dev": res["dev"],
                    "val": res["val"],
                    "report": report,
                    "stop": stop,
                }
            )
            if stop2:  # what the stop went by: the model compared with, and the weak rounds
                keys = ("prev", "weak", "weak_run", "best", "submit")
                rounds[-1]["verdict"] = {k: rv[k] for k in keys}
            hist_path.write_text(json.dumps(rounds, indent=1))
            model = jobs["train"]
            print(
                f"round {r}: {model}, D_val AP {res['val']['mean']:.1f}, false alarms "
                f"{res['val']['fa']:.1f}%, stop {stop}",
                flush=True,
            )
        if not (ROOT / arm / "final.json").exists():
            pick = pick_round(rounds, Arm("reference", ROOT).job("start0").result["val"])
            name = pick["model"] if pick else "start0"
            why = (
                f"round {pick['round']}: the fewest D_val false alarms "
                f"({pick['val']['fa']:.1f}%) among the rounds within {BEST_AP:g} AP of start0 "
                f"on D_val (AP {pick['val']['mean']:.1f})"
                if pick
                else f"no round within {BEST_AP:g} AP of start0 on D_val"
            )
            report = (
                f"Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. "
                f"{len(rounds)} rounds. Submitted {name}: {why}."
            )
            if blind:
                report = (
                    "Blind workflow mode: a fixed loop; no tool said what is in the photos "
                    "behind the false alarms. Qwen3.5-9B named what each of them shows, then "
                    f"wrote each round's image sets. {len(rounds)} rounds. Submitted {name}: "
                    f"{why}."
                )
            if open_loop:
                report = (
                    "Open loop: a fixed loop of one round; Qwen3.5-9B planned every image set "
                    f"at once, before any model's results. Submitted {name}: {why}."
                )
            if stop2:
                report += (
                    " Stop rule v2: the run ends after two weak rounds in a row, each compared "
                    "with the best D_val model so far."
                )
            txt, _ = await tool(session, "submit_final", model=name, report=report)
            (d / "submitted.txt").write_text(txt)
            print("submitted", name, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "plan", "look"])
    ap.add_argument("--arm", help="run: the arm, e.g. w1; a blind run's arm, e.g. b1, runs blind")
    ap.add_argument("--dir", type=Path, help="plan, look: the round's directory")
    ap.add_argument("--blind", action="store_true", help="plan: a blind run's round (set by run)")
    ap.add_argument("--check3", action="store_true", help="plan: check v3 (set by run)")
    ap.add_argument("--budget", type=int, default=ROUND_IMAGES, help="plan: the round's images")
    a = ap.parse_args()
    if a.step in ("plan", "look"):
        if a.dir is None:
            ap.error(f"{a.step} needs --dir")
        if a.step == "look":
            step_look(a.dir)
        else:
            step_plan(a.dir, a.blind, a.check3, a.budget)
    else:
        if not a.arm:
            ap.error("run needs --arm")
        asyncio.run(run(a.arm))


if __name__ == "__main__":
    main()
