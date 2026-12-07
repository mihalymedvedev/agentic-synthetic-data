import asyncio
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_synth.improve import check, jobs, workflow
from agentic_synth.improve.workflow import ROUND_IMAGES, parse_plan


def _answer(sets, reason="look-alikes first"):
    return "Here is the plan:\n" + json.dumps({"sets": sets, "reason": reason})


def test_plan_kept_as_generate_images_takes_it():
    plan = parse_plan(
        _answer(
            [
                {
                    "subject": "Red panda",
                    "n": 10,
                    "mode": "layout",
                    "scenes": ["A red panda on a branch", "A red panda in the snow"],
                },
                {"subject": "bear", "n": 5, "mode": "layout", "animals": ["bear"]},
            ]
        )
    )
    red, bear = plan["sets"]
    assert red == {
        "subject": "red panda",
        "n": 10,
        "mode": "free",
        "animals": ["red panda"],
        "scenes": ["A red panda on a branch", "A red panda in the snow"],
    }
    assert bear == {"subject": "bear", "n": 5, "mode": "layout", "scenes": []}
    assert plan["reason"] == "look-alikes first"


def test_plan_over_the_round_budget_is_scaled_down():
    plan = parse_plan(
        _answer(
            [
                {"subject": "panda", "n": 30},
                {"subject": "raccoon", "n": 30, "scenes": ["A raccoon on a fence"]},
            ]
        )
    )
    ns = [s["n"] for s in plan["sets"]]
    assert sum(ns) == ROUND_IMAGES and min(ns) >= 1


@pytest.mark.parametrize(
    ("sets", "why"),
    [
        ([{"subject": "skunk", "n": 5}], "scenes are required"),
        ([{"subject": "other", "n": 3, "animals": ["red panda"], "scenes": ["A forest"]}],
         "does not name"),
        ([{"subject": "other", "n": 3, "animals": ["skunk", "raccoon"],
           "scenes": ["A skunk", "A raccoon", "A rock in a field"]}], "one per caption"),
        ([], "no usable set"),
        # a set that generate_images would refuse goes back; once it was left out without a word
        ([{"subject": "bear", "n": 10}, {"subject": "panda", "n": 0}], r"set 2 \(panda\): n must"),
        ([{"subject": "bear"}], "n must be 1-60, not None"),
        ([{"subject": "bear", "n": "many"}], "n must be 1-60, not 'many'"),
        ([{"subject": " ", "n": 5}], "set 1: the subject is empty"),
        ([{"subject": "raccoon", "n": 5, "scenes": "A raccoon on a log"}], "scenes must be a list"),
        # str() of an object or a number once went to the generator as the caption
        ([{"subject": "raccoon", "n": 2, "scenes": [{"caption": "A raccoon on a log"}]}],
         r"set 1 \(raccoon\): scenes must be a list of strings"),
        ([{"subject": "bear", "n": 2, "scenes": ["A bear in a river", 7]}],
         r"set 1 \(bear\): scenes must be a list of strings"),
        ([{"subject": "other", "n": 2, "scenes": ["A raccoon on a log"], "animals": [["raccoon"]]}],
         "animals must be a list of strings"),
        ([{"subject": "other", "n": 3, "animals": ["Bear"], "scenes": ["A bear in a river"]}],
         "is a bear or panda"),
        ("bear", '"sets" must be a list of objects'),
        (["bear"], '"sets" must be a list of objects'),
        ([{"subject": "bear", "n": 1}] * (ROUND_IMAGES + 1), "31 sets for a round of 30"),
    ],
)  # fmt: skip
def test_plan_refused_with_the_reason(sets, why):
    with pytest.raises(ValueError, match=why):
        parse_plan(_answer(sets))


def test_answer_without_json_is_refused():
    with pytest.raises(ValueError, match="no JSON"):
        parse_plan("I would generate red pandas.")


@pytest.mark.parametrize("n", ["1e999", "Infinity", "-Infinity", "NaN"])
def test_a_count_that_is_no_number_is_refused_with_the_reason(n):
    # json.loads reads these as inf or nan, and int(inf) is an OverflowError: once that ended
    # the planner's process, where a ValueError goes back to the planner with the reason
    with pytest.raises(ValueError, match=r"set 1 \(bear\): n must be 1-60, not (-?inf|nan)"):
        parse_plan('{"sets": [{"subject": "bear", "n": ' + n + "}]}")


@pytest.mark.parametrize(
    ("rounds", "pick"),
    [
        ([(52.3, 13.5), (57.0, 11.5), (54.8, 13.5)], 2),  # the fewest D_val false alarms
        ([(49.9, 5.0), (51.5, 16.5), (52.0, 12.5)], 3),  # round 1 is more than 1 AP below start0
        ([(51.3, 12.5), (55.0, 12.5)], 2),  # as few false alarms: the higher AP
        ([(51.3, 16.5)], 1),  # 1 point below start0 is still within the rule
        ([(51.29, 5.0), (40.0, 1.0)], None),  # no round within 1 AP: start0 is submitted
        ([], None),
    ],
)
def test_submit_rule(rounds, pick):
    hist = [
        {"round": k, "model": f"t{k:02d}", "val": {"mean": ap, "fa": fa}}
        for k, (ap, fa) in enumerate(rounds, 1)
    ]
    got = workflow.pick_round(hist, {"mean": 52.3, "fa": 22.5})
    assert (got and got["round"]) == pick


def _job(root, arm, job_id, spec, result=None, pid=None):
    d = root / arm / job_id
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"arm": arm, "job_id": job_id, "charged": True} | spec))
    if result is not None:
        (d / "result.json").write_text(json.dumps(result))
    if pid is not None:
        (d / "pid").write_text(str(pid))
    return d


class Session:
    """The MCP client session of the loop: every `wait` answers at once, as the server does for
    a job whose worker has gone."""

    def __init__(self, on_call=lambda n: None):
        self.calls, self.on_call = 0, on_call

    async def call_tool(self, name, args, read_timeout_seconds=None):
        self.calls += 1
        self.on_call(self.calls)
        item = SimpleNamespace(type="text", text=f"{args['job_id']} is still running.")
        return SimpleNamespace(content=[item], is_error=False)


def test_wait_job_ends_when_the_worker_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    monkeypatch.setattr(workflow, "POLL_S", 0.01)
    _job(tmp_path, "w1", "g01", {"kind": "generate", "n": 5})  # no pid, no result: it was killed
    session = Session()
    with pytest.raises(workflow.JobFailed, match="g01"):  # once: the same call again, for ever
        asyncio.run(workflow.wait_job(session, "w1", "g01"))
    assert session.calls == 1
    assert workflow.job_result("w1", "g01") == {"state": "failed", "error": jobs.DEAD}


def test_wait_job_pauses_between_polls_and_returns_the_result(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    monkeypatch.setattr(workflow, "POLL_S", 0.01)
    d = _job(tmp_path, "w1", "t01", {"kind": "train"}, pid=os.getpid())  # a worker that lives
    slept = []
    sleep = asyncio.sleep

    async def pause(s):
        slept.append(s)
        await sleep(0)

    monkeypatch.setattr(workflow.asyncio, "sleep", pause)
    done = {"state": "finished", "val": {"mean": 55.0, "fa": 12.0}}
    session = Session(lambda n: n == 3 and (d / "result.json").write_text(json.dumps(done)))
    report, res = asyncio.run(workflow.wait_job(session, "w1", "t01"))
    assert res == done and session.calls == 3 and slept == [0.01, 0.01]


def test_the_started_job_is_read_from_the_job_records(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    _job(tmp_path, "w1", "g01", {"kind": "generate"}, {"state": "finished", "n_kept": 4})
    before = workflow.job_ids("w1")
    with pytest.raises(RuntimeError, match="one new generate job expected"):
        workflow.new_job("w1", before, "generate")  # the call started nothing
    _job(tmp_path, "w1", "g02", {"kind": "generate"}, pid=os.getpid())
    assert workflow.new_job("w1", before, "generate") == "g02"
    with pytest.raises(RuntimeError, match="one new train job expected"):
        workflow.new_job("w1", before, "train")


def test_a_refused_or_failed_set_is_on_record_and_in_the_next_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "ROOT", tmp_path)
    _job(tmp_path, "w1", "g01", {"kind": "generate"}, {"state": "finished", "n_kept": 4})
    _job(tmp_path, "w1", "g02", {"kind": "generate"}, {"state": "failed", "error": "no memory"})
    sets = [
        {"subject": "raccoon", "n": 5, "job": "g01"},
        {"subject": "skunk", "n": 5, "job": "g02"},  # once: KeyError 'n_kept' after a restart
        {"subject": "bear", "n": 9, "job": None, "refused": "9 images do not fit into this round"},
    ]
    for s in sets:
        workflow.note_kept("w1", s)
    assert [s["kept"] for s in sets] == [4, 0, 0]
    assert sets[1]["failed"] == "no memory" and "failed" not in sets[0] and "failed" not in sets[2]
    text = workflow.history_text([{"round": 1, "sets": sets, "model": "t01", "report": "R."}])
    assert text == (
        "Round 1: sets raccoon 5 (kept 4), skunk 5 (its generation failed: kept 0), "
        "bear 9 (refused by the server: 9 images do not fit into this round); model "
        "t01.\nR."
    )


EVIDENCE = Path(__file__).parents[1] / "evidence" / "runs" / "rounds"


def _answers_that_give(rd: Path, plan: dict, run) -> int:
    """How many of a round's stored answers the plan check turns into the round's plan, for the
    later workflow runs and the open loop (reports/blind.md): exactly one has to. The check is
    the run's: an open-loop run's as a blind run's, with its one round's budget, and check v3's
    for a run with check 3. Their sent-back answers are not
    checked as w1-w4's are, for two reasons. The check's way with an answer it would refuse was
    extended while these runs ran (it matches a set's animals to its captions, and asks the
    planner which words of a caption name the animal; namer.jsonl has what it said), so an
    answer that was sent back may pass now. And a round that was started again has both
    starts' answers on file, the later start's over the earlier one's of the same number: the
    plan is then not the last file's."""
    said = {}
    if (rd / "namer.jsonl").exists():
        for line in (rd / "namer.jsonl").read_text().splitlines():
            x = json.loads(line)
            said[(x["caption"], tuple(x["animals"]))] = x["said"]
    opened = run.mode == "open"
    blind = run.blind or opened
    example = check.BLIND_EXAMPLE if blind else check.EXAMPLE
    budget = workflow.OPEN_IMAGES if opened else workflow.ROUND_IMAGES
    n = 0
    for f in sorted(rd.glob("planner_raw_*.txt")):
        answer = f.read_text().split("</think>")[-1]
        try:  # KeyError: a question the planner was not asked in the run, so not its plan
            namer = lambda c, a: said[(c, tuple(a))]  # noqa: E731
            got = parse_plan(answer, example, blind, namer, run.check >= 3, budget)
        except (ValueError, TypeError, KeyError):
            continue
        n += got == plan
    return n


@pytest.mark.skipif(not EVIDENCE.is_dir(), reason="no evidence/ folder")
def test_the_stored_runs_decisions_come_out_again():
    """The plan check, the stop rule and the submit rule on the records in evidence/: the same
    plans, stops and submissions as in the runs. JSON only; no model is read."""
    from agentic_synth.config import run_registry
    from agentic_synth.improve.server import round_verdict, trainings

    reg = run_registry()
    later = {r.arm: r for r in (*reg.unlisted, *reg.blind)}  # reports/blind.md's runs
    plans = reports = 0
    for run_dir in sorted(p for p in EVIDENCE.iterdir() if (p / "calls.jsonl").exists()):
        a = jobs.Arm(run_dir.name, EVIDENCE)
        fin = json.loads((run_dir / "final.json").read_text())
        assert (a.images_used(), a.trainings_used()) == (fin["images_used"], fin["trainings_used"])
        calls = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text().splitlines()]
        for t in trainings(a):
            rv = round_verdict(a, t)
            head = f"({rv['prev']} → {t.run_id})"  # of the server's round report, in `wait`
            said = [c["result"] for c in calls if c["tool"] == "wait" and head in c["result"]]
            assert said and all(("The stop rule is met" in x) == rv["stop"] for x in said)
            reports += 1
        if not (run_dir / "workflow").is_dir():
            continue
        for rd in sorted((run_dir / "workflow").glob("r[0-9]*")):
            plan = json.loads((rd / "plan.json").read_text())
            if run_dir.name in later:
                assert _answers_that_give(rd, plan, later[run_dir.name]) == 1, rd
                plans += 1
                continue
            *sent_back, accepted = sorted(rd.glob("planner_raw_*.txt"))
            for f in sent_back:
                with pytest.raises((ValueError, TypeError)):
                    parse_plan(f.read_text().split("</think>")[-1])
            got = parse_plan(accepted.read_text().split("</think>")[-1])
            assert got == plan, rd
            plans += 1
        rounds = json.loads((run_dir / "workflow" / "rounds.json").read_text())
        opened = run_dir.name in later and later[run_dir.name].mode == "open"
        last = 1 if opened else workflow.ROUNDS  # an open-loop run has one round
        for h in rounds:
            stop = round_verdict(a, a.job(h["model"]))["stop"] or h["round"] == last
            assert h["stop"] == stop, (run_dir.name, h["round"])
        start = jobs.Arm("reference", EVIDENCE).job("start0").result["val"]
        pick = workflow.pick_round(rounds, start)
        assert (pick["model"] if pick else "start0") == fin["model"]
    assert plans and reports


# --- the loop, with the real server and job records, a worker that only writes files, and a
# --- planner that is a list of plans: no model


WORKER = """# stands in for improve/worker.py: called as <python> -m <module> <job folder>
import json, pathlib, shutil, sys

d = pathlib.Path(sys.argv[3])
spec = json.loads((d / "spec.json").read_text())
root = d.parent.parent
if spec["kind"] == "generate" and spec["subject"] == "skunk":
    res = {"state": "failed", "error": "the generator ran out of memory"}
elif spec["kind"] == "generate":
    (d / "kept.txt").write_text("")
    res = {"state": "finished", "n_generated": spec["n"], "n_kept": spec["n"] - 1,
           "dropped": {}, "dropped_images": [], "kept_list": str(d / "kept.txt")}
elif (root / "fail_next_training").exists():
    (root / "fail_next_training").unlink()
    res = {"state": "failed", "error": "the training was killed"}
else:
    ref = root / "reference" / "start0"
    shutil.copy(ref / "preds_dev.json", d / "preds_dev.json")
    vals = json.loads((root / "vals.json").read_text())
    (root / "vals.json").write_text(json.dumps(vals[1:]))
    res = {"state": "finished", "weights": "w.pt", "val": vals[0],
           "dev": json.loads((ref / "result.json").read_text())["dev"]}
(d / "result.json").write_text(json.dumps(res))
"""


def _loop(tmp_path, monkeypatch, arm="w99", rounds=5, round_images=30):
    """workflow.run(arm) on a jobs folder in tmp_path: (run, root, plans, cmds). `plans` are the
    planner's answers, one per round, as the plan check would store them; `cmds` the commands
    of the subprocesses the loop started, where the runs load Qwen3.5-9B."""
    import sys

    import mcp
    import mcp.client.stdio
    from PIL import Image

    from agentic_synth.improve import analysis, server
    from agentic_synth.improve.server import build_server

    monkeypatch.setitem(server.SEED_BASE, arm, 900)  # arm is no run of configs/runs.toml
    root = tmp_path / "rounds"
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (120, 90, 60)).save(img)
    preds = [
        {"image": str(img), "gt": [], "dets": [[0, 0.8, [0.1, 0.1, 0.5, 0.5]]]},
        {"image": str(img), "gt": [[1, [0.0, 0.0, 0.5, 0.5]]], "dets": []},
    ]
    monkeypatch.setattr(analysis, "kinds", lambda split: {str(img): "red panda"})
    dev = analysis.summary(preds, {str(img): "red panda"}) | {
        "bear": 50.0,
        "panda": 60.0,
        "mean": 55.0,
    }
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    for ref in ("start0", "start1"):
        d = _job(
            root,
            "reference",
            ref,
            {
                "kind": "train",
                "started": 0,
                "sets": [],
                "set_ids": [],
                "train_seed": 0,
                "charged": False,
            },
            {"state": "finished", "weights": "w.pt", "dev": dev, "val": val},
        )
        (d / "preds_dev.json").write_text(json.dumps(preds))
    (tmp_path / "worker.py").write_text(WORKER)
    worker = tmp_path / "python"  # what the server starts in place of the Python of a job
    worker.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{tmp_path / "worker.py"}" "$@"\n')
    worker.chmod(0o755)
    plans: list[list[dict]] = []
    cmds: list[list[str]] = []

    def planner(cmd, **kw):  # in place of the subprocess that loads Qwen3.5-9B
        cmds.append(cmd[3:])
        rd = Path(cmd[cmd.index("--dir") + 1])
        if "look" in cmd:  # a blind run: the VLM's answer for each photo, here always the same
            said = {"raw": "", "name": "Wolverine", "description": "A wolverine on snow."}
            asked = json.loads((rd / "look.json").read_text())
            looked = [{"case": c["case"]} | said for c in asked]
            (rd / "looked.json").write_text(json.dumps(looked))
            return
        (rd / "plan.json").write_text(json.dumps({"sets": plans.pop(0), "reason": "r"}))

    class Session:
        def __init__(self):
            self.server = build_server(
                root=root, python=str(worker), arms=(arm,), rounds=rounds, round_images=round_images
            )

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            pass

        async def call_tool(self, name, args, read_timeout_seconds=None):
            if name == "wait":  # the server's own wait looks every 10 s: the job first
                run = jobs.Arm(arm, root).job(args["job_id"])
                while jobs.result_of(run) is None:
                    await asyncio.sleep(0.005)
            try:
                return await self.server.call_tool(name, args)
            except Exception as e:  # over stdio a refusal is a result, not an exception
                item = SimpleNamespace(type="text", text=str(e))
                return SimpleNamespace(content=[item], is_error=True)

    class Stdio:
        async def __aenter__(self):
            return None, None

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(workflow, "ROOT", root)
    monkeypatch.setattr(workflow.subprocess, "run", planner)
    monkeypatch.setattr(mcp.client.stdio, "stdio_client", lambda server: Stdio())
    monkeypatch.setattr(mcp, "ClientSession", lambda read, write: Session())
    return (lambda: asyncio.run(workflow.run(arm))), root, plans, cmds


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """The loop of the arm w99, an arm like w1-w4: (run, root, plans)."""
    return _loop(tmp_path, monkeypatch)[:3]


@pytest.fixture
def blind_loop(tmp_path, monkeypatch):
    """The loop of the arm b99, a blind-discovery arm like b11: (run, root, plans, cmds), with
    show_photo. Its one false-alarm photo is a red panda by Open Images; the VLM calls it a
    wolverine."""
    from agentic_synth.improve import server

    monkeypatch.setattr(server, "BLIND_ARMS", {"b99"})
    monkeypatch.setattr(server, "PHOTO_ARMS", {"b99"})
    monkeypatch.setattr(workflow, "BLIND_ARMS", server.BLIND_ARMS)
    return _loop(tmp_path, monkeypatch, "b99")


@pytest.fixture
def open_loop(tmp_path, monkeypatch):
    """The loop of the arm o99, an open-loop arm like o1: (run, root, plans, cmds)."""
    from agentic_synth.improve import server

    monkeypatch.setattr(server, "OPEN_ARMS", {"o99"})
    monkeypatch.setattr(workflow, "OPEN_ARMS", server.OPEN_ARMS)
    return _loop(tmp_path, monkeypatch, "o99", rounds=1, round_images=workflow.OPEN_IMAGES)


@pytest.fixture
def stop2_loop(tmp_path, monkeypatch):
    """The loop of the arm w8, an arm like w5: stop rule v2 (stop = 2 in configs/runs.toml)."""
    from agentic_synth.improve import server

    monkeypatch.setattr(server, "STOP2_ARMS", {"w8"})
    monkeypatch.setattr(workflow, "STOP2_ARMS", server.STOP2_ARMS)
    return _loop(tmp_path, monkeypatch, "w8")[:3]


def test_the_loop_goes_on_after_a_failed_set_and_trains_again_after_a_restart(loop):
    run, root, plans = loop
    red = {
        "subject": "red panda",
        "n": 5,
        "mode": "free",
        "animals": ["red panda"],
        "scenes": ["A red panda on a branch"],
    }
    plans += [
        [
            red,
            red | {"subject": "skunk", "animals": ["skunk"], "scenes": ["A skunk in grass"]},
            {"subject": "bear", "n": 28, "mode": "free", "scenes": []},
        ],  # 28 no longer fit
        [{"subject": "panda", "n": 6, "mode": "layout", "scenes": []}],
    ]
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    vals = [val | {"mean": 53.0, "fa": 20.0}, val | {"mean": 53.5, "fa": 19.0}]  # go on, then stop
    (root / "vals.json").write_text(json.dumps(vals))
    (root / "fail_next_training").touch()
    with pytest.raises(workflow.JobFailed, match="t01: t01 failed: the training was killed"):
        run()
    d = root / "w99" / "workflow"
    r1 = json.loads((d / "r1" / "jobs.json").read_text())
    assert [(s["job"], s["kept"]) for s in r1["sets"]] == [("g01", 4), ("g02", 0), (None, 0)]
    assert r1["sets"][2]["refused"].startswith("28 images do not fit into this round: 25 of 30")
    assert r1["train"] == "t01" and not (d / "rounds.json").exists()

    run()  # the restart: the same plan and sets, the round's training again, then round 2
    r1 = json.loads((d / "r1" / "jobs.json").read_text())
    assert [(s["job"], s["kept"]) for s in r1["sets"]] == [("g01", 4), ("g02", 0), (None, 0)]
    assert r1["sets"][1]["failed"] == "the generator ran out of memory"
    assert (r1["train"], r1["failed_trainings"]) == ("t02", ["t01"])
    rounds = json.loads((d / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [
        (1, "t02", False),
        (2, "t03", True),
    ]
    prompt = (d / "r2" / "prompt.txt").read_text()
    assert (
        "Round 1: sets red panda 5 (kept 4), skunk 5 (its generation failed: kept 0), bear 28 "
        "(refused by the server: 28 images do not fit into this round: 25 of 30 are left. "
        "Train to end the round.); model t02."
    ) in prompt
    assert "**Round 1 on D_val** (start0 → t02)" in prompt  # the failed t01 was no round
    final = json.loads((root / "w99" / "final.json").read_text())
    assert final["model"] == "t03" and final["set_ids"] == ["g01", "g03"]  # 19% is the fewest
    assert (final["images_used"], final["trainings_used"]) == (11, 2)
    calls = [json.loads(x)["tool"] for x in (root / "w99" / "calls.jsonl").read_text().splitlines()]
    assert calls.count("train") == 3 and calls.count("generate_images") == 4
    assert calls[-1] == "submit_final" and plans == []


def test_only_the_refusal_for_a_busy_gpu_is_waited_for():
    busy = "job final/q4_d1 is still running; one at a time"  # Arm.start's words
    assert busy.endswith(jobs.BUSY)
    for said in (f"generate_images: {busy}", f"Error executing tool train: {busy}"):
        assert workflow.BUSY_END.search(said)
    for said in (  # about the request or the run itself: waiting would not change the answer
        f"generate_images: caption 1: the caption does not name its animal 'skunk': '{busy}'. "
        "The check looks for each image's animal: name it in the caption and in `animals`.",
        "generate_images: 9 images do not fit into this round: 5 of 30 are left. Train to end "
        "the round.",
        "submit_final: a job is still running; wait for it first",
        "g03 is still running (3 min so far).",
    ):
        assert not workflow.BUSY_END.search(said)


def test_a_busy_gpu_is_waited_for_and_not_noted_as_a_refusal(loop, monkeypatch):
    """While another run's job has the GPU, the server starts nothing. That refusal once was
    noted like one about the set: the round went on without its sets, the training was refused
    too, and after a restart the round was spent with no images."""
    run, root, plans = loop
    poll = 0.0123
    monkeypatch.setattr(workflow, "POLL_S", poll)
    spec = {"kind": "train", "started": 1, "charged": False}
    scoring = [_job(root, "final", "q4_d1", spec, pid=os.getpid())]  # another run's training
    plans += [[{"subject": "bear", "n": 5, "mode": "free", "scenes": []}]]
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    (root / "vals.json").write_text(json.dumps([val | {"mean": 50.5, "fa": 29.0}]))  # then stop
    jobs_json = root / "w99" / "workflow" / "r1" / "jobs.json"
    waits, noted = [], []
    sleep = asyncio.sleep

    async def pause(s):
        if s != poll:  # the test session's own wait for a job
            return await sleep(s)
        waits.append(len(scoring))
        noted.append(jobs_json.exists() and json.loads(jobs_json.read_text()))
        if len(waits) % 2 == 0:  # the job that has the GPU ends during the second look
            (scoring[-1] / "result.json").write_text(json.dumps({"state": "finished"}))
        await sleep(0)

    monkeypatch.setattr(workflow.asyncio, "sleep", pause)
    note_kept = workflow.note_kept

    def then_busy_again(arm, entry):  # the set is made; before the training, the GPU is taken
        note_kept(arm, entry)
        scoring.append(_job(root, "final", "q4_d2", spec | {"started": 2}, pid=os.getpid()))

    monkeypatch.setattr(workflow, "note_kept", then_busy_again)
    run()
    assert waits == [1, 1, 2, 2]  # two looks for the set's call, two for the training's
    # nothing was on record while the set's call waited; while the training's did, the set
    # with its job, and no training
    assert noted[:2] == [False, False]
    assert (
        noted[2] == noted[3] == {"sets": [{"subject": "bear", "n": 5, "job": "g01"}], "train": None}
    )
    r1 = json.loads(jobs_json.read_text())
    assert r1 == {"sets": [{"subject": "bear", "n": 5, "job": "g01", "kept": 4}], "train": "t01"}
    calls = [json.loads(x) for x in (root / "w99" / "calls.jsonl").read_text().splitlines()]
    starts = [
        (c["tool"], c["error"], c["result"])
        for c in calls
        if c["tool"] in ("generate_images", "train")
    ]
    assert [(t, e) for t, e, _ in starts] == [("generate_images", True), ("generate_images", False),
                                              ("train", True), ("train", False)]  # fmt: skip
    assert starts[0][2] == "job final/q4_d1 is still running; one at a time"
    assert starts[2][2] == "job final/q4_d2 is still running; one at a time"
    rounds = json.loads((root / "w99" / "workflow" / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [(1, "t01", True)]
    final = json.loads((root / "w99" / "final.json").read_text())
    assert (final["model"], final["images_used"], final["trainings_used"]) == ("t01", 5, 1)


# --- stop rule v2: one weak round does not end the run, two in a row do -------------------------


def test_with_stop_rule_v2_the_loop_goes_on_after_a_weak_round_and_submits_the_best(stop2_loop):
    run, root, plans = stop2_loop
    bear = {"subject": "bear", "n": 5, "mode": "free", "scenes": []}
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    # round 1 is weak: under the first rule the run's only round (the test of the busy GPU)
    vals = [(50.5, 29.0), (53.0, 20.0), (52.0, 26.0), (53.0, 22.0)]
    (root / "vals.json").write_text(json.dumps([val | {"mean": m, "fa": f} for m, f in vals]))
    plans += [[bear]]
    with pytest.raises(IndexError):  # the planner has no answer for round 2: the run breaks off
        run()
    d = root / "w8"
    rounds = json.loads((d / "workflow" / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [(1, "t01", False)]
    assert rounds[0]["verdict"] == {
        "prev": "start0", "weak": True, "weak_run": 1, "best": "t01", "submit": "t01",
    }  # fmt: skip
    assert not (d / "final.json").exists()
    task = (d / "workflow" / "task.txt").read_text()
    assert "after 2 weak rounds in a row, stop and submit" in task
    assert "it is the last round" not in task

    plans += [[bear]] * 3
    run()  # the restart goes on with round 2: the weak round 1 is on record, and is one
    rounds = json.loads((d / "workflow" / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [
        (1, "t01", False),
        (2, "t02", False),
        (3, "t03", False),  # worse than t02: weak
        (4, "t04", True),  # 4 points fewer than t03, but 2 more than t02, the best: weak again
    ]
    assert [h["verdict"] for h in rounds[1:]] == [
        {"prev": "t01", "weak": False, "weak_run": 0, "best": "t02", "submit": "t02"},
        {"prev": "t02", "weak": True, "weak_run": 1, "best": "t02", "submit": "t02"},
        {"prev": "t02", "weak": True, "weak_run": 2, "best": "t02", "submit": "t02"},
    ]
    prompt = (d / "workflow" / "r2" / "prompt.txt").read_text()
    assert (
        "A weak round: it added less than +1.5 AP to the best model so far (start0) and cut its "
        "false alarms by less than 3 points. The stop rule is not met: it takes 2 weak rounds "
        "in a row; 4 rounds are left. The best model on D_val so far: t01."
    ) in prompt
    assert "# The current model (t01) on D_dev (evaluate)" in prompt
    assert "**Round 4 on D_val** (t02 → t04)" in rounds[3]["report"]
    assert "The stop rule is met: weak round 2 in a row" in rounds[3]["report"]
    assert "Submit t02: the fewest D_val false alarms" in rounds[3]["report"]
    final = json.loads((d / "final.json").read_text())
    assert final["model"] == "t02" and final["set_ids"] == ["g01", "g02"]  # not the last model
    assert (final["images_used"], final["trainings_used"]) == (20, 4)
    said = (d / "report.md").read_text()
    assert (
        said.startswith("Workflow mode: a fixed loop;")
        and "4 rounds. Submitted t02: round 2" in said
    )
    assert said.endswith(
        "Stop rule v2: the run ends after two weak rounds in a row, each compared with the "
        "best D_val model so far."
    )
    assert plans == []

    # a restart of a run that had stopped and not yet submitted: no round more, the same model
    (d / "final.json").unlink()
    run()
    calls = [json.loads(x)["tool"] for x in (d / "calls.jsonl").read_text().splitlines()]
    assert calls.count("train") == 4 and calls.count("submit_final") == 2
    assert json.loads((d / "final.json").read_text())["model"] == "t02"
    assert len(json.loads((d / "workflow" / "rounds.json").read_text())) == 4


def test_a_blind_run_with_stop_rule_v2_ends_after_two_weak_rounds(blind_loop, monkeypatch):
    from agentic_synth.improve import server

    monkeypatch.setattr(server, "STOP2_ARMS", {"b99"})
    monkeypatch.setattr(workflow, "STOP2_ARMS", server.STOP2_ARMS)
    run, root, plans, cmds = blind_loop
    plans += [[{"subject": "bear", "n": 5, "mode": "free", "scenes": []}]] * 2
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    vals = [val | {"mean": 50.5, "fa": 29.0}, val | {"mean": 50.0, "fa": 29.5}]
    (root / "vals.json").write_text(json.dumps(vals))
    run()
    d = root / "b99"
    rounds = json.loads((d / "workflow" / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [
        (1, "t01", False),
        (2, "t02", True),
    ]
    task = (d / "workflow" / "task.txt").read_text()  # the blind run's note and the v2 rule
    assert "**What sets off the false alarms is not given.**" in task
    assert "after 2 weak rounds in a row, stop and submit" in task
    assert [c[0] for c in cmds] == ["look", "plan", "look", "plan"]
    assert json.loads((d / "final.json").read_text())["model"] == "t01"  # 29.0%: the fewest
    said = (d / "report.md").read_text()
    assert said.startswith("Blind workflow mode: a fixed loop; no tool") and "Stop rule v2" in said


# --- blind discovery: the tools name no kind, the VLM names the photos, the log has both ---------


def test_a_blind_round_plans_from_the_vlms_names_and_logs_them_without_the_kinds(blind_loop):
    run, root, plans, cmds = blind_loop
    wolverine = {
        "subject": "wolverine",
        "n": 5,
        "mode": "free",
        "animals": ["wolverine"],
        "scenes": ["A wolverine on snow"],
    }
    plans += [[wolverine], [{"subject": "bear", "n": 4, "mode": "free", "scenes": []}]]
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    vals = [val | {"mean": 53.0, "fa": 20.0}, val | {"mean": 53.5, "fa": 19.0}]  # go on, then stop
    (root / "vals.json").write_text(json.dumps(vals))
    run()
    d = root / "b99"
    for r, model in ((1, "start0"), (2, "t01")):
        prompt = (d / "workflow" / f"r{r}" / "prompt.txt").read_text()
        assert "This is a blind run: no tool says what is in the photos" in prompt
        assert "**What sets off the false alarms is not given.**" in prompt  # the task text
        assert (
            f"{model}: 1 false alarms, cases 1-1 shown (page 1 of 1). Captions: 1. detected as "
            "bear 0.80\n\n"
        ) in prompt
        assert "by what is in them" not in prompt
        assert (
            "# What the false-alarm photos show (the VLM's answers, one photo at a time; not "
            "checked)\n\nAll 1 false alarms, the most confident first (the false-alarm sheet "
            "shows cases 1-1):\n\n1. Wolverine: A wolverine on snow. (detected as bear 0.80)"
            "\n\nThe names counted: wolverine 1."
        ) in prompt
        # the log for scoring the names: what the VLM said of which case; no photo, no kind
        assert json.loads((d / "blind" / f"naming_r{r}.json").read_text()) == [
            {
                "round": r,
                "model": model,
                "case": 1,
                "detected": "bear 0.80",
                "vlm_name": "Wolverine",
                "vlm_description": "A wolverine on snow.",
            }
        ]
        # the look step's photo is the one show_photo gave
        png = (d / "workflow" / f"r{r}" / "look" / "case_01.png").read_bytes()
        assert png.startswith(b"\x89PNG")
    # The photo's kind is in the server's log under blind/ (and in the stored results, as for
    # every run), for the scorer. No tool's answer has it, and nothing the two model steps are
    # given: the planner's prompt and the look step's list of photos. "raccoon", the example
    # the other runs' texts give, is not there either.
    shown = [json.loads(x) for x in (d / "blind" / "shown.jsonl").read_text().splitlines()]
    kinds = [c["kind"] for row in shown if row["what"] == "false_alarms" for c in row["cases"]]
    assert kinds == ["red panda", "red panda"]
    assert [x["kind"] for x in shown if x["what"] == "photo"] == ["red panda", "red panda"]
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
    assert [c["tool"] for c in calls][:6] == ["get_task", "evaluate"] + ["show_failures"] * 3 + [
        "show_photo"
    ]
    seen = [c["result"] for c in calls] + [json.dumps(c["args"]) for c in calls]
    given = [*(d / "workflow").rglob("*.txt"), *(d / "workflow").rglob("look.json")]
    assert len(given) == 6  # task.txt, submitted.txt, and each round's prompt.txt and look.json
    seen += [f.read_text() for f in given] + [(d / "report.md").read_text()]
    assert not re.search(r"red panda|raccoon|shown\.jsonl|naming_r|blind/", "".join(seen))
    # each round: the look step, then the plan, told that the run is blind
    assert [c[0] for c in cmds] == ["look", "plan", "look", "plan"]
    assert all(("--blind" in c) == (c[0] == "plan") for c in cmds)
    assert (d / "report.md").read_text().startswith("Blind workflow mode: a fixed loop; no tool")
    final = json.loads((d / "final.json").read_text())
    assert final["model"] == "t02" and final["set_ids"] == ["g01", "g02"]


def test_the_look_step_is_not_run_again_for_the_same_photos(blind_loop, monkeypatch):
    run, root, plans, cmds = blind_loop
    plans += [[{"subject": "bear", "n": 5, "mode": "free", "scenes": []}]] * 2
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    (root / "vals.json").write_text(json.dumps([val | {"mean": 50.5, "fa": 29.0}]))
    (root / "fail_next_training").touch()
    with pytest.raises(workflow.JobFailed):
        run()
    rd = root / "b99" / "workflow" / "r1"
    (rd / "plan.json").unlink()  # as after a restart that found no plan: the round's step 1 again
    run()
    assert [c[0] for c in cmds] == ["look", "plan", "plan"]
    assert len(json.loads((root / "b99" / "blind" / "naming_r1.json").read_text())) == 1


def test_the_vlms_answer_about_a_photo_is_read_as_a_name_and_a_description():
    said = (
        '```json\n{\n "name": "Red  Panda",\n "description": "A red panda\\non a branch."\n}\n```'
    )
    assert workflow.parse_name(said) == {
        "name": "Red Panda",
        "description": "A red panda on a branch.",
    }
    assert workflow.parse_name("<think>a bear?</think>\nIt is a dog.") == {
        "name": "",
        "description": "It is a dog.",
    }
    assert workflow.parse_name('{"name": ["cat"], "description": 3}') == {
        "name": "",
        "description": "",
    }
    assert workflow.parse_name('{"name": "cat"') == {"name": "", "description": '{"name": "cat"'}
    assert [workflow.name_key(x) for x in ("A Red Panda.", "the  raccoon", "Antelope")] == [
        "red panda",
        "raccoon",
        "antelope",
    ]


def test_the_planner_reads_every_named_photo_and_the_names_counted():
    cases = [
        {"case": k, "detected": said}
        for k, said in enumerate(["bear 0.90", "panda 0.80", "bear 0.30"], 1)
    ]
    looked = [
        {"name": "Red Panda", "description": "A red panda on a branch."},
        {"name": "a red panda", "description": ""},
        {"name": "", "description": "Something dark in the grass."},
    ]
    text = workflow.seen_text(cases, looked, 7)
    assert text == (
        "The 3 most confident of the 7 false alarms, the most confident first (the false-alarm "
        "sheet shows cases 1-3):\n\n"
        "1. Red Panda: A red panda on a branch. (detected as bear 0.90)\n"
        "2. a red panda: (no description) (detected as panda 0.80)\n"
        "3. (no name): Something dark in the grass. (detected as bear 0.30)\n\n"
        "The names counted: red panda 2, (no name) 1."
    )
    assert workflow.seen_text([], [], 0).startswith("The current model has no false alarms")


def test_a_blind_runs_plan_check_gives_no_look_alike_as_its_example():
    group = [{"subject": "animal", "n": 3, "scenes": ["An animal in a forest"]}]
    with pytest.raises(ValueError, match=r"name the animal \(e\.g\. raccoon\)"):
        parse_plan(_answer(group))
    with pytest.raises(ValueError, match=r"name the animal \(e\.g\. heron\)") as e:
        parse_plan(_answer(group), example="heron")
    assert "raccoon" not in str(e.value)
    assert "blind run" not in workflow.PREAMBLE and workflow.BLIND_PREAMBLE.startswith(
        workflow.PREAMBLE.split("\n\n")[0] + "\n\nThis is a blind run: no tool says"
    )
    # the blind paragraphs come between PREAMBLE's two parts, and name no look-alike kind
    head, rest = workflow.PREAMBLE.split("\n\n", 1)
    assert workflow.BLIND_PREAMBLE.endswith("one per caption.\n\n" + rest)
    added = workflow.BLIND_PREAMBLE.removeprefix(head).removesuffix(rest)
    assert '("grey heron" for "A grey heron on\na log", never "grey_heron")' in added
    assert not re.search(r"raccoon|skunk|red panda|teddy|cattle|\bdogs?\b|\bcats?\b", added)


def test_a_caption_naming_its_animal_otherwise_is_mended_by_what_the_planner_says():
    from agentic_synth.improve import workflow

    ans = (
        '{"sets": [{"subject": "other", "n": 2, "mode": "free", "scenes": '
        '["A cow in a field.", "A herd of cattle on a hill."], "animals": ["cattle"]}]}'
    )
    asked = []

    def namer(caption, animals):
        asked.append(caption)
        return "cow" if "cow" in caption else "NONE"

    assert workflow.parse_plan(ans, namer=namer)["sets"][0]["animals"] == ["cow", "cattle"]
    assert asked == ["A cow in a field."]  # only the caption the check would refuse
    with pytest.raises(ValueError):  # with no planner to ask, refused as before
        workflow.parse_plan(ans)
    for said in ("bear", "animal", "heifer", "NONE", ""):  # not in the caption, or refused words
        with pytest.raises(ValueError):
            workflow.parse_plan(
                ans.replace("A cow", "A bear-like animal"), namer=lambda c, a, said=said: said
            )


def test_animals_not_one_per_caption_are_matched_to_the_captions_by_name():
    from agentic_synth.improve import workflow

    ans = (
        '{"sets": [{"subject": "other", "n": 3, "mode": "free", "scenes": ["A raccoon on a log.", '
        '"A red panda in a tree.", "A cow by a fence."], "animals": '
        '["raccoon", "red panda", "cattle", "skunk"]}]}'
    )
    got = workflow.parse_plan(ans, namer=lambda c, a: "cow")["sets"][0]["animals"]
    assert got == ["raccoon", "red panda", "cow"]
    with pytest.raises(ValueError):  # a caption that names none of them is still refused
        workflow.parse_plan(ans.replace("A cow by a fence.", "A rock in a field."))


# --- the next queue: check v3 in the plan check, and the open loop -----------------------------


def test_check_v3_refuses_a_bear_or_panda_caption_that_names_another_animal():
    red = [{"subject": "panda", "n": 5, "mode": "free", "scenes": ["A red panda on a branch"]}]
    assert parse_plan(_answer(red))["sets"][0]["n"] == 5  # check v2: OWLv2 alone, later
    with pytest.raises(ValueError, match=r"set 1 \(panda\), caption 1: the caption names 'red pa"):
        parse_plan(_answer(red), check3=True)
    mixed = [{"subject": "bear", "n": 5, "scenes": ["A brown bear", "A giant panda eating"]}]
    with pytest.raises(ValueError, match=r"caption 2: the caption names a giant panda, not a bear"):
        parse_plan(_answer(mixed), check3=True)
    ok = [{"subject": "panda", "n": 5, "scenes": ["A panda bear in the snow"]}]
    ok += [{"subject": "bear", "n": 5, "scenes": ["A sloth bear on a rock"]}]
    assert len(parse_plan(_answer(ok), check3=True)["sets"]) == 2
    assert workflow.PLAN_HINT_V3.startswith(workflow.PLAN_HINT.removesuffix("."))


def test_an_open_loop_plan_has_the_budget_of_its_one_round():
    sets = [
        {"subject": "bear", "n": 60},
        {"subject": "panda", "n": 60},
        {"subject": "panda", "n": 60},
    ]
    assert [s["n"] for s in parse_plan(_answer(sets))["sets"]] == [10, 10, 10]  # a round of 30
    got = parse_plan(_answer(sets), budget=workflow.OPEN_IMAGES)["sets"]
    assert [s["n"] for s in got] == [50, 50, 50] and workflow.OPEN_IMAGES == 150


def test_an_open_loop_run_plans_once_without_any_models_results(open_loop):
    run, root, plans, cmds = open_loop
    wolf = {"subject": "wolf", "n": 50, "mode": "free", "animals": ["wolf"]}
    wolf["scenes"] = ["A wolf in a forest"]
    plans += [
        [wolf] + [{"subject": c, "n": 50, "mode": "free", "scenes": []} for c in ("bear", "panda")]
    ]
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    (root / "vals.json").write_text(json.dumps([val | {"mean": 49.5, "fa": 25.0}]))
    run()
    d = root / "o99"
    calls = [json.loads(x)["tool"] for x in (d / "calls.jsonl").read_text().splitlines()]
    assert "evaluate" not in calls and "show_failures" not in calls and "show_photo" not in calls
    assert calls.count("generate_images") == 3 and calls.count("train") == 1
    prompt = (d / "workflow" / "r1" / "prompt.txt").read_text()
    assert prompt.startswith(workflow.OPEN_FIRST) and "**This run plans once.**" in prompt
    assert "all sets together at most 150." in prompt and "What sets off" not in prompt
    assert json.loads((d / "workflow" / "r1" / "sheets.json").read_text()) == []
    assert [c[0] for c in cmds] == ["plan"]
    assert cmds[0][-3:] == ["--blind", "--budget", "150"]
    rounds = json.loads((d / "workflow" / "rounds.json").read_text())
    assert [(h["round"], h["model"], h["stop"]) for h in rounds] == [(1, "t01", True)]
    assert json.loads((d / "final.json").read_text())["model"] == "t01"  # within 1 AP of start0
    assert (d / "report.md").read_text().startswith("Open loop: a fixed loop of one round")


def test_the_scorer_adds_the_kinds_to_the_naming_log_after_the_run(blind_loop):
    """scripts/blind_kinds.py: the kinds go from the server's shown.jsonl into the naming log,
    after the run, as b1-b10's logs have them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "blind_kinds", Path(__file__).parents[1] / "scripts" / "blind_kinds.py"
    )
    bk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bk)
    run, root, plans, cmds = blind_loop
    plans += [[{"subject": "bear", "n": 5, "mode": "free", "scenes": []}]]
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    (root / "vals.json").write_text(json.dumps([val | {"mean": 50.5, "fa": 29.0}]))
    run()
    log = root / "b99" / "blind" / "naming_r1.json"
    assert "true_kind" not in log.read_text()
    assert bk.add_kinds("b99", root) == 1
    (row,) = json.loads(log.read_text())
    assert (row["case"], row["true_kind"], row["image"]) == (
        1,
        "red panda",
        str(root.parent / "photo.png"),
    )
    assert bk.add_kinds("b99", root) == 0  # a row that has its kind is left as it is
    log.write_text(json.dumps([{"round": 1, "model": "t07", "case": 1}]))
    with pytest.raises(RuntimeError, match=r"\('t07', 1\) is in no show_photo row"):
        bk.add_kinds("b99", root)
