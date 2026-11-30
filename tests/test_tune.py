import asyncio
import json
import random
from pathlib import Path

import pytest

from agentic_synth import jobrunner
from agentic_synth.tune import runner, space
from agentic_synth.tune.server import Session, build_server


def test_validate_fills_defaults_and_checks():
    assert space.validate({}) == space.DEFAULT
    c = space.validate({"steps": 1500.0, "optimizer": "SGD"})
    assert c["steps"] == 1500 and isinstance(c["steps"], int) and c["optimizer"] == "SGD"
    for bad in ({"lr": 0.01}, {"steps": 50}, {"steps": 1000.5}, {"cos_lr": 1},
                {"optimizer": "Adam"}, {"mosaic": "high"}):  # fmt: skip
        with pytest.raises(space.ConfigError):
            space.validate(bad)


def test_sample_is_valid_seeded_and_covers_the_space():
    a = [space.sample(random.Random(s)) for s in range(60)]
    assert a[:5] == [space.sample(random.Random(s)) for s in range(5)]
    assert {c["optimizer"] for c in a} == {"AdamW", "SGD"}
    assert all(1e-4 <= c["lr0"] <= 2e-2 for c in a)
    assert {c["synth_pos"] for c in a} == {True, False}


def test_plan_of_the_default_matches_the_experiment_b_arm():
    p = space.plan({}, 824)  # arm real50_neg: 38 epochs of 26 steps, close_mosaic 10
    assert (p.epochs, p.per_epoch, p.steps) == (38, 26, 988)
    assert p.kwargs["close_mosaic"] == 10 and "freeze" not in p.kwargs
    assert p.kwargs["optimizer"] == "AdamW" and p.kwargs["lr0"] == 0.001667
    assert space.plan({"freeze": 11, "steps": 200}, 824).kwargs["freeze"] == 11
    assert space.plan({"steps": 200}, 10000).epochs == space.MIN_EPOCHS


def test_pick_respects_the_false_alarm_limit():
    runs = [{"id": 1, "dev": {"mean": 60, "fa": 20}}, {"id": 2, "dev": {"mean": 58, "fa": 15}},
            {"id": 3}]  # fmt: skip
    assert runner.pick(runs, 16)["id"] == 2
    assert runner.pick(runs, 25)["id"] == 1
    assert runner.pick(runs, 10) is None


@pytest.fixture
def bears(tmp_path, monkeypatch):
    d = tmp_path / "bears"
    d.mkdir()
    lists = {"neg_s0": ["n1", "n2"], "ft_real_n50_s0": ["r1", "n1", "r2", "n2"],
             "synth": ["s1", "s2", "s3"], "synth_neg": ["sn1"],
             "synth_pos": ["sp1", "sp2"]}  # fmt: skip
    for k, v in lists.items():
        (d / f"{k}.txt").write_text("\n".join(v) + "\n")
    monkeypatch.setattr(runner, "BEARS_DIR", d)
    return d


def test_train_list(bears):
    assert runner.train_list({}, 0) == ["r1", "n1", "r2", "n2", "s1", "s2", "s3", "sn1"]
    lst = runner.train_list({"real_repeat": 3, "synth_neg": False, "synth_pos": True}, 0)
    assert lst.count("r1") == 3 and lst.count("n1") == 1 and "sn1" not in lst and "sp2" in lst


def _ref_run(root, run_id, fa, mean):
    d = root / "reference" / run_id
    d.mkdir(parents=True)
    spec = {
        "arm": "reference",
        "run_id": run_id,
        "config": space.DEFAULT,
        "train_seed": 0,
        "planned_steps": 988,
        "note": "",
        "per_epoch": 26,
        "epochs": 38,
    }
    dev = {"mean": mean, "bear": mean + 1, "panda": mean - 1, "fa": fa, "missed": 20.0, "p2b": 1.0}
    (d / "spec.json").write_text(json.dumps(spec))
    (d / "result.json").write_text(
        json.dumps({"state": "finished", "steps_done": 988, "epochs_done": 38, "dev": dev})
    )


def call(server, tool, **args):
    res = asyncio.run(server.call_tool(tool, args))
    return "\n".join(c.text for c in res.content if hasattr(c, "text"))


def test_server_budget_limit_and_submit(tmp_path, bears, pinned_surface):
    _ref_run(tmp_path, "ref0", 13.0, 55.0)
    _ref_run(tmp_path, "ref1", 15.0, 57.0)
    (tmp_path / "reference_ready").touch()
    # "true" stands in for the worker: the run starts, then ends without a result
    server = build_server("agent", 1200, root=tmp_path, python="true")
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"get_task", "start_training", "watch", "stop_training", "list_runs",
                     "submit_final"}  # fmt: skip
    pinned_surface(server)  # every description and argument, written out in tool_surface.json
    for t in tools:  # a tool's description is its method's docstring, as it stands
        assert t.description == getattr(Session, t.name).__doc__
    task = call(server, "get_task")
    assert "17.0%" in task and "1200 optimizer steps" in task and "lr0" in task
    with pytest.raises(Exception, match="steps"):
        call(server, "start_training", config={"steps": 2000})
    with pytest.raises(Exception, match="unknown knob"):
        call(server, "start_training", config={"lr": 0.1})
    out = call(server, "start_training", config={"steps": 400})
    assert "Started r01" in out
    run = runner.Arm("agent", root=tmp_path).run("r01")
    runner.Arm("agent", root=tmp_path).wait(run, timeout_s=10, poll_s=0.1)
    assert run.state() == "failed" and run.charge() == 0
    assert "r01 | failed" in call(server, "list_runs")
    with pytest.raises(Exception, match="no D_dev result"):
        call(server, "submit_final", run_id="r01", report="x")
    assert "Submitted ref1" in call(server, "submit_final", run_id="ref1", report="# why")
    final = json.loads((tmp_path / "agent" / "final.json").read_text())
    assert final["run_id"] == "ref1" and final["stop_epoch"] is None
    with pytest.raises(Exception, match="already submitted"):
        call(server, "start_training")
    log = (tmp_path / "agent" / "calls.jsonl").read_text().splitlines()
    assert len(log) == 8 and json.loads(log[1])["error"] is True


@pytest.fixture
def tune_run():
    """scripts/tune_run.py as a module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tune_run", Path(__file__).parents[1] / "scripts" / "tune_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_starters_start_one_run(tmp_path, bears, sleeper, monkeypatch):
    """The check that no run trains and the start are one step, over all arms: once two starters
    could both pass the check, and two trainings shared the GPU."""
    import os
    import signal
    import threading
    import time

    root = tmp_path / "runs"
    check = runner.running

    def slow_check(r):  # time for every starter to pass the check, if they were let to
        busy = check(r)
        time.sleep(0.05)
        return busy

    monkeypatch.setattr(runner, "running", slow_check)
    started, refused = [], []
    go = threading.Barrier(6)

    def start(k):
        go.wait()
        arm = runner.Arm(("agent", "random", "final")[k % 3], root=root)
        try:
            started.append(arm.start({"steps": 200}, python=sleeper))
        except ValueError as e:
            refused.append(str(e))

    threads = [threading.Thread(target=start, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(started) == 1 and len(refused) == 5
    run = started[0]
    busy = f"run {run.spec['arm']}/r01 is still running; one at a time"
    assert refused == [busy] * 5 and busy.endswith(runner.BUSY)
    pid = int((run.dir / "pid").read_text())
    assert pid != os.getpid() and run.state() == "running" and not (run.dir / "pid.tmp").exists()
    assert runner.Arm(run.spec["arm"], 1000, root=root).left() == 800  # charged the whole plan
    os.kill(pid, signal.SIGKILL)
    assert runner.Arm(run.spec["arm"], root=root).wait(run, timeout_s=10, poll_s=0.02) == "failed"
    assert runner.running(root) is None and run.charge() == 0
    second = runner.Arm("agent", root=root).start({"steps": 200}, python=sleeper)  # the next may
    assert second.dir != run.dir and second.state() == "running"


def test_a_run_being_started_has_a_live_process_behind_it(tmp_path, bears, sleeper, monkeypatch):
    """Between a run's spec.json and its worker's pid, the starter's pid stands in. Once the run
    had no process for that moment: it looked failed, and a second starter saw no run."""
    import os
    import subprocess

    root = tmp_path / "runs"
    arm = runner.Arm("agent", root=root)
    popen, seen = subprocess.Popen, {}

    def spawn(cmd, **kw):  # the moment the worker is started: its pid is not on disk yet
        run = arm.run("r01")  # the run is on disk already
        seen.update(
            pid=int((run.dir / "pid").read_text()),
            state=run.state(),
            active=arm.active().run_id,
            running=runner.running(root).run_id,
        )
        return popen(cmd, **kw)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    run = arm.start({"steps": 200}, python=sleeper)
    assert seen == {"pid": os.getpid(), "state": "running", "active": "r01", "running": "r01"}
    assert int((run.dir / "pid").read_text()) != os.getpid() and run.alive()
    assert not (run.dir / "result.json").exists()


def test_a_run_whose_worker_cannot_start_has_failed(tmp_path, bears):
    arm = runner.Arm("agent", root=tmp_path)
    with pytest.raises(OSError):
        arm.start({"steps": 200}, python=str(tmp_path / "no-such-python"))
    run = arm.run("r01")
    assert run.state() == "failed" and "the worker did not start" in run.result["error"]
    assert runner.running(tmp_path) is None and run.charge() == 0
    (arm.dir / "r02").mkdir()  # a start that ended between the folder and its spec.json
    assert [r.run_id for r in arm.runs()] == ["r01"] and arm.next_id() == "r03"
    # once the next id was the count of runs + 1, r02, and every later start failed on its folder
    assert arm.start({"steps": 200}, python="true").run_id == "r03"


def test_a_run_that_still_trains_is_not_removed_or_started_twice(
    tmp_path, bears, sleeper, tune_run, monkeypatch
):
    """ensure (the reference and final steps of tune_run.py), called again while its run trains.
    Once it removed the run's folder first; with the folder gone the run no longer counted as
    training, and a second worker was started next to the first, into the same model folder."""
    import os
    import signal

    final = runner.Arm("final", root=tmp_path / "runs")
    start, started = runner.Arm.start, []

    def start_sleeper(self, *a, **kw):  # the real start, with a worker that only sleeps
        run = start(self, *a, **(kw | {"python": sleeper}))
        started.append(run.run_id)
        return run

    monkeypatch.setattr(runner.Arm, "start", start_sleeper)
    monkeypatch.setattr(runner.Arm, "wait", lambda self, run, **kw: run.state())  # do not wait
    kw = {"train_seed": 1, "data_seed": 0, "charged": False, "note": "agent's recipe"}
    tune_run.ensure(final, "agent_d1", {"steps": 200}, **kw)
    d = final.dir / "agent_d1"
    pid = int((d / "pid").read_text())
    (d / "progress.jsonl").write_text('{"kind": "epoch", "step": 26}\n')  # its worker's, so far
    busy = "not started, and nothing removed: run final/agent_d1 is still running; one at a time"
    with pytest.raises(SystemExit, match=f"final/agent_d1: {busy}"):
        tune_run.ensure(final, "agent_d1", {"steps": 200}, **kw)
    assert started == ["agent_d1"] and (d / "progress.jsonl").exists()
    assert int((d / "pid").read_text()) == pid and final.run("agent_d1").alive()
    # the step's next run waits its turn too, and what an earlier try of it left stays
    d2 = final.dir / "agent_d2"
    d2.mkdir()
    (d2 / "spec.json").write_text(json.dumps({"arm": "final", "run_id": "agent_d2"}))
    (d2 / "result.json").write_text(json.dumps({"state": "failed", "error": "killed"}))
    with pytest.raises(SystemExit, match=f"final/agent_d2: {busy}"):
        tune_run.ensure(final, "agent_d2", {"steps": 200}, **kw)
    assert json.loads((d2 / "result.json").read_text())["error"] == "killed"
    with pytest.raises(SystemExit, match=f"random: {busy}"):
        tune_run.start(runner.Arm("random", root=tmp_path / "runs"), {"steps": 200})
    assert started == ["agent_d1"]

    os.kill(pid, signal.SIGKILL)  # the training dies, with no result
    os.waitpid(pid, 0)
    tune_run.ensure(final, "agent_d1", {"steps": 200}, **kw)  # ended: again, in an empty folder
    assert started == ["agent_d1", "agent_d1"] and not (d / "progress.jsonl").exists()
    pid = int((d / "pid").read_text())
    assert final.run("agent_d1").alive() and final.run("agent_d1").spec["train_seed"] == 1
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    # a stored result is kept, finished or stopped early; a failed one is trained again
    for state in ("finished", "stopped"):
        jobrunner.write_json(d / "result.json", {"state": state, "steps_done": 104})
        tune_run.ensure(final, "agent_d1", {"steps": 200}, **kw)
        assert started == ["agent_d1", "agent_d1"] and final.run("agent_d1").state() == state
    tune_run.ensure(final, "agent_d2", {"steps": 200}, **kw)
    assert started[2:] == ["agent_d2"] and final.run("agent_d2").result is None


def test_an_unexpected_exception_is_logged_as_an_error(tmp_path, bears, monkeypatch):
    """A tool that ends in an exception nobody expected: once its call was not logged at all,
    because the log line was built from a result the tool never returned."""
    _ref_run(tmp_path, "ref0", 13.0, 55.0)
    (tmp_path / "reference_ready").touch()
    server = build_server("agent", 1200, root=tmp_path, python="true")

    def last():
        return json.loads((tmp_path / "agent" / "calls.jsonl").read_text().splitlines()[-1])

    assert "False-alarm limit 16.0%" in call(server, "list_runs")
    assert last()["error"] is False and "unexpected" not in last()

    def broken(*a, **kw):
        raise RuntimeError("no disk")

    monkeypatch.setattr(runner, "fa_limit", broken)
    with pytest.raises(Exception, match="Error executing tool list_runs"):
        call(server, "list_runs")
    row = last()
    assert row["tool"] == "list_runs" and row["error"] is True and row["unexpected"] is True
    assert row["result"] == "RuntimeError: no disk" and list(row)[:6] == [
        "t", "seconds", "tool", "args", "error", "result"]  # fmt: skip
    with pytest.raises(Exception, match="unknown knob"):  # an expected error: a refused config
        call(server, "start_training", config={"lr": 0.1})
    assert last()["error"] is True and "unexpected" not in last()
    with pytest.raises(Exception, match="unknown run_id"):  # the tool's own refusal
        call(server, "watch", run_id="r09")
    assert last()["error"] is True and "unexpected" not in last()


def test_the_worker_writes_its_result_whole(tmp_path, monkeypatch):
    """The run's result appears in one step, as the rename of a finished file in its folder: the
    server's watch reads it as it appears, and once it could find half of it."""
    import os

    from agentic_synth.tune import worker

    d = tmp_path / "agent" / "r01"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(
        json.dumps(
            {
                "arm": "agent",
                "run_id": "r01",
                "config": {},
                "data_seed": 0,
                "curves": False,
                "stop_epoch": None,
                "per_epoch": 26,
            }
        )
    )
    replace, seen = os.replace, []

    def watched(src, dst):  # the step itself: what is on disk just before it
        assert Path(dst) == d / "result.json" and Path(src).parent == d
        seen.append((json.loads(Path(src).read_text())["state"], runner.Run(d).result))
        replace(src, dst)

    def no_lists(*a):  # the training fails before any model is loaded
        raise RuntimeError("no lists")

    monkeypatch.setattr(os, "replace", watched)
    monkeypatch.setattr(runner, "train_list", no_lists)
    worker.main(str(d))
    res = runner.Run(d).result
    assert seen == [("failed", None)] and res["error"] == "RuntimeError: no lists"
    assert res["state"] == "failed" and res["steps_done"] == 0
    assert [p.name for p in d.iterdir() if p.name.endswith(".tmp")] == []
