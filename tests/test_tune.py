import asyncio
import json
import random

import pytest

from agentic_synth.tune import runner, space
from agentic_synth.tune.server import build_server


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
    spec = {"arm": "reference", "run_id": run_id, "config": space.DEFAULT, "train_seed": 0,
            "planned_steps": 988, "note": "", "per_epoch": 26, "epochs": 38}  # fmt: skip
    dev = {"mean": mean, "bear": mean + 1, "panda": mean - 1, "fa": fa, "missed": 20.0,
           "p2b": 1.0}  # fmt: skip
    (d / "spec.json").write_text(json.dumps(spec))
    (d / "result.json").write_text(json.dumps({"state": "finished", "steps_done": 988,
                                               "epochs_done": 38, "dev": dev}))  # fmt: skip


def call(server, tool, **args):
    res = asyncio.run(server.call_tool(tool, args))
    return "\n".join(c.text for c in res.content if hasattr(c, "text"))


def test_server_budget_limit_and_submit(tmp_path, bears):
    _ref_run(tmp_path, "ref0", 13.0, 55.0)
    _ref_run(tmp_path, "ref1", 15.0, 57.0)
    (tmp_path / "reference_ready").touch()
    # "true" stands in for the worker: the run starts, then ends without a result
    server = build_server("agent", 1200, root=tmp_path, python="true")
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"get_task", "start_training", "watch", "stop_training", "list_runs",
                     "submit_final"}  # fmt: skip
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
