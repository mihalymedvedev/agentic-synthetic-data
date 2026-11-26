import asyncio
import json
from pathlib import Path

import pytest
from PIL import Image

from agentic_synth.improve import analysis, jobs
from agentic_synth.improve.server import build_server


def _img(path, color=(120, 90, 60)):
    Image.new("RGB", (64, 48), color).save(path)
    return str(path)


@pytest.fixture
def preds(tmp_path):
    neg1, neg2, pos = (_img(tmp_path / f"{k}.png") for k in ("n1", "n2", "p1"))
    return [
        {"image": neg1, "gt": [], "dets": [[0, 0.8, [0.1, 0.1, 0.5, 0.5]]]},
        {"image": neg2, "gt": [], "dets": []},
        {"image": pos, "gt": [[1, [0.0, 0.0, 0.5, 0.5]], [0, [0.6, 0.6, 0.7, 0.7]]],
         "dets": [[0, 0.9, [0.0, 0.0, 0.5, 0.5]]]},
    ]  # fmt: skip


def test_summary_and_failures(preds):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    s = analysis.summary(preds, kinds)
    assert s["fa_n"] == [1, 2] and s["fa_by_kind"]["red panda"] == [1, 1]
    assert s["missed_n"] == [1, 2] and s["missed_by"]["bear, small"] == [1, 1]
    assert s["mixed"]["panda_as_bear"] == 1
    fa = analysis.failures(preds, kinds, "false_alarms")
    assert [f["why"] for f in fa] == ["red panda"]
    assert analysis.failures(preds, kinds, "false_alarms", "dog") == []
    assert analysis.failures(preds, kinds, "missed")[0]["why"] == "bear (small)"
    assert analysis.failures(preds, kinds, "confused")[0]["why"] == "panda (large) as bear"
    png = analysis.sheet(fa, "title")
    assert png[:4] == b"\x89PNG"


def _ref(root, job_id, preds, dev, val=None):
    d = root / "reference" / job_id
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"kind": "train", "arm": "reference", "job_id": job_id,
                                             "charged": False, "started": 0, "sets": [],
                                             "set_ids": [], "train_seed": 0}))  # fmt: skip
    res = {"state": "finished", "weights": "w.pt", "dev": dev} | ({"val": val} if val else {})
    (d / "result.json").write_text(json.dumps(res))
    (d / "preds_dev.json").write_text(json.dumps(preds))


def _job(arm_dir, job_id, spec, result, preds=None):
    d = arm_dir / job_id
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"arm": arm_dir.name, "job_id": job_id,
                                             "charged": True} | spec))  # fmt: skip
    (d / "result.json").write_text(json.dumps(result))
    if preds is not None:
        (d / "preds_dev.json").write_text(json.dumps(preds))


def call(server, tool, **args):
    res = asyncio.run(server.call_tool(tool, args))
    return res.content


def text(content):
    return "\n".join(c.text for c in content if getattr(c, "type", "") == "text")


def test_server(tmp_path, preds, monkeypatch):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    monkeypatch.setattr(analysis, "kinds", lambda split: kinds)
    dev = analysis.summary(preds, kinds) | {"bear": 50.0, "panda": 60.0, "mean": 55.0}
    _ref(tmp_path, "start0", preds, dev)
    _ref(tmp_path, "start1", preds, dev | {"mean": 57.0})
    server = build_server(20, 1, root=tmp_path, python="true", gate_wait_s=0)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"get_task", "evaluate", "show_failures", "generate_images", "show_images",
                     "train", "wait", "status", "submit_final"}  # fmt: skip
    with pytest.raises(Exception, match="call get_task first"):
        call(server, "status")
    assert "not open yet" in text(call(server, "get_task", arm="a1"))
    (tmp_path / "ready_a1").touch()
    task = text(call(server, "get_task", arm="a1"))
    assert "20 generated images" in task and "differ by 2.0 points" in task
    with pytest.raises(Exception, match="this session is arm a1"):
        call(server, "get_task", arm="a2")
    assert "red panda 1/1 (100%)" in text(call(server, "evaluate", models=["start0", "start1"]))
    shown = call(server, "show_failures", model="start0", what="false_alarms")
    assert any(getattr(c, "type", "") == "image" for c in shown)
    assert list((tmp_path / "a1" / "sheets").glob("*.png"))
    with pytest.raises(Exception, match="scenes are required"):
        call(server, "generate_images", subject="red panda", n=5)
    with pytest.raises(Exception, match="names a group"):
        call(server, "generate_images", subject="animal", n=2, scenes=["A raccoon on a log"])
    with pytest.raises(Exception, match="caption 2: the caption does not name its animal"):
        call(server, "generate_images", subject="look-alikes", n=2,
             scenes=["A raccoon on a log", "A skunk in grass"],
             animals=["raccoon", "badger"])  # fmt: skip
    with pytest.raises(Exception, match="one per caption"):
        call(server, "generate_images", subject="red panda", n=2,
             scenes=["a red panda", "two red pandas"], animals=["red panda"] * 3)  # fmt: skip
    with pytest.raises(Exception, match="no box"):
        call(server, "generate_images", subject="bear", n=2, animals=["bear"])
    with pytest.raises(Exception, match="do not fit"):
        call(server, "generate_images", subject="bear", n=30)
    out = text(call(server, "generate_images", subject="bear", n=10, mode="layout"))
    assert "Started g01" in out
    arm = jobs.Arm("a1", tmp_path)
    arm.wait(arm.job("g01"), timeout_s=10, poll_s=0.1)  # "true" exits: a failed job, no images
    assert arm.images_used() == 0
    with pytest.raises(Exception, match="not a finished image set"):
        call(server, "train", image_sets=["g01"])
    assert "g01 | generate | 10 bear (layout) | failed" in text(call(server, "status"))
    assert "Submitted start0" in text(call(server, "submit_final", model="start0", report="# r"))
    final = json.loads((tmp_path / "a1" / "final.json").read_text())
    assert final["model"] == "start0" and final["sets"] == []
    with pytest.raises(Exception, match="already submitted"):
        call(server, "submit_final", model="start0", report="x")
    log = [json.loads(x) for x in (tmp_path / "a1" / "calls.jsonl").read_text().splitlines()]
    assert any(x["sheet"] for x in log) and any(x["error"] for x in log)


def test_relative_root_is_resolved(tmp_path, monkeypatch):
    # A relative --root once doubled the path in every training's data.yaml.
    monkeypatch.chdir(tmp_path)
    a = jobs.Arm("q1", Path("runs/rounds"))
    assert a.root.is_absolute() and a.dir == tmp_path / "runs" / "rounds" / "q1"


def test_qwen_answer_parsing():
    pytest.importorskip("mlx_lm")
    from agentic_synth.improve.qwen_agent import parse_answer

    tools = [{"type": "function", "function": {"name": "wait", "description": "", "parameters": {
        "type": "object", "properties": {"job_id": {"type": "string"},
                                         "max_minutes": {"type": "integer"}}}}}]  # fmt: skip
    call = "<tool_call>\n<function=wait>\n<parameter=job_id>\nt01\n</parameter>\n" \
           "<parameter=max_minutes>\n15\n</parameter>\n</function>\n</tool_call>"  # fmt: skip
    thinking, text, calls, closed = parse_answer("I wait for t01.\n</think>\n\nWaiting.\n" + call,
                                                 tools)  # fmt: skip
    assert closed and thinking == "I wait for t01." and text == "Waiting."
    assert calls[0].name == "wait" and calls[0].args == {"job_id": "t01", "max_minutes": 15}
    thinking, text, calls, closed = parse_answer("Now wait.\n\n" + call, tools)  # no </think>
    assert not closed and text == "" and thinking == "Now wait." and calls[0].name == "wait"
    assert parse_answer("still thinking about", tools)[2] == []


def test_rounds(tmp_path, preds, monkeypatch):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    monkeypatch.setattr(analysis, "kinds", lambda split: kinds)
    dev = analysis.summary(preds, kinds) | {"bear": 50.0, "panda": 60.0, "mean": 55.0}
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    _ref(tmp_path, "start0", preds, dev, val)
    _ref(tmp_path, "start1", preds, dev | {"mean": 57.0}, val | {"mean": 51.0})
    server = build_server(root=tmp_path, python="true", arms=("c1",), gate_wait_s=0, rounds=2,
                          round_images=5)  # fmt: skip
    (tmp_path / "ready_c1").touch()
    task = text(call(server, "get_task", arm="c1"))
    assert "up to 2 of them" in task and "On D_val" in task and "+1.5 AP" in task
    with pytest.raises(Exception, match="do not fit into this round: 5 of 5"):
        call(server, "generate_images", subject="bear", n=6)
    with pytest.raises(Exception, match="fixed at 0"):
        call(server, "train", train_seed=1)
    c1 = tmp_path / "c1"
    kept = tmp_path / "kept.txt"
    kept.write_text(preds[2]["image"] + "\n")
    gen = {"kind": "generate", "subject": "bear", "n": 5, "mode": "free", "scenes": []}
    done = {"state": "finished", "n_generated": 5, "n_kept": 1, "kept_list": str(kept),
            "dropped": {}, "dropped_images": []}  # fmt: skip
    _job(c1, "g01", gen | {"started": 1}, done)
    _job(c1, "t01", {"kind": "train", "started": 2, "set_ids": ["g01"], "sets": [str(kept)],
                     "train_seed": 0, "round": 1},
         {"state": "finished", "weights": "w.pt", "dev": dev,
          "val": val | {"mean": 53.0, "fa": 25.0}}, preds)  # fmt: skip
    out = text(call(server, "wait", job_id="t01"))
    assert "Round 1 on D_val" in out and "(+3.0)" in out and "not met; 1 rounds are left" in out
    assert "Round 2 of 2: 0 of 5" in text(call(server, "status"))
    _job(c1, "g02", gen | {"started": 3}, done)
    with pytest.raises(Exception, match="1 images do not fit into this round: 0 of 5"):
        call(server, "generate_images", subject="bear", n=1)
    _job(c1, "t02", {"kind": "train", "started": 4, "set_ids": ["g01", "g02"],
                     "sets": [str(kept)] * 2, "train_seed": 0, "round": 2},
         {"state": "finished", "weights": "w.pt", "dev": dev,
          "val": val | {"mean": 53.5, "fa": 24.0}}, preds)  # fmt: skip
    out = text(call(server, "wait", job_id="t02"))
    assert "(t01 → t02)" in out and "The stop rule is met" in out
    with pytest.raises(Exception, match="all 2 rounds are used"):
        call(server, "generate_images", subject="bear", n=1)
    call(server, "submit_final", model="t01", report="# r")
    final = json.loads((c1 / "final.json").read_text())
    assert final["val"]["mean"] == 53.0 and [r["model"] for r in final["rounds"]] == ["t01", "t02"]


def test_jobs_in_two_folders_train_into_two_model_folders(tmp_path, monkeypatch):
    from agentic_synth.detector import yolo
    from agentic_synth.improve import worker

    trained = []

    def train(name, *a, **kw):
        trained.append(name)
        return yolo.PROJECT / name / "weights" / "last.pt", 60.0

    monkeypatch.setattr(yolo, "PROJECT", tmp_path / "yolo")
    monkeypatch.setattr(yolo, "train", train)
    monkeypatch.setattr(worker, "base_list", lambda seed: ["a.jpg", "b.jpg"])
    monkeypatch.setattr(worker, "evaluate", lambda *a: {})
    monkeypatch.setattr(worker, "log_db", lambda *a: None)
    spec = {"arm": "q2", "job_id": "t02", "sets": [], "data_seed": 0, "train_seed": 0,
            "eval_splits": []}  # fmt: skip
    for root in (tmp_path / "improve", tmp_path / "rounds", tmp_path / "other" / "improve"):
        d = root / "q2" / "t02"
        d.mkdir(parents=True)
        if root.parent.name == "other":  # a second jobs folder named improve
            with pytest.raises(ValueError, match="another job's model"):
                worker.run_train(d, spec)
        else:
            worker.run_train(d, spec)
    assert trained == ["improve_q2_t02", "rounds_q2_t02"]  # the improve names as before


def test_a_job_run_again_reuses_its_own_model_folder(tmp_path):
    from agentic_synth.improve.worker import claim

    out, job = tmp_path / "yolo" / "improve_q2_t02", tmp_path / "improve" / "q2" / "t02"
    claim(out, job)
    claim(out, job)  # improve_run.ensure starts a failed job again in the same folder
    old = tmp_path / "yolo" / "improve_q2_t01"  # trained before the marks
    old.mkdir()
    with pytest.raises(ValueError):
        claim(old, tmp_path / "improve" / "q2" / "t01")


# --- the rules outside the agent, and the server's error paths ---------------------------------


@pytest.mark.parametrize(
    ("d_fa", "d_ap", "ok"),
    [
        ([-9.4, -13.9, -6.2], 1.9, True),  # fewer on every data seed, AP up
        ([-9.3, -13.3, -6.8], -0.98, True),  # AP below the control's, within the 1 point
        ([-9.3, -13.3, -6.8], -1.0, True),  # the margin itself still passes
        ([-6.9, -12.4, -1.5], -1.7, False),  # fewer false alarms, AP more than 1 point lower
        ([-5.9, -3.8, 2.7], -2.5, False),
        ([-4.0, -1.0, 2.0], 0.5, True),  # 2 of 3 data seeds are enough
        ([-9.0, 1.0, 2.0], 0.5, False),  # fewer on average, but on 1 data seed only
        ([-1.0, -1.0, 5.0], 0.5, False),  # on 2 data seeds, but not on average
        ([0.0, 0.0, 0.0], 3.0, False),  # as many is not fewer
    ],
)
def test_success_rule(d_fa, d_ap, ok):
    assert analysis.success(d_fa, d_ap) is ok


def test_failure_kinds_as_evaluate_lists_them(preds):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    for kind in ("bear, small", "Bear", "small", "bear (small)", " SMALL  bear "):
        assert [f["why"] for f in analysis.failures(preds, kinds, "missed", kind)] == [
            "bear (small)"
        ], kind
    assert analysis.failures(preds, kinds, "missed", "panda") == []  # the panda was found
    assert analysis.failures(preds, kinds, "confused", "panda, large")[0]["why"].endswith("bear")
    assert len(analysis.failures(preds, kinds, "false_alarms", " Red  Panda ")) == 1
    for what, kind in (("missed", "red panda"), ("missed", "huge"), ("false_alarms", "lemur")):
        with pytest.raises(ValueError, match="is none of"):  # not: "no such failures"
            analysis.failures(preds, kinds, what, kind)
    # no box is two classes or two sizes: once these gave an empty list, read as no failures
    for what, kind in (("missed", "bear panda"), ("missed", "small, large"),
                       ("confused", "Panda (large) bear")):  # fmt: skip
        with pytest.raises(ValueError, match="names more than one class or size; give one"):
            analysis.failures(preds, kinds, what, kind)


def _open_server(tmp_path, preds, monkeypatch, arm="a1", **kw):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    monkeypatch.setattr(analysis, "kinds", lambda split: kinds)
    dev = analysis.summary(preds, kinds) | {"bear": 50.0, "panda": 60.0, "mean": 55.0}
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    _ref(tmp_path, "start0", preds, dev, val)
    _ref(tmp_path, "start1", preds, dev | {"mean": 57.0}, val | {"mean": 51.0})
    server = build_server(root=tmp_path, python="true", arms=(arm,), gate_wait_s=0, **kw)
    (tmp_path / f"ready_{arm}").touch()
    call(server, "get_task", arm=arm)
    return server, dev, val


def _calls(tmp_path, arm="a1"):
    return [json.loads(x) for x in (tmp_path / arm / "calls.jsonl").read_text().splitlines()]


def test_the_gate_holds_every_tool_until_it_opens(tmp_path, preds, monkeypatch):
    kinds = {preds[0]["image"]: "red panda", preds[1]["image"]: "dog"}
    monkeypatch.setattr(analysis, "kinds", lambda split: kinds)
    dev = analysis.summary(preds, kinds) | {"bear": 50.0, "panda": 60.0, "mean": 55.0}
    _ref(tmp_path, "start0", preds, dev)
    _ref(tmp_path, "start1", preds, dev)
    server = build_server(20, 1, root=tmp_path, python="true", gate_wait_s=0)
    with pytest.raises(Exception, match="call get_task first"):
        call(server, "evaluate", models=["start0"])  # the start models are behind the gate too
    assert "not open yet" in text(call(server, "get_task", arm="a1"))
    for tool, args in (("status", {}), ("evaluate", {"models": ["start0"]}),
                       ("generate_images", {"subject": "bear", "n": 2}),
                       ("train", {"image_sets": []}),
                       ("submit_final", {"model": "start0", "report": "x"})):  # fmt: skip
        with pytest.raises(Exception, match="not open yet; call get_task again"):
            call(server, tool, **args)
    assert not (tmp_path / "a1" / "final.json").exists()
    assert [p.name for p in (tmp_path / "a1").iterdir()] == ["calls.jsonl"]  # no job started
    with pytest.raises(Exception, match="this session is arm a1"):
        call(server, "get_task", arm="a2")
    (tmp_path / "ready_a1").touch()
    assert text(call(server, "get_task", arm="a1")).startswith("# Task")
    assert "Budget: 0 of 20 images" in text(call(server, "status"))
    log = _calls(tmp_path)  # the calls before the gate opened are in the arm's own log
    assert [x["tool"] for x in log[:2]] == ["get_task", "status"] and log[1]["error"]
    assert (tmp_path / "unassigned" / "calls.jsonl").exists()  # only the call before get_task


def test_an_unexpected_exception_is_logged_as_an_error(tmp_path, preds, monkeypatch):
    server, _, _ = _open_server(tmp_path, preds, monkeypatch)

    def broken(*a, **kw):
        raise RuntimeError("no font")

    monkeypatch.setattr(analysis, "sheet", broken)
    with pytest.raises(Exception, match="Error executing tool show_failures"):
        call(server, "show_failures", model="start0")
    row = _calls(tmp_path)[-1]
    assert row["tool"] == "show_failures" and row["error"] is True and row["unexpected"] is True
    assert row["result"] == "RuntimeError: no font"
    with pytest.raises(Exception, match="what must be"):  # an expected error: no such mark
        call(server, "show_failures", model="start0", what="all")
    assert _calls(tmp_path)[-1]["error"] is True and "unexpected" not in _calls(tmp_path)[-1]
    with pytest.raises(Exception, match="is none of: bear, large, medium, panda, small"):
        call(server, "show_failures", model="start0", what="missed", kind="bear, tiny")
    with pytest.raises(Exception, match="'bear panda' names more than one class or size"):
        call(server, "show_failures", model="start0", what="confused", kind="bear panda")
    assert _calls(tmp_path)[-1]["error"] is True and "unexpected" not in _calls(tmp_path)[-1]


def test_subject_is_normalized_and_a_bear_gets_no_boxless_set(tmp_path, preds, monkeypatch):
    server, _, _ = _open_server(tmp_path, preds, monkeypatch)
    for animals in (["Bear"], ["giant pandas"], ["polar bear"]):
        with pytest.raises(Exception, match="is a bear or panda"):
            call(server, "generate_images", subject="look-alikes", n=2,
                 scenes=[f"A {animals[0]} in a forest"], animals=animals)  # fmt: skip
    with pytest.raises(Exception, match="subject is empty"):
        call(server, "generate_images", subject="  ", n=2, scenes=["A skunk"], animals=["skunk"])
    # "Bear" once was "another subject": free mode, no box, kept by the check as a look-alike
    assert "Started g01: 2 bear images, layout" in text(
        call(server, "generate_images", subject=" Bear ", n=2, mode="layout")
    )
    spec = jobs.Arm("a1", tmp_path).job("g01").spec
    assert spec["subject"] == "bear" and spec["animals"] == []


def test_budget_counts_what_a_failed_job_made(tmp_path, preds, monkeypatch):
    server, _, _ = _open_server(tmp_path, preds, monkeypatch, budget_images=20,
                                budget_trainings=2)  # fmt: skip
    a1 = tmp_path / "a1"
    gen = {"kind": "generate", "subject": "bear", "n": 10, "mode": "free", "scenes": []}
    _job(a1, "g01", gen | {"started": 1}, {"state": "failed", "error": "the check crashed"})
    (a1 / "g01" / "raw").mkdir()
    for k in range(3):  # it had made 3 of its 10 images
        _img(a1 / "g01" / "raw" / f"g01_{k:03d}.png")
    arm = jobs.Arm("a1", tmp_path)
    assert arm.images_used() == 3  # not 0: a failed generation does not give its images back
    (a1 / "g02").mkdir()  # a worker that died without a result, after 2 images
    spec = gen | {"arm": "a1", "job_id": "g02", "charged": True, "started": 2}
    (a1 / "g02" / "spec.json").write_text(json.dumps(spec))
    (a1 / "g02" / "raw").mkdir()
    _img(a1 / "g02" / "raw" / "g02_000.png")
    _img(a1 / "g02" / "raw" / "g02_001.png")
    assert arm.images_used() == 5
    assert "g02 failed: the worker ended without a result" in text(
        call(server, "wait", job_id="g02")  # once: "still running", for ever
    )
    assert json.loads((a1 / "g02" / "result.json").read_text())["state"] == "failed"
    _job(a1, "g03", gen | {"started": 3}, {"state": "finished", "n_generated": 10, "n_kept": 9,
                                           "kept_list": "", "dropped": {},
                                           "dropped_images": []})  # fmt: skip
    assert arm.images_used() == 15
    with pytest.raises(Exception, match="6 images do not fit: 5 are left"):
        call(server, "generate_images", subject="bear", n=6)
    _job(a1, "t01", {"kind": "train", "started": 4, "set_ids": [], "sets": [], "train_seed": 0},
         {"state": "failed", "error": "out of memory"})  # fmt: skip
    assert arm.trainings_used() == 0  # a failed training gave no model: not counted
    assert "Budget: 15 of 20 images and 0 of 2 trainings used." in text(call(server, "status"))


def test_wait_without_an_id_reports_a_job_that_ended_since_the_last_call(tmp_path, preds,
                                                                          monkeypatch):  # fmt: skip
    import time

    server, _, _ = _open_server(tmp_path, preds, monkeypatch, budget_images=20,
                                budget_trainings=2)  # fmt: skip
    arm = jobs.Arm("a1", tmp_path)
    nothing = "No job is running. Budget: 0 of 20 images and 0 of 2 trainings used."
    assert text(call(server, "wait")) == nothing

    def started(job_id):  # through the tool; the worker ("true") has ended, with no result
        assert f"Started {job_id}" in text(call(server, "generate_images", subject="bear", n=4))
        while arm.job(job_id).alive():
            time.sleep(0.01)

    started("g01")
    # once: "No job is running", and the agent never heard that its job had died
    died = f"g01 failed: {jobs.DEAD}\nBudget: 0 of 20 images and 0 of 2 trainings used."
    assert text(call(server, "wait")) == died
    assert text(call(server, "wait")) == nothing  # told once

    started("g02")  # this one finished while the agent did something else
    done = {"state": "finished", "n_generated": 4, "n_kept": 3, "kept_list": "",
            "dropped": {"OWLv2 does not find the bear": 1}, "dropped_images": []}  # fmt: skip
    (arm.dir / "g02" / "result.json").write_text(json.dumps(done))
    report = (
        "g02 done: 3 of 4 bear images kept (dropped: OWLv2 does not find the bear: 1). "
        "Use it in train as g02. Budget: 4 of 20 images and 0 of 2 trainings used."
    )
    assert text(call(server, "wait")) == report  # once: "No job is running"
    assert text(call(server, "wait")) == nothing.replace("0 of 20", "4 of 20")
    assert text(call(server, "wait", job_id="g02")) == report  # by its id: as before, any time

    started("g03")
    assert text(call(server, "wait", job_id="g03")).startswith("g03 failed")  # told by its id:
    assert text(call(server, "wait")).startswith("No job is running.")  # not a second time

    # a job of an earlier session of this run, whose worker died without a result
    gen = {"kind": "generate", "subject": "panda", "n": 2, "mode": "free", "scenes": []}
    for job_id, at in (("g04", 4), ("g05", 5)):
        (arm.dir / job_id).mkdir()
        spec = gen | {"arm": "a1", "job_id": job_id, "charged": True, "started": at}
        (arm.dir / job_id / "spec.json").write_text(json.dumps(spec))
    assert text(call(server, "wait")).startswith("g05 failed: the worker ended")  # the newest
    assert text(call(server, "wait")).startswith("g04 failed: the worker ended")
    assert text(call(server, "wait")).startswith("No job is running.")
    assert [r.state() for r in arm.jobs()] == ["failed", "finished", "failed", "failed", "failed"]


def test_a_failed_training_does_not_open_a_new_round(tmp_path, preds, monkeypatch):
    server, dev, val = _open_server(tmp_path, preds, monkeypatch, arm="c1", rounds=2,
                                    round_images=5)  # fmt: skip
    c1 = tmp_path / "c1"
    kept = tmp_path / "kept.txt"
    kept.write_text(preds[2]["image"] + "\n")
    gen = {"kind": "generate", "subject": "bear", "n": 5, "mode": "free", "scenes": []}
    done = {"state": "finished", "n_generated": 5, "n_kept": 1, "kept_list": str(kept),
            "dropped": {}, "dropped_images": []}  # fmt: skip
    train = {"kind": "train", "set_ids": ["g01"], "sets": [str(kept)], "train_seed": 0}
    _job(c1, "g01", gen | {"started": 1}, done)
    _job(c1, "t01", train | {"started": 2, "round": 1}, {"state": "failed", "error": "killed"})
    # round 1 is still open and its 5 images are used: once the failed training reset the count,
    # and the round took 5 more images each time a training failed
    with pytest.raises(Exception, match="1 images do not fit into this round: 0 of 5"):
        call(server, "generate_images", subject="bear", n=1)
    assert "Round 1 of 2: 5 of 5 images used in it." in text(call(server, "status"))
    assert "t01 failed: killed\nBudget: 5 of 10 images and 0 of 2 trainings" in text(
        call(server, "wait", job_id="t01")
    )
    _job(c1, "t02", train | {"started": 3, "round": 1},
         {"state": "finished", "weights": "w.pt", "dev": dev,
          "val": val | {"mean": 53.0, "fa": 25.0}}, preds)  # fmt: skip
    out = text(call(server, "wait", job_id="t02"))
    assert "Round 1 on D_val** (start0 → t02)" in out and "not met; 1 rounds are left" in out
    assert "Round 2 of 2: 0 of 5 images used in it." in text(call(server, "status"))


def test_round_verdict_is_the_stop_rule(tmp_path, preds):
    from agentic_synth.improve.server import STOP_AP, STOP_FA, round_verdict

    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    _ref(tmp_path, "start0", preds, {}, val)
    a = jobs.Arm("c1", tmp_path)
    train = {"kind": "train", "set_ids": [], "sets": [], "train_seed": 0}
    cases = [  # (gain in AP, cut in false alarms, stop)
        (0.4, -2.0, True), (STOP_AP, 0.0, False), (STOP_AP - 0.1, STOP_FA, False),
        (STOP_AP - 0.1, STOP_FA - 0.5, True), (-3.0, STOP_FA + 2, False),
    ]  # fmt: skip
    for k, (gain, cut, stop) in enumerate(cases, 1):
        v = val | {"mean": val["mean"] + gain, "fa": val["fa"] - cut}
        _job(a.dir, f"t{k:02d}", train | {"started": k, "round": 1}, {"state": "finished",
                                                                      "val": v})  # fmt: skip
        rv = round_verdict(a, a.job(f"t{k:02d}"))
        assert rv["stop"] is stop and rv["prev"] == ("start0" if k == 1 else f"t{k - 1:02d}")
        assert rv["gain"] == pytest.approx(gain) and rv["cut"] == pytest.approx(cut)
        val = v
    # a failed training is no round: the next one is compared with the last finished model
    _job(a.dir, "t06", train | {"started": 6, "round": 2}, {"state": "failed", "error": "x"})
    _job(a.dir, "t07", train | {"started": 7, "round": 2}, {"state": "finished", "val": val})
    rv = round_verdict(a, a.job("t07"))
    assert (rv["prev"], rv["round"], rv["stop"]) == ("t05", 2, True)


@pytest.fixture
def improve_run():
    """scripts/improve_run.py as a module; rounds_run.py uses its `ensure` too."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "improve_run", Path(__file__).parents[1] / "scripts" / "improve_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sleeper(tmp_path):
    """A worker that does nothing for a minute, in place of the Python that runs a job."""
    import contextlib
    import os
    import signal

    exe = tmp_path / "worker.sh"
    exe.write_text("#!/bin/sh\nexec sleep 60\n")
    exe.chmod(0o755)
    yield str(exe)
    for f in tmp_path.glob("jobs/*/*/pid"):  # no worker outlives its test
        pid = int(f.read_text())
        with contextlib.suppress(ChildProcessError):  # ended and collected: not ours any more
            if os.waitpid(pid, os.WNOHANG) == (0, 0):  # our child, and it still runs
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def test_two_starters_start_one_job(tmp_path, sleeper, monkeypatch):
    import os
    import signal
    import threading
    import time

    root = tmp_path / "jobs"
    check = jobs.any_active

    def slow_check(r):  # time for every starter to pass the check, if they were let to
        busy = check(r)
        time.sleep(0.05)
        return busy

    monkeypatch.setattr(jobs, "any_active", slow_check)
    started, refused = [], []
    go = threading.Barrier(6)

    def start(k):
        go.wait()
        try:
            started.append(jobs.Arm(f"a{k % 3}", root).start("generate", {"n": 1}, python=sleeper))
        except ValueError as e:
            refused.append(str(e))

    threads = [threading.Thread(target=start, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(started) == 1 and len(refused) == 5
    assert all("is still running; one at a time" in x for x in refused)
    run = started[0]
    pid = int((run.dir / "pid").read_text())
    assert pid != os.getpid() and run.alive() and jobs.result_of(run) is None
    assert jobs.Arm(run.spec["arm"], root).images_used() == 1  # while it runs: what it asked for
    os.kill(pid, signal.SIGKILL)  # no result.json: once the job then ran for ever
    assert jobs.Arm(run.spec["arm"], root).wait(run, timeout_s=10, poll_s=0.02) == "failed"
    assert json.loads((run.dir / "result.json").read_text()) == {"state": "failed",
                                                                  "error": jobs.DEAD}  # fmt: skip
    assert jobs.any_active(root) is None
    second = jobs.Arm("a0", root).start("generate", {"n": 1}, python=sleeper)  # the next may start
    assert second.dir != run.dir
    os.kill(int((second.dir / "pid").read_text()), signal.SIGKILL)
    assert jobs.Arm("a0", root).wait(second, timeout_s=10, poll_s=0.02) == "failed"


def test_a_job_whose_worker_cannot_start_has_failed(tmp_path):
    arm = jobs.Arm("a1", tmp_path)
    with pytest.raises(OSError):
        arm.start("generate", {"n": 3}, python=str(tmp_path / "no-such-python"))
    run = arm.job("g01")
    assert run.state() == "failed" and jobs.any_active(tmp_path) is None
    assert arm.start("generate", {"n": 3}, python="true").run_id == "g02"


def test_a_job_being_started_has_a_live_process_behind_it(tmp_path, sleeper, monkeypatch):
    """Between a job's spec.json and its worker's pid, the starter's pid stands in. Without it
    the job has no process for a moment, and whoever looks then (result_of, from another
    server's `wait`) takes it for dead and writes it a failed result."""
    import os
    import subprocess

    root = tmp_path / "jobs"
    arm = jobs.Arm("a1", root)
    popen, seen = subprocess.Popen, {}

    def spawn(cmd, **kw):  # the moment the worker is started: its pid is not on disk yet
        run = arm.job("g01")  # the job is on disk already
        seen.update(pid=int((run.dir / "pid").read_text()), alive=run.alive(), state=run.state(),
                    result=jobs.result_of(run), active=jobs.any_active(root).run_id)  # fmt: skip
        return popen(cmd, **kw)

    monkeypatch.setattr(jobs.subprocess, "Popen", spawn)
    run = arm.start("generate", {"n": 1}, python=sleeper)
    assert seen == {"pid": os.getpid(), "alive": True, "state": "running", "result": None,
                    "active": "g01"}  # fmt: skip
    assert not (run.dir / "result.json").exists()  # it was not taken for dead
    pid = int((run.dir / "pid").read_text())  # now the worker's own
    assert pid != os.getpid() and run.alive() and not (run.dir / "pid.tmp").exists()


def test_a_folder_left_without_its_spec_is_not_used_again(tmp_path):
    arm = jobs.Arm("a1", tmp_path)
    assert arm.next_id("g") == "g01"
    _job(arm.dir, "g01", {"kind": "generate"}, {"state": "finished"})
    (arm.dir / "g02").mkdir()  # two starts that ended between the folder and its spec.json
    (arm.dir / "g03").mkdir()
    assert [r.run_id for r in arm.jobs()] == ["g01"]  # no jobs: nothing lists or counts them
    assert (arm.next_id("g"), arm.next_id("t")) == ("g04", "t01")
    # once the next id was the count of jobs + 1, g02, and the start failed on its folder
    assert arm.start("generate", {"n": 1}, python="true").run_id == "g04"
    assert arm.next_id("g") == "g05"  # 2 jobs: g03 and g04 are taken, each for its own reason


def test_a_job_that_still_runs_is_not_removed_or_started_twice(tmp_path, sleeper, improve_run,
                                                              monkeypatch):  # fmt: skip
    """ensure (the scoring steps of improve_run.py and rounds_run.py), called again while its
    job trains. Once it removed the job's folder first; with the folder gone the job no longer
    counted as running, and a second worker was started next to the first."""
    import os
    import signal

    final = jobs.Arm("final", tmp_path / "jobs")
    start, started = jobs.Arm.start, []

    def start_sleeper(self, *a, **kw):  # the real start, with a worker that only sleeps
        run = start(self, *a, **(kw | {"python": sleeper}))
        started.append(run.run_id)
        return run

    monkeypatch.setattr(jobs.Arm, "start", start_sleeper)
    monkeypatch.setattr(jobs.Arm, "wait", lambda self, run, **kw: run.state())  # do not wait
    payload = {"sets": [], "set_ids": [], "data_seed": 1, "train_seed": 0, "eval_splits": ["test"]}
    improve_run.ensure(final, "q4_d1", "train", payload)
    d = final.dir / "q4_d1"
    pid = int((d / "pid").read_text())
    (d / "train.txt").write_text("a.jpg\n")  # what its worker has written so far
    busy = "job final/q4_d1 is still running; one at a time"
    with pytest.raises(SystemExit, match=f"final/q4_d1: not started, and nothing removed: {busy}"):
        improve_run.ensure(final, "q4_d1", "train", payload)
    assert started == ["q4_d1"] and (d / "train.txt").read_text() == "a.jpg\n"
    assert int((d / "pid").read_text()) == pid and final.job("q4_d1").alive()
    # the step's next job waits its turn too, and what an earlier try of it left stays
    _job(final.dir, "q4_d2", {"kind": "train"}, {"state": "failed", "error": "killed"})
    with pytest.raises(SystemExit, match=f"final/q4_d2: not started, and nothing removed: {busy}"):
        improve_run.ensure(final, "q4_d2", "train", payload)
    assert json.loads((final.dir / "q4_d2" / "result.json").read_text())["error"] == "killed"
    assert started == ["q4_d1"]

    os.kill(pid, signal.SIGKILL)  # the training dies, with no result
    os.waitpid(pid, 0)
    improve_run.ensure(final, "q4_d1", "train", payload)  # ended: run again, in an empty folder
    assert started == ["q4_d1", "q4_d1"] and not (d / "train.txt").exists()
    assert int((d / "pid").read_text()) != pid and final.job("q4_d1").alive()


def test_result_file_is_whole_or_absent(tmp_path, monkeypatch):
    """write_json: the result appears in one step, as the rename of a finished temporary file in
    the job's folder. Up to that step a reader finds what was there before, the old result or
    none, and never a part of the new one; a write that fails leaves it so."""
    import os

    from agentic_synth.improve import worker
    from agentic_synth.tune.runner import Run

    d = tmp_path / "a1" / "t01"
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"kind": "train"}))
    path, replace, seen = d / "result.json", os.replace, []

    def watched(src, dst):  # the step itself: what is on disk just before it
        assert Path(dst) == path
        seen.append((json.loads(Path(src).read_text()), Path(src).parent == d, Run(d).result))
        replace(src, dst)

    monkeypatch.setattr(jobs.os, "replace", watched)
    first = {"state": "failed", "error": "x" * 300_000}  # more than one buffer of a file write
    second = {"state": "finished", "dev": {"mean": 55.0}}
    jobs.write_json(path, first)
    jobs.write_json(path, second)
    # each time the temporary file held the whole result and stood next to its target, and the
    # reader still had what was there before: nothing, then the whole first result
    assert seen == [(first, True, None), (second, True, first)] and Run(d).result == second

    write = Path.write_text

    def half(self, data, *a, **kw):  # the disk fills up in the middle of the file
        write(self, data[: len(data) // 2])
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", half)
        with pytest.raises(OSError, match="No space left"):
            jobs.write_json(path, {"state": "failed", "error": "y" * 1000})
    with pytest.raises(TypeError):  # not JSON: nothing is written at all
        jobs.write_json(path, {"state": "finished", "weights": Path("w.pt")})
    assert Run(d).result == second and len(seen) == 2  # the old result, whole; no rename

    monkeypatch.setattr(worker, "run_train", lambda d, spec: {"weights": "w.pt"})
    worker.main(str(d))  # the worker writes its result this way
    assert seen[2][0]["state"] == "finished" and seen[2][1:] == (True, second)
    assert Run(d).result == seen[2][0]
    assert [p.name for p in d.iterdir() if p.name.endswith(".tmp")] == []


def test_two_writers_of_one_result_do_not_share_a_temporary_file(tmp_path, monkeypatch):
    """Two threads of one process write the same result (two `wait` calls that both find a
    worker dead). With one temporary file per process, the second rename found it gone."""
    import os
    import threading

    path, replace = tmp_path / "result.json", os.replace
    both_written = threading.Barrier(2)

    def together(src, dst):  # neither file is renamed before both are written
        both_written.wait(timeout=10)
        replace(src, dst)

    monkeypatch.setattr(jobs.os, "replace", together)
    results = [{"state": "failed", "error": f"writer {k}: " + "x" * 50_000} for k in range(2)]
    errors = []

    def write(res):
        try:
            jobs.write_json(path, res)
        except Exception as e:  # noqa: BLE001 (kept for the assert below)
            errors.append(e)

    threads = [threading.Thread(target=write, args=(r,)) for r in results]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and json.loads(path.read_text()) in results  # one whole result
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]  # and no file left over


def test_a_database_error_does_not_fail_the_training(monkeypatch, capsys):
    from agentic_synth import db
    from agentic_synth.improve import worker

    class Con:
        closed = False

        def close(self):
            self.closed = True

    con = Con()

    def refuse(*a, **kw):
        raise RuntimeError("constraint")

    monkeypatch.setattr(db, "connect", lambda: con)
    monkeypatch.setattr(db, "new_run", refuse)
    worker.log_db({"data_seed": 0, "eval_splits": []}, "improve_a1_t01", "improve_a1", {})
    assert con.closed and "run not logged there" in capsys.readouterr().out


def test_a_model_trained_over_is_not_scored_again(tmp_path, improve_run, monkeypatch):
    import os

    yolo = tmp_path / "yolo"
    w = yolo / "improve_q2_t02" / "weights" / "last.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"the free run's model")
    q2 = tmp_path / "improve" / "q2"
    _job(q2, "t02", {"kind": "train"}, {"state": "finished", "weights": str(w)})
    src = jobs.Arm("q2", tmp_path / "improve").job("t02")
    result = src.dir / "result.json"
    os.utime(w, (1000, 1000))
    os.utime(result, (1010, 1010))  # scored after its training: the job's own model
    assert not jobs.model_overwritten(src)
    os.utime(w, (2000, 2000))  # a later run trained into the same folder
    assert jobs.model_overwritten(src)
    (w.parent.parent / "job.txt").write_text(str(src.dir.resolve()))  # the folder is marked its own
    assert not jobs.model_overwritten(src)
    (w.parent.parent / "job.txt").write_text(str(tmp_path / "rounds" / "q2" / "t02"))
    assert jobs.model_overwritten(src)

    final = jobs.Arm("final", tmp_path / "improve")
    started = []
    monkeypatch.setattr(jobs.Arm, "start", lambda self, *a, **kw: started.append(a))
    payload = {"weights": str(w), "eval_splits": ["test"], "data_seed": 0}
    with pytest.raises(SystemExit, match="q2_d0: not scored.*was trained over") as refusal:
        improve_run.ensure(final, "q2_d0", "analyze", payload, model_of=src)
    assert started == [] and not (final.dir / "q2_d0").exists()
    # called as rounds_run.py calls it: once the text named improve_run.py seed0 <run> here
    # too, which trains the sets of a run in runs/improve, not of this one
    assert "again instead in a job of their own: no step does that for the runs in " in str(
        refusal.value
    )
    with pytest.raises(SystemExit, match=r"again instead \(improve_run.py seed0 q2\), as was"):
        improve_run.ensure(final, "q2_d0", "analyze", payload, model_of=src,
                           again="improve_run.py seed0 q2")  # fmt: skip
    assert started == [] and not (final.dir / "q2_d0").exists()
    _job(final.dir, "q2_d0", {"kind": "analyze"}, {"state": "finished", "test": {"mean": 58.4}})
    improve_run.ensure(final, "q2_d0", "analyze", payload, model_of=src)  # stored: kept, no check
    assert started == []
    assert json.loads((final.dir / "q2_d0" / "result.json").read_text())["test"]["mean"] == 58.4
