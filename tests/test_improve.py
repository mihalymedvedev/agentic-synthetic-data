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
