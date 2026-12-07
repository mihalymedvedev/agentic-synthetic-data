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
        {
            "image": pos,
            "gt": [[1, [0.0, 0.0, 0.5, 0.5]], [0, [0.6, 0.6, 0.7, 0.7]]],
            "dets": [[0, 0.9, [0.0, 0.0, 0.5, 0.5]]],
        },
    ]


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
    (d / "spec.json").write_text(
        json.dumps(
            {
                "kind": "train",
                "arm": "reference",
                "job_id": job_id,
                "charged": False,
                "started": 0,
                "sets": [],
                "set_ids": [],
                "train_seed": 0,
            }
        )
    )
    res = {"state": "finished", "weights": "w.pt", "dev": dev} | ({"val": val} if val else {})
    (d / "result.json").write_text(json.dumps(res))
    (d / "preds_dev.json").write_text(json.dumps(preds))


def _job(arm_dir, job_id, spec, result, preds=None):
    d = arm_dir / job_id
    d.mkdir(parents=True)
    (d / "spec.json").write_text(
        json.dumps({"arm": arm_dir.name, "job_id": job_id, "charged": True} | spec)
    )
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
    # the sets' sizes, as the runs read them: from the builds' manifests and the run registry
    assert "- 50 real Open Images photos per class (92 images);\n- 200 real Open" in task
    assert "- 396 synthetic bear and panda images" in task
    assert "194 Open Images photos, 90 with 106 bears and\npandas, 104 without." in task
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
        call(
            server,
            "generate_images",
            subject="look-alikes",
            n=2,
            scenes=["A raccoon on a log", "A skunk in grass"],
            animals=["raccoon", "badger"],
        )
    with pytest.raises(Exception, match="one per caption"):
        call(
            server,
            "generate_images",
            subject="red panda",
            n=2,
            scenes=["a red panda", "two red pandas"],
            animals=["red panda"] * 3,
        )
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


def test_a_tool_is_its_method_and_its_description_the_docstring_as_it_stands(
    tmp_path, pinned_surface
):
    """The tool surface is part of the experiment. Python 3.12 keeps a docstring's indentation,
    so a tool's description is its docstring to the byte: the eight spaces before each further
    line are what the runs' agents read, and a tool moved to another depth would change them.
    The descriptions and the arguments are pinned, written out, in tests/tool_surface.json."""
    from agentic_synth.improve import server

    tools = asyncio.run(build_server(root=tmp_path).list_tools())
    assert tuple(t.name for t in tools) == server.TOOLS
    pinned = pinned_surface(build_server(root=tmp_path))  # free mode
    rounds = build_server(root=tmp_path, arms=("c1",), rounds=5)
    assert pinned_surface(rounds) == pinned  # one surface for both modes
    for t in tools:
        assert t.description == getattr(server.Session, t.name).__doc__
        assert all(x.startswith(" " * 8) for x in t.description.split("\n")[1:])
    wait = next(t for t in tools if t.name == "wait")
    assert wait.description == (
        "Wait for a job (default: the running one) to finish, up to max_minutes (at most 15),\n"
        "        then report it: a set's kept and dropped counts, or a model's D_dev results."
    )
    assert list(wait.input_schema["properties"]) == ["job_id", "max_minutes"]


def test_the_server_does_not_start_for_an_arm_without_a_seed_base(tmp_path):
    # once such an arm ran on a default, 900: that is how q3 and w1 came to share their seeds
    with pytest.raises(ValueError, match="no seed base for x9, zz: a run needs its entry"):
        build_server(root=tmp_path, arms=("a1", "x9", "zz"))
    assert not list(tmp_path.iterdir())


def test_relative_root_is_resolved(tmp_path, monkeypatch):
    # A relative --root once doubled the path in every training's data.yaml.
    monkeypatch.chdir(tmp_path)
    a = jobs.Arm("q1", Path("runs/rounds"))
    assert a.root.is_absolute() and a.dir == tmp_path / "runs" / "rounds" / "q1"


def test_qwen_answer_parsing():
    pytest.importorskip("mlx_lm")
    from agentic_synth.improve.qwen_agent import parse_answer

    tools = [
        {
            "type": "function",
            "function": {
                "name": "wait",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string"},
                        "max_minutes": {"type": "integer"},
                    },
                },
            },
        }
    ]
    call = (
        "<tool_call>\n<function=wait>\n<parameter=job_id>\nt01\n</parameter>\n"
        "<parameter=max_minutes>\n15\n</parameter>\n</function>\n</tool_call>"
    )
    thinking, text, calls, closed = parse_answer(
        "I wait for t01.\n</think>\n\nWaiting.\n" + call, tools
    )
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
    server = build_server(
        root=tmp_path, python="true", arms=("c1",), gate_wait_s=0, rounds=2, round_images=5
    )
    (tmp_path / "ready_c1").touch()
    task = text(call(server, "get_task", arm="c1"))
    assert "up to 2 of them" in task and "On D_val" in task and "+1.5 AP" in task
    assert "380 Open Images photos, 180 with 218 bears\nand pandas, 200 without." in task
    with pytest.raises(Exception, match="do not fit into this round: 5 of 5"):
        call(server, "generate_images", subject="bear", n=6)
    with pytest.raises(Exception, match="fixed at 0"):
        call(server, "train", train_seed=1)
    c1 = tmp_path / "c1"
    kept = tmp_path / "kept.txt"
    kept.write_text(preds[2]["image"] + "\n")
    gen = {"kind": "generate", "subject": "bear", "n": 5, "mode": "free", "scenes": []}
    done = {
        "state": "finished",
        "n_generated": 5,
        "n_kept": 1,
        "kept_list": str(kept),
        "dropped": {},
        "dropped_images": [],
    }
    _job(c1, "g01", gen | {"started": 1}, done)
    _job(
        c1,
        "t01",
        {
            "kind": "train",
            "started": 2,
            "set_ids": ["g01"],
            "sets": [str(kept)],
            "train_seed": 0,
            "round": 1,
        },
        {
            "state": "finished",
            "weights": "w.pt",
            "dev": dev,
            "val": val | {"mean": 53.0, "fa": 25.0},
        },
        preds,
    )
    out = text(call(server, "wait", job_id="t01"))
    assert "Round 1 on D_val" in out and "(+3.0)" in out and "not met; 1 rounds are left" in out
    assert "Round 2 of 2: 0 of 5" in text(call(server, "status"))
    _job(c1, "g02", gen | {"started": 3}, done)
    with pytest.raises(Exception, match="1 images do not fit into this round: 0 of 5"):
        call(server, "generate_images", subject="bear", n=1)
    _job(
        c1,
        "t02",
        {
            "kind": "train",
            "started": 4,
            "set_ids": ["g01", "g02"],
            "sets": [str(kept)] * 2,
            "train_seed": 0,
            "round": 2,
        },
        {
            "state": "finished",
            "weights": "w.pt",
            "dev": dev,
            "val": val | {"mean": 53.5, "fa": 24.0},
        },
        preds,
    )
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
    spec = {
        "arm": "q2",
        "job_id": "t02",
        "sets": [],
        "data_seed": 0,
        "train_seed": 0,
        "eval_splits": [],
    }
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


@pytest.mark.parametrize(
    ("d_fa", "d_ap", "ok"),
    [
        ([-11.5, -14.7, -9.6], 0.5, True),  # far below on every data seed
        ([-2.4, 0.9, -0.8], -0.8, False),  # fewer on average, by more than 2 on one seed only
        ([-2.1, -2.1, -2.1], 0.0, True),  # by more than 2 points everywhere
        ([-2.0, -2.0, -9.0], 0.0, False),  # 2.0 itself is not more than the margin
        ([-9.0, -9.0, -9.0], -1.2, False),  # the AP clause is the success rule's
    ],
)
def test_the_rule_with_a_minimum_effect(d_fa, d_ap, ok):
    """Fixed on 2026-12-02 for the runs from b11 and o1 on, against the control's mean."""
    assert analysis.MIN_EFFECT == 2.0
    assert analysis.success(d_fa, d_ap, analysis.MIN_EFFECT) is ok


def test_curve_counts_false_alarms_and_misses_at_every_threshold():
    box, other = [0.1, 0.1, 0.5, 0.5], [0.6, 0.6, 0.9, 0.9]
    gts = [[], [], [[0, box]], [[1, box], [0, other]]]
    dets = [
        [[0, 0.30, box], [1, 0.12, other]],  # a photo without a bear or panda, boxed up to 0.30
        [],  # one that never is
        [[1, 0.60, box]],  # a bear found up to 0.60: as a panda, which is still found
        [[1, 0.90, box], [0, 0.20, [0.0, 0.0, 0.2, 0.2]]],  # of two, one found up to 0.90
    ]
    c = analysis.curve(gts, dets)
    assert [p["t"] for p in c] == analysis.GRID and (c[0]["t"], c[-1]["t"]) == (0.01, 0.95)

    def at(t):
        p = analysis.at_threshold(c, t)
        return p["fa"], round(p["missed"], 1)

    assert at(0.01) == (50.0, 33.3) and at(0.25) == (50.0, 33.3)
    assert at(0.30) == (50.0, 33.3) and at(0.305) == (0.0, 33.3)  # a box counts from its score
    assert at(0.60) == (0.0, 33.3) and at(0.605) == (0.0, 66.7)
    assert at(0.90) == (0.0, 66.7) and at(0.95) == (0.0, 100.0)
    with pytest.raises(StopIteration):  # 0.251 is no threshold of the curve
        analysis.at_threshold(c, 0.251)


def test_equal_recall_is_the_highest_threshold_that_still_finds_as_many():
    points = ((0.1, 40.0, 10.0), (0.2, 30.0, 20.0), (0.3, 20.0, 20.0), (0.4, 10.0, 35.0))
    c = [{"t": t, "fa": fa, "missed": missed} for t, fa, missed in points]
    assert analysis.at_recall(c, 80.0) == c[2]  # 0.2 and 0.3 find 80%: the higher threshold
    assert analysis.at_recall(c, 80.5) == c[0]  # more than 80%: only 0.1 does
    assert analysis.at_recall(c, 65.0) == c[3] and analysis.at_recall(c, 0.0) == c[3]
    assert analysis.at_recall(c, 90.5) is None  # no threshold finds that many


CURVES = Path(__file__).parents[1] / "evidence" / "runs" / "reinfer" / "curves.json"


@pytest.mark.skipif(not CURVES.exists(), reason="no evidence/ folder")
def test_the_readme_s_false_alarms_at_equal_recall_come_out_of_the_stored_curves():
    """The headline numbers, from the curves in evidence/: each model's threshold is moved to
    the highest one at which it finds as many bears and pandas as the control does at 0.25, on
    each data seed. JSON only; no model is read."""
    from agentic_synth.detector.bears_eval import CONF

    stored = json.loads(CURVES.read_text())

    def curve(name):
        rec = stored[name]
        rows = zip(rec["t"], rec["fa"], rec["missed"], strict=True)
        return [{"t": t, "fa": fa, "missed": missed} for t, fa, missed in rows]

    def false_alarms(models):
        fa = []
        for k in range(3):
            control = analysis.at_threshold(curve(f"bears/real50_pos_s{k}"), CONF)
            fa.append(analysis.at_recall(curve(models.format(k=k)), 100 - control["missed"])["fa"])
        return round(sum(fa) / 3)

    assert false_alarms("bears/real50_synth_s{k}") == 32  # the start model
    assert false_alarms("bears/real50_pos_s{k}") == 30  # the control
    assert false_alarms("bears/real50_neg_s{k}") == 20  # the look-alikes chosen by hand
    assert false_alarms("rounds/final/c1_d{k}") == 17  # Opus 5.5 in rounds, run 1: the fewest
    assert false_alarms("rounds/final/q5_d{k}") == 29  # Qwen in rounds, run 5: the most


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


def test_the_task_counts_the_photo_sets_from_their_manifests(tmp_path, preds, monkeypatch):
    """Once the task text had the sets' sizes typed in. A set that is built again with a photo
    less (data/bears.py) would have been described as it no longer is."""
    from agentic_synth.data import bears

    def counts(*n):
        keys = ("images", "negative_images", "bear_boxes", "panda_boxes")
        return dict(zip(keys, n, strict=True))

    d = tmp_path / "yolo_bears"
    d.mkdir()
    sets = {"dev": counts(12, 5, 4, 6), "real_n50_s0": counts(9, 0, 5, 5)}
    sets["neg_s0"] = counts(20, 20, 0, 0)
    (d / "manifest.json").write_text(json.dumps({"sets": sets}))
    (d / "val_manifest.json").write_text(json.dumps({"counts": counts(30, 16, 8, 9)}))
    monkeypatch.setattr(bears, "BEARS_DIR", d)
    assert bears.set_counts("val")["images"] == 30 and bears.set_counts("neg_s0")["images"] == 20
    server, _, _ = _open_server(tmp_path / "jobs", preds, monkeypatch, arm="c1", rounds=2)
    task = text(call(server, "get_task", arm="c1"))
    assert "- 50 real Open Images photos per class (9 images);\n- 20 real Open Images" in task
    assert "split you see: 12 Open Images photos, 7 with 10 bears and\npandas, 5 without." in task
    assert "for deciding: 30 Open Images photos, 14 with 17 bears\nand pandas, 16 without." in task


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


def test_an_id_that_is_no_job_is_refused_by_name(tmp_path, preds, monkeypatch):
    """Once the agent got the bare id back in quotes, "'gen_bear_01'": the text of a KeyError.
    Two stored runs have that answer (free q2's call 12, rounds q1's call 6)."""
    server, _, _ = _open_server(tmp_path, preds, monkeypatch)
    said = "no job {}; status lists your image sets and models"
    for tool, args, job_id in (
        ("show_images", {"image_set": "gen_bear_01", "n": 60, "dropped": True}, "gen_bear_01"),
        ("wait", {"job_id": "q1/g01", "max_minutes": 15.0}, "q1/g01"),
        ("train", {"image_sets": ["g07"]}, "g07"),
    ):
        with pytest.raises(Exception) as e:
            call(server, tool, **args)
        row = _calls(tmp_path)[-1]
        assert said.format(job_id) in str(e.value) and row["result"] == said.format(job_id)
        assert row["error"] is True and "unexpected" not in row  # the tool's own refusal
    with pytest.raises(Exception, match="unknown model 't07'; status lists them"):
        call(server, "evaluate", models=["t07"])
    assert "unexpected" not in _calls(tmp_path)[-1]

    def no_key(*a, **kw):
        return {}["fa_by_kind"]

    monkeypatch.setattr(analysis, "failures", no_key)  # a KeyError that is a bug, not an id
    with pytest.raises(Exception, match="Error executing tool show_failures"):
        call(server, "show_failures", model="start0")
    row = _calls(tmp_path)[-1]
    assert row["unexpected"] is True and row["result"] == "KeyError: 'fa_by_kind'"


def test_each_image_set_gets_the_next_generation_seed(tmp_path, preds, monkeypatch):
    """An arm's image sets get its seed base + 0, 1, 2, ..., in rounds + 1000 (configs/runs.toml):
    every generation job counts, whatever became of it."""
    import time

    from agentic_synth.improve.server import ROUND_SEED_OFFSET, SEED_BASE

    def seeds(root, arm, n, **kw):
        server, _, _ = _open_server(root, preds, monkeypatch, arm=arm, **kw)
        for k in range(n):
            subject = ("bear", "panda", "raccoon")[k % 3]
            scenes = ["A raccoon on a log"] if subject == "raccoon" else None
            out = text(call(server, "generate_images", subject=subject, n=2, scenes=scenes))
            assert f"Started g{k + 1:02d}" in out
            while jobs.Arm(arm, root).job(f"g{k + 1:02d}").alive():  # "true": ended at once
                time.sleep(0.01)
        return [r.spec["seed"] for r in jobs.Arm(arm, root).jobs()]

    assert (SEED_BASE["a1"], SEED_BASE["c1"], ROUND_SEED_OFFSET) == (100, 500, 1000)
    assert seeds(tmp_path / "free", "a1", 4) == [100, 101, 102, 103]
    assert seeds(tmp_path / "rounds", "c1", 3, rounds=2, round_images=30) == [1500, 1501, 1502]
    # q3 and w1 were given the same base: the same seed numbers, set by set
    assert seeds(tmp_path / "q", "q3", 2, rounds=2) == seeds(tmp_path / "w", "w1", 2, rounds=2)


def test_subject_is_normalized_and_a_bear_gets_no_boxless_set(tmp_path, preds, monkeypatch):
    server, _, _ = _open_server(tmp_path, preds, monkeypatch)
    for animals in (["Bear"], ["giant pandas"], ["polar bear"]):
        with pytest.raises(Exception, match="is a bear or panda"):
            call(
                server,
                "generate_images",
                subject="look-alikes",
                n=2,
                scenes=[f"A {animals[0]} in a forest"],
                animals=animals,
            )
    with pytest.raises(Exception, match="subject is empty"):
        call(server, "generate_images", subject="  ", n=2, scenes=["A skunk"], animals=["skunk"])
    # "Bear" once was "another subject": free mode, no box, kept by the check as a look-alike
    assert "Started g01: 2 bear images, layout" in text(
        call(server, "generate_images", subject=" Bear ", n=2, mode="layout")
    )
    spec = jobs.Arm("a1", tmp_path).job("g01").spec
    assert spec["subject"] == "bear" and spec["animals"] == []


def test_budget_counts_what_a_failed_job_made(tmp_path, preds, monkeypatch):
    server, _, _ = _open_server(tmp_path, preds, monkeypatch, budget_images=20, budget_trainings=2)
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
    _job(
        a1,
        "g03",
        gen | {"started": 3},
        {
            "state": "finished",
            "n_generated": 10,
            "n_kept": 9,
            "kept_list": "",
            "dropped": {},
            "dropped_images": [],
        },
    )
    assert arm.images_used() == 15
    with pytest.raises(Exception, match="6 images do not fit: 5 are left"):
        call(server, "generate_images", subject="bear", n=6)
    _job(
        a1,
        "t01",
        {"kind": "train", "started": 4, "set_ids": [], "sets": [], "train_seed": 0},
        {"state": "failed", "error": "out of memory"},
    )
    assert arm.trainings_used() == 0  # a failed training gave no model: not counted
    assert "Budget: 15 of 20 images and 0 of 2 trainings used." in text(call(server, "status"))


def test_wait_without_an_id_reports_a_job_that_ended_since_the_last_call(
    tmp_path, preds, monkeypatch
):
    import time

    server, _, _ = _open_server(tmp_path, preds, monkeypatch, budget_images=20, budget_trainings=2)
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
    done = {
        "state": "finished",
        "n_generated": 4,
        "n_kept": 3,
        "kept_list": "",
        "dropped": {"OWLv2 does not find the bear": 1},
        "dropped_images": [],
    }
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
    server, dev, val = _open_server(
        tmp_path, preds, monkeypatch, arm="c1", rounds=2, round_images=5
    )
    c1 = tmp_path / "c1"
    kept = tmp_path / "kept.txt"
    kept.write_text(preds[2]["image"] + "\n")
    gen = {"kind": "generate", "subject": "bear", "n": 5, "mode": "free", "scenes": []}
    done = {
        "state": "finished",
        "n_generated": 5,
        "n_kept": 1,
        "kept_list": str(kept),
        "dropped": {},
        "dropped_images": [],
    }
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
    _job(
        c1,
        "t02",
        train | {"started": 3, "round": 1},
        {
            "state": "finished",
            "weights": "w.pt",
            "dev": dev,
            "val": val | {"mean": 53.0, "fa": 25.0},
        },
        preds,
    )
    out = text(call(server, "wait", job_id="t02"))
    assert "Round 1 on D_val** (start0 → t02)" in out and "not met; 1 rounds are left" in out
    assert "Round 2 of 2: 0 of 5 images used in it." in text(call(server, "status"))


def test_round_verdict_is_the_stop_rule(tmp_path, preds):
    from agentic_synth.improve.rules import STOP_AP, STOP_FA, stop_rule
    from agentic_synth.improve.server import round_verdict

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
        _job(
            a.dir, f"t{k:02d}", train | {"started": k, "round": 1}, {"state": "finished", "val": v}
        )
        rv = round_verdict(a, a.job(f"t{k:02d}"))
        assert rv["stop"] is stop and rv["prev"] == ("start0" if k == 1 else f"t{k - 1:02d}")
        assert rv["gain"] == pytest.approx(gain) and rv["cut"] == pytest.approx(cut)
        assert stop_rule(val, v) is stop  # the rule itself, as the rounds' report applies it
        val = v
    # a failed training is no round: the next one is compared with the last finished model
    _job(a.dir, "t06", train | {"started": 6, "round": 2}, {"state": "failed", "error": "x"})
    _job(a.dir, "t07", train | {"started": 7, "round": 2}, {"state": "finished", "val": val})
    rv = round_verdict(a, a.job("t07"))
    assert (rv["prev"], rv["round"], rv["stop"]) == ("t05", 2, True)
    assert "weak_run" not in rv  # the first rule's verdict: no key of stop rule v2's


V2_CASES = [  # start0: AP 50.0, false alarms 30.0%
    # each round: (D_val AP, false alarms), then (compared with, weak, weak rounds in a row,
    # stop, best model now, the model to submit if the run ends here)
    [  # one weak round does not end the run; two in a row do
        ((50.5, 29.0), ("start0", True, 1, False, "t01", "t01")),
        ((53.0, 20.0), ("t01", False, 0, False, "t02", "t02")),
        ((53.4, 18.0), ("t02", True, 1, False, "t03", "t03")),  # weak, and still the new best
        ((53.9, 16.0), ("t03", True, 2, True, "t04", "t04")),
    ],
    [  # a round that made it worse does not lower the bar: t03 is compared with t01, not t02
        ((53.0, 20.0), ("start0", False, 0, False, "t01", "t01")),
        ((52.0, 26.0), ("t01", True, 1, False, "t01", "t01")),
        ((53.0, 22.0), ("t01", True, 2, True, "t01", "t01")),  # against t02: 4 points fewer
    ],
    [  # more than 1 AP below start0: not the best, whatever its false alarms. start0 stays
        ((48.9, 10.0), ("start0", False, 0, False, "start0", "start0")),
        ((49.0, 29.0), ("start0", True, 1, False, "t02", "t02")),  # 1 point below: within
        ((50.0, 29.0), ("t02", True, 2, True, "t03", "t03")),  # as few false alarms: the AP
    ],
    [  # no round beats start0: the bar is start0's, and the rounds' best is what is submitted
        ((50.0, 31.0), ("start0", True, 1, False, "start0", "t01")),
        ((53.0, 30.5), ("start0", False, 0, False, "start0", "t02")),  # +3 AP: not weak
        ((50.0, 30.5), ("start0", True, 1, False, "start0", "t02")),  # equal: the higher AP
        ((53.0, 30.5), ("start0", False, 0, False, "start0", "t02")),  # all equal: the older
        ((51.0, 30.0), ("start0", True, 1, False, "t05", "t05")),  # as few as start0, more AP
    ],
]


@pytest.mark.parametrize("case", V2_CASES)
def test_stop_rule_v2_takes_two_weak_rounds_in_a_row_against_the_best_model(
    tmp_path, preds, monkeypatch, case
):
    from agentic_synth.improve import rules, server, workflow
    from agentic_synth.improve.server import round_verdict

    monkeypatch.setattr(server, "STOP2_ARMS", {"c8"})
    start = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    _ref(tmp_path, "start0", preds, {}, start)
    a = jobs.Arm("c8", tmp_path)
    train = {"kind": "train", "set_ids": [], "sets": [], "train_seed": 0}
    hist = []
    for k, ((ap, fa), want) in enumerate(case, 1):
        v = start | {"mean": ap, "fa": fa}
        if k == 2:  # a failed training is no round: not compared with, and no weak round
            failed = {"state": "failed", "error": "x"}
            _job(a.dir, "f01", train | {"started": 1.5, "round": 2}, failed)
        _job(
            a.dir, f"t{k:02d}", train | {"started": k, "round": k}, {"state": "finished", "val": v}
        )
        rv = round_verdict(a, a.job(f"t{k:02d}"))
        got = tuple(rv[key] for key in ("prev", "weak", "weak_run", "stop", "best", "submit"))
        assert got == want, k
        assert rv["round"] == k and rv["val"] == v
        bar = start if rv["prev"] == "start0" else a.job(rv["prev"]).result["val"]
        assert rv["prev_val"] == bar
        assert rv["gain"] == pytest.approx(ap - bar["mean"])
        assert rv["cut"] == pytest.approx(bar["fa"] - fa)
        assert rv["weak"] is rules.stop_rule(bar, v)  # the per-round rule is the first rule's
        # the model the verdict names is the one the workflow's submit rule picks
        hist.append({"round": k, "model": f"t{k:02d}", "val": v})
        pick = workflow.pick_round(hist, start)
        assert rv["submit"] == (pick["model"] if pick else "start0")
    # the same records under the first rule: each round against the one before it
    monkeypatch.setattr(server, "STOP2_ARMS", set())
    rv = round_verdict(a, a.job("t03"))
    assert rv["prev"] == "t02" and "weak" not in rv


def test_the_task_and_the_round_reports_of_an_arm_with_stop_rule_v2(tmp_path, preds, monkeypatch):
    from agentic_synth.improve import server

    monkeypatch.setitem(server.SEED_BASE, "c8", 900)
    srv, dev, val = _open_server(tmp_path, preds, monkeypatch, arm="c1", rounds=3, round_images=5)
    first = text(call(srv, "get_task", arm="c1"))
    rule = (
        "**Stop rule:** if a round adds less than +1.5 AP on D_val and does not cut D_val's "
        "false\nalarms by 3 points or more, it is the last round: submit. Otherwise go on, up "
        "to\n3 rounds.\n\n**Budget:**"
    )
    assert rule in first and "next to the\nprevious round's model.\n\n**D_val**" in first
    assert "weak round" not in first and "What to submit" not in first
    monkeypatch.setattr(server, "STOP2_ARMS", {"c8"})
    srv = build_server(root=tmp_path, python="true", arms=("c8",), gate_wait_s=0, rounds=3,
                       round_images=5)  # fmt: skip
    (tmp_path / "ready_c8").touch()
    task = text(call(srv, "get_task", arm="c8"))
    # the first rule's text with the two passages on the stop rule changed, and nothing else
    assert task == server.stop2_text(first, 3) and task != first
    assert "next to the\nbest model so far on D_val (start0 before round 1).\n\n**D_val**" in task
    assert (
        "**Stop rule:** each round's model is compared on D_val with the best model so far: of\n"
        "start0 and the earlier rounds' models whose AP is at most 1 point below start0's, the "
        "one\nwith the fewest false alarms (of equal ones, the higher AP). A round that adds "
        "less than +1.5 AP\nto it and does not cut its false alarms by 3 points or more is a "
        "weak round. One weak round\ndoes not end the run: after 2 weak rounds in a row, stop "
        "and submit. Otherwise go on, up\nto 3 rounds.\n\n**What to submit:** not the last model "
        "as such: the round's model with the fewest D_val false\nalarms among the rounds' "
        "models whose D_val AP is at most 1 point below start0's (of equal\nones, the higher "
        "AP, then the earlier round), and start0 if no round's model is. The round\nreport "
        "names it when the run ends.\n\n**Budget:** 3 rounds, 5 generated images"
    ) in task
    assert "it is the last round" not in task and "previous round" not in task
    with pytest.raises(RuntimeError, match="the task text has no place for stop rule v2"):
        server.stop2_text(first.replace("**Stop rule:**", "**Stop:**"), 3)
    with pytest.raises(RuntimeError, match="the task text has no place for stop rule v2"):
        server.stop2_text(task, 3)  # the first rule's passages are gone from it

    c8 = tmp_path / "c8"
    train = {"kind": "train", "set_ids": [], "sets": [], "train_seed": 0}

    def report(k, ap, fa):
        res = {"state": "finished", "weights": "w.pt", "dev": dev}
        res["val"] = val | {"mean": ap, "fa": fa}
        _job(c8, f"t{k:02d}", train | {"started": k, "round": k}, res, preds)
        return text(call(srv, "wait", job_id=f"t{k:02d}"))

    out = report(1, 53.0, 25.0)
    assert "**Round 1 on D_val** (start0 → t01): AP 50.0 → 53.0 (+3.0); false alarms" in out
    assert (
        "(-5.0 points).\nThe stop rule is not met; 2 rounds are left. The best model on D_val so "
        "far: t01.\nBudget:"
    ) in out
    out = report(2, 49.5, 27.0)  # worse than t01: weak, and t01 stays the model to beat
    assert "**Round 2 on D_val** (t01 → t02): AP 53.0 → 49.5 (-3.5); false alarms 25.0%" in out
    assert (
        "(+2.0 points).\nA weak round: it added less than +1.5 AP to the best model so far (t01) "
        "and cut its false alarms by less than 3 points. The stop rule is not met: it takes 2 "
        "weak rounds in a row; 1 rounds are left. The best model on D_val so far: t01.\nBudget:"
    ) in out
    assert "The stop rule is met" not in out
    out = report(3, 53.5, 24.0)  # against t02 it cut 3 points; against t01, the best, only 1
    assert "**Round 3 on D_val** (t01 → t03): AP 53.0 → 53.5 (+0.5); false alarms 25.0%" in out
    assert (
        "(-1.0 points).\nThe stop rule is met: weak round 2 in a row (it added less than +1.5 AP "
        "to the best model so far (t01) and cut its false alarms by less than 3 points). Submit "
        "t03: the fewest D_val false alarms among the rounds' models within 1 AP of start0."
        "\nBudget:"
    ) in out
    call(srv, "submit_final", model="t03", report="# r")
    assert json.loads((c8 / "final.json").read_text())["val"]["fa"] == 24.0


def test_the_last_round_of_an_arm_with_stop_rule_v2_names_the_model_to_submit(
    tmp_path, preds, monkeypatch
):
    from agentic_synth.improve import server

    monkeypatch.setitem(server.SEED_BASE, "c8", 900)
    monkeypatch.setattr(server, "STOP2_ARMS", {"c8"})
    srv, dev, val = _open_server(tmp_path, preds, monkeypatch, arm="c8", rounds=2, round_images=5)
    train = {"kind": "train", "set_ids": [], "sets": [], "train_seed": 0}
    for k, (ap, fa) in enumerate([(48.0, 12.0), (48.5, 31.0)], 1):  # both over 1 AP below start0
        res = {"state": "finished", "weights": "w.pt", "dev": dev}
        res["val"] = val | {"mean": ap, "fa": fa}
        _job(tmp_path / "c8", f"t{k:02d}", train | {"started": k, "round": k}, res, preds)
    out = text(call(srv, "wait", job_id="t01"))
    assert (
        "The stop rule is not met; 1 rounds are left. The best model on D_val so far: start0."
        in out
    )
    out = text(call(srv, "wait", job_id="t02"))  # a weak round, the first: the last round ends it
    assert "(start0 → t02)" in out and "The stop rule is met" not in out
    assert (
        "That was the last round. Submit start0: no round's model is within 1 AP of start0 on "
        "D_val.\nBudget:"
    ) in out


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
    assert json.loads((run.dir / "result.json").read_text()) == {
        "state": "failed",
        "error": jobs.DEAD,
    }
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
        seen.update(
            pid=int((run.dir / "pid").read_text()),
            alive=run.alive(),
            state=run.state(),
            result=jobs.result_of(run),
            active=jobs.any_active(root).run_id,
        )
        return popen(cmd, **kw)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    run = arm.start("generate", {"n": 1}, python=sleeper)
    assert seen == {
        "pid": os.getpid(),
        "alive": True,
        "state": "running",
        "result": None,
        "active": "g01",
    }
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


def test_a_job_that_still_runs_is_not_removed_or_started_twice(
    tmp_path, sleeper, improve_run, monkeypatch
):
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

    monkeypatch.setattr(os, "replace", watched)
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

    monkeypatch.setattr(os, "replace", together)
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
        improve_run.ensure(
            final, "q2_d0", "analyze", payload, model_of=src, again="improve_run.py seed0 q2"
        )
    assert started == [] and not (final.dir / "q2_d0").exists()
    _job(final.dir, "q2_d0", {"kind": "analyze"}, {"state": "finished", "test": {"mean": 58.4}})
    improve_run.ensure(final, "q2_d0", "analyze", payload, model_of=src)  # stored: kept, no check
    assert started == []
    assert json.loads((final.dir / "q2_d0" / "result.json").read_text())["test"]["mean"] == 58.4
