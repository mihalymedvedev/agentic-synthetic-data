"""train_detector, evaluate and analyze_failures without models: lists, comparisons, slices, MCP."""

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from agentic_synth import db
from agentic_synth.detector.yolo import BASELINE_ROLE
from agentic_synth.mcp_server import build_server
from agentic_synth.tools import failures as fl
from agentic_synth.tools import train as tr

NAMES = ["person", "car", "fire hydrant", "stop sign", "parking meter"]
TRAINED = {"fire hydrant": (0.6, 0.40), "stop sign": (0.7, 0.50), "parking meter": (0.3, 0.20),
           "car": (0.2, 0.10)}  # fmt: skip


@pytest.fixture(autouse=True)
def crops(tmp_path, monkeypatch):
    monkeypatch.setattr(fl, "CROPS", tmp_path / "crops")


@pytest.fixture
def yolo_dir(tmp_path, monkeypatch):
    """A tiny few-shot set: 2 real + 4 replay images, and the D_dev yaml."""
    d = tmp_path / "yolo"
    d.mkdir()
    (d / "ft_n20_s0.txt").write_text("\n".join(f"/coco/{i}.jpg" for i in range(6)) + "\n")
    (d / "manifest.json").write_text(json.dumps({"fewshot": {"ft_n20_s0": {"real_images": 2}}}))
    (d / "dev.yaml").write_text(json.dumps({"train": "x", "val": "/dev.txt", "names": {}}))
    monkeypatch.setattr(tr, "YOLO_DIR", d)
    monkeypatch.setattr(tr, "LISTS", tmp_path / "lists")
    return d


def gen_run(root: Path, name: str = "gen-1", n: int = 4) -> Path:
    """A judged generation run: n kept images, every second one passed; one dropped image."""
    folder = root / name
    (folder / "images").mkdir(parents=True)
    labels, judged = [], []
    for i in range(n + 1):
        p = folder / "images" / f"x{i}.png"
        labels.append({"image_id": f"x{i}", "kept": i < n, "path": str(p)})
        if i < n:
            judged.append({"image_id": f"x{i}", "passed": i % 2 == 0})
    (folder / "labels.json").write_text(json.dumps(labels))
    (folder / "judge.json").write_text(json.dumps(judged))
    (folder / "x0.json").write_text(json.dumps({"image_id": "x0", "prompt": "a hydrant"}))
    return folder


def with_baselines(db_path) -> None:
    con = db.connect(db_path)
    for seed, ap in enumerate([0.30, 0.25, 0.35]):
        name = f"{BASELINE_ROLE}_n20_s{seed}"
        db.insert_det_run(con, "r", name, BASELINE_ROLE, 20, seed, 10, 6, "base.pt", "w.pt", 1.0)
        for cls in ("fire hydrant", "stop sign", "parking meter", "car"):
            db.insert_det_ap(con, "r", name, "dev", cls, ap + 0.1, ap)
    con.close()


def fake_trainer(name, data, epochs, start=None, **kw):
    fake_trainer.calls.append((name, Path(data), epochs, kw))
    return Path("/runs") / name / "last.pt", 120.0


def fake_evaluator(weights, data, tag):
    return dict(TRAINED)


def test_build_list_adds_synthetic_images_at_a_share(yolo_dir):
    synth = [Path(f"/syn/{i}.png") for i in range(10)]
    _, all_of_them = tr.build_list("a", 20, 0, synth, None)
    assert all_of_them["n_synth"] == 10 and all_of_them["synth_share"] == 0.833
    yaml, half = tr.build_list("b", 20, 0, synth, 0.5)  # 0.5 of 2 real images -> 2 synthetic
    assert (half["n_real"], half["n_replay"], half["n_synth"]) == (2, 4, 2)
    lines = Path(json.loads(yaml.read_text())["train"]).read_text().split()
    assert lines[:6] == [f"/coco/{i}.jpg" for i in range(6)] and len(lines) == 8
    assert tr.build_list("c", 20, 0, synth, 0.5)[1] == half  # the same sample for the same seed


def test_build_list_sample_seed_picks_another_sample(yolo_dir):
    synth = [Path(f"/syn/{i}.png") for i in range(10)]

    def picked(name, **kw):
        yaml = tr.build_list(name, 20, 0, synth, 0.5, **kw)[0]
        return Path(json.loads(yaml.read_text())["train"]).read_text().split()[6:]

    default = picked("d")
    assert picked("e", sample_seed=0) == default  # the data seed by default
    assert any(picked(f"s{k}", sample_seed=k) != default for k in range(1, 6))


def test_train_detector_builds_on_base_runs_against_a_reference(tmp_path, yolo_dir):
    db_path = tmp_path / "t.duckdb"
    with_baselines(db_path)
    con = db.connect(db_path)
    db.insert_det_run(con, "r3", "synth_ref", tr.ROLE, 20, 0, 10, 8, "base.pt", "w.pt", 1.0)
    for cls in ("fire hydrant", "stop sign", "parking meter", "car"):
        db.insert_det_ap(con, "r3", "synth_ref", "devx", cls, 0.45, 0.35)
    con.close()
    fake_trainer.calls = []
    pool = gen_run(tmp_path, "pool", n=6)  # 3 passed
    res = tr.train_detector(db_path, [gen_run(tmp_path, "gen-2")], 20, 0, None,
                            trainer=fake_trainer, evaluator=fake_evaluator, split="devx",
                            reference="synth_ref", base_folders=(pool,), train_seed=3)  # fmt: skip
    assert res["n_synth"] == 5 and res["split"] == "devx" and res["baseline_id"] == "synth_ref"
    assert res["classes"][0]["delta"] == pytest.approx(0.05)  # 0.40 - 0.35
    assert fake_trainer.calls[0][3]["seed"] == 3
    con = db.connect(db_path)
    splits = con.execute("SELECT DISTINCT split FROM det_ap WHERE name = ?",
                         [res["model_id"]]).fetchall()  # fmt: skip
    con.close()
    assert splits == [("devx",)]


def test_synth_images_takes_what_passed(tmp_path):
    folder = gen_run(tmp_path)
    assert [p.name for p in tr.synth_images(folder)] == ["x0.png", "x2.png"]
    assert len(tr.synth_images(folder, judged_only=False)) == 4
    (folder / "judge.json").unlink()
    with pytest.raises(ValueError, match="judge_images"):
        tr.synth_images(folder)


def test_train_detector_compares_with_the_baseline(tmp_path, yolo_dir):
    db_path = tmp_path / "t.duckdb"
    with_baselines(db_path)
    fake_trainer.calls = []
    res = tr.train_detector(db_path, [gen_run(tmp_path)], 20, 0, None, trainer=fake_trainer,
                            evaluator=fake_evaluator)  # fmt: skip
    assert res["model_id"].startswith("synth_n20_s0_") and res["n_synth"] == 2
    hydrant = res["classes"][0]
    assert hydrant["class_name"] == "fire hydrant" and hydrant["ap50_95"] == 0.40
    assert hydrant["delta"] == pytest.approx(0.10)  # vs seed 0 (0.30)
    assert hydrant["baseline_seed_spread"] == pytest.approx(0.10)  # 0.35 - 0.25
    assert res["base_classes_map"] == pytest.approx(0.10)
    assert res["baseline_base_classes_map"] == pytest.approx(0.30)
    (name, data, epochs, kw), = fake_trainer.calls  # fmt: skip
    assert kw["optimizer"] == "AdamW" and kw["val"] is False and epochs >= 10
    with pytest.raises(ValueError, match="synth_share"):
        tr.train_detector(db_path, [], 20, 0, 1.0, trainer=fake_trainer)


def test_evaluate_runs_the_evaluator_once(tmp_path):
    db_path = tmp_path / "t.duckdb"
    with_baselines(db_path)
    con = db.connect(db_path)
    db.insert_det_run(con, "r2", "synth_x", tr.ROLE, 20, 0, 10, 8, "base.pt", "w.pt", 1.0)
    con.close()
    calls = []
    res = tr.evaluate(db_path, "synth_x", lambda *a: calls.append(a) or dict(TRAINED))
    assert len(calls) == 1 and res["classes"][2]["ap50_95"] == 0.20
    tr.evaluate(db_path, "synth_x", lambda *a: calls.append(a) or dict(TRAINED))
    assert len(calls) == 1  # already in the database
    with pytest.raises(ValueError, match="unknown model"):
        tr.evaluate(db_path, "base", fake_evaluator)


def dev_set(tmp_path) -> tuple[Path, list[Path]]:
    """Three D_dev images: two hydrants (one small), one hydrant + a car, one without targets."""
    paths = []
    labels = {"a": ["2 0.25 0.25 0.1 0.1", "2 0.7 0.5 0.4 0.6"], "b": ["2 0.5 0.5 0.5 0.5"],
              "c": ["1 0.5 0.5 0.2 0.2"]}  # fmt: skip
    for stem, lines in labels.items():
        img = tmp_path / "images" / f"{stem}.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 100)).save(img)
        lab = tmp_path / "labels" / f"{stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + "\n")
        paths.append(img)
    dev = tmp_path / "dev.txt"
    dev.write_text("\n".join(map(str, paths)) + "\n")
    return dev, paths


class FakePredictor:
    """Finds the large hydrant in a, sees the hydrant in b as a stop sign, false alarm in c."""

    def __init__(self, paths):
        a, b, c = paths
        self.out = {a: [(0.9, 2, [100.0, 20.0, 180.0, 80.0])],
                    b: [(0.8, 3, [50.0, 25.0, 150.0, 75.0])],
                    c: [(0.6, 2, [80.0, 40.0, 120.0, 60.0])]}  # fmt: skip

    def predict(self, paths):
        return {p: self.out.get(p, []) for p in paths}


class FakeVlm:
    def p_yes(self, image, question):
        return 0.9 if "night" in question else 0.1

    def ask(self, image, question, max_tokens=200):
        return "A red mailbox." if question == fl.NAME_Q else "A street at night."


def test_dev_objects_and_analysis(tmp_path):
    dev, paths = dev_set(tmp_path)
    objects = fl.dev_objects(NAMES, dev)
    assert [o["class_name"] for o in objects] == ["fire hydrant"] * 3
    small = objects[0]
    assert small["box"] == [40.0, 20.0, 60.0, 30.0] and small["tags"] == ["small", "crowd"]
    tags = {o["key"]: {"night": 0.9 if o["path"].endswith("b.jpg") else 0.1} for o in objects}
    r = fl.analyze(FakePredictor(paths), "fire hydrant", NAMES, objects, tags, dev)
    assert (r["n_objects"], r["n_found"], r["n_false_alarms"]) == (3, 1, 1)
    assert r["confused_with"] == {"stop sign": 1}
    largest_first = [objects[2]["key"], objects[0]["key"]]
    assert [m["key"] for m in r["missed"]] == largest_first
    assert "night" in r["missed"][0]["tags"]
    assert r["slices"] == []  # no tag reaches MIN_SLICE objects in this tiny set


def test_slices_need_enough_objects(tmp_path, monkeypatch):
    dev, paths = dev_set(tmp_path)
    monkeypatch.setattr(fl, "MIN_SLICE", 2)
    objects = fl.dev_objects(NAMES, dev)
    r = fl.analyze(FakePredictor(paths), "fire hydrant", NAMES, objects, {}, dev)
    crowd = next(s for s in r["slices"] if s["tag"] == "crowd")
    assert crowd["n"] == 2 and crowd["recall"] == 0.5 and crowd["hint"] == fl.HINTS["crowd"]


def test_mcp_train_evaluate_and_analyze(tmp_path, yolo_dir):
    db_path = tmp_path / "t.duckdb"
    with_baselines(db_path)
    gen_run(tmp_path / "gen")
    dev, paths = dev_set(tmp_path / "dev")
    objects = fl.dev_objects(NAMES, dev)
    fake_trainer.calls = []
    server = build_server(
        out_root=tmp_path / "gen", db_path=db_path, names=NAMES, trainer=fake_trainer,
        evaluator=fake_evaluator, predictor_factory=lambda w: FakePredictor(paths),
        describer_factory=FakeVlm, failure_data=lambda: (objects, {}, dev),
    )  # fmt: skip

    def call(tool, args):
        return asyncio.run(server.call_tool(tool, args)).structured_content

    tools = {t.name for t in asyncio.run(server.list_tools())}
    assert {"train_detector", "evaluate", "analyze_failures"} <= tools
    res = call("train_detector", {"gen_run_ids": ["gen-1"]})
    assert res["n_synth"] == 2 and res["classes"][0]["delta"] == pytest.approx(0.10)
    base = call("evaluate", {})
    assert base["model_id"] == f"{BASELINE_ROLE}_n20_s0" and base["classes"][0]["delta"] == 0.0
    rep = call("analyze_failures", {"model_id": res["model_id"], "class_name": "fire hydrant"})
    assert rep["recall"] == 0.333 and rep["false_alarms_on"] == {"a red mailbox": 1}
    assert rep["examples"][0]["description"] == "A street at night."
    con = db.connect(db_path)
    assert con.execute("SELECT tag, n FROM failure_slices").fetchall() == [("all", 3)]
    con.close()
    for tool, args in [("evaluate", {"model_id": "nope"}),
                       ("analyze_failures", {"model_id": "", "class_name": "car"}),
                       ("train_detector", {"gen_run_ids": ["../x"]}),
                       ("train_detector", {"gen_run_ids": []})]:  # fmt: skip
        with pytest.raises(ToolError):
            call(tool, args)


def test_mcp_server_with_a_start_model_and_base_runs(tmp_path, yolo_dir):
    db_path = tmp_path / "t.duckdb"
    with_baselines(db_path)
    con = db.connect(db_path)
    db.insert_det_run(con, "r3", "synth_ref", tr.ROLE, 20, 0, 10, 8, "base.pt", "w.pt", 1.0)
    con.close()
    gen_run(tmp_path / "gen")
    gen_run(tmp_path / "gen", "judge_pool", n=6)
    fake_trainer.calls = []
    server = build_server(out_root=tmp_path / "gen", db_path=db_path, names=NAMES,
                          trainer=fake_trainer, evaluator=fake_evaluator, eval_split="devx",
                          start_model="synth_ref", base_runs=("judge_pool",))  # fmt: skip

    def call(tool, args):
        return asyncio.run(server.call_tool(tool, args)).structured_content

    start = call("evaluate", {"model_id": "baseline"})
    assert start["model_id"] == "synth_ref" and start["split"] == "devx"
    assert start["baseline_id"] == f"{BASELINE_ROLE}_n20_s0"  # evaluated on devx on the way
    res = call("train_detector", {"gen_run_ids": ["gen-1"]})
    assert res["n_synth"] == 5 and res["baseline_id"] == "synth_ref"
    assert res["classes"][0]["delta"] == pytest.approx(0.0)  # the same fake AP as the start
    with pytest.raises(ValueError, match="judge.json"):
        build_server(out_root=tmp_path / "gen", db_path=db_path, base_runs=("missing",))


def test_build_list_takes_another_replay_list_with_the_same_real_count(yolo_dir):
    (yolo_dir / "ft_n20_s0_rp6.txt").write_text("\n".join(f"/coco/{i}.jpg" for i in range(14)))
    synth = [Path(f"/syn/{i}.png") for i in range(4)]
    yaml, counts = tr.build_list("rp", 20, 0, synth, None, ft="ft_n20_s0_rp6")
    lines = Path(json.loads(yaml.read_text())["train"]).read_text().split()
    assert len(lines) == 18 and lines[13] == "/coco/13.jpg"
    assert (counts["n_real"], counts["n_replay"], counts["n_synth"]) == (2, 12, 4)


def test_model_row_finds_other_roles_only_when_asked(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    db.insert_det_run(con, "r1", "baseline_rp6_n20_s0", "baseline_rp", 20, 0, 10, 8, "b", "w", 1)
    with pytest.raises(ValueError):
        tr.model_row(con, "baseline_rp6_n20_s0")  # not a model the agent may use
    assert tr.model_row(con, "baseline_rp6_n20_s0", roles=None)["weights"] == "w"
    con.close()
