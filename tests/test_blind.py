"""Blind-discovery runs (blind = true in configs/runs.toml): the asd-improve server gives such
an arm tools that do not say what is in the photos behind the false alarms. No model is read.
The workflow's part, the VLM's names and the naming log, is in tests/test_workflow.py."""

import asyncio
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from agentic_synth.config import run_registry
from agentic_synth.data.bears import NEGATIVES
from agentic_synth.improve import analysis, server
from agentic_synth.improve.server import build_server

SURFACE = Path(__file__).parent / "tool_surface.json"
BLIND_SURFACE = Path(__file__).parent / "tool_surface_blind.json"
KINDS = [n.lower() for n in NEGATIVES]  # D_dev's look-alike kinds, as Open Images names them
# A kind's name as a word of a text, in the plural too; "teddy" also on its own. "bear" and
# "panda" are the detector's classes: they are in every text, and are no kind's name alone.
KIND = re.compile(r"\b(" + "|".join([*KINDS, "teddy"]) + r")s?\b", re.IGNORECASE)


def test_the_kinds_are_what_the_check_looks_for():
    assert KINDS == ["teddy bear", "red panda", "raccoon", "skunk", "cattle", "dog", "cat"]
    for said in ("red panda 12/17 (71%)", "3. raccoon", "two Dogs", "A cat.", "a teddy"):
        assert KIND.search(said), said
    for said in ("bear, large 11/50", "panda as bear 1", "captions", "a category", "catalogue"):
        assert not KIND.search(said), said


def test_the_blind_runs_have_their_entries_and_fresh_seeds():
    reg = run_registry()
    assert [(r.arm, r.mode, r.model, r.check, r.blind) for r in reg.blind] == [
        *((f"b{k}", "workflow", "qwen", 2, True) for k in range(1, 11)),
        *((f"b{k}", "workflow", "qwen", 3, True) for k in range(11, 14)),
    ]
    # b6 on run with stop rule v2 (tests/test_improve.py), the others with the first rule
    assert [r.stop for r in reg.blind] == [1] * 5 + [2] * 8
    assert reg.blind[5].label == "blind workflow mode, run 6, check v2, stop rule v2"
    # apart from the runs of the first reports' tables, which go through reg.runs
    assert not any(r.blind for r in reg.runs) and not {r.arm for r in reg.runs} & server.BLIND_ARMS
    # the next queue's blind runs, b11-b15, have the blind tools and show_photo (check 3);
    # b14 and b15 were not run
    queued = {r.arm for r in reg.queued if r.blind}
    assert queued == {"b14", "b15"}
    photo = {f"b{k}" for k in range(11, 16)}
    assert photo == server.PHOTO_ARMS and photo - queued == {"b11", "b12", "b13"}
    assert sorted(server.BLIND_ARMS - photo, key=lambda a: int(a[1:])) == [
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
        "b6",
        "b7",
        "b8",
        "b9",
        "b10",
    ]
    assert sorted(server.STOP2_ARMS & server.BLIND_ARMS - photo, key=lambda a: int(a[1:])) == [
        "b6",
        "b7",
        "b8",
        "b9",
        "b10",
    ]
    b1 = reg.blind[0]
    assert (b1.path, b1.agent, b1.label) == (
        "rounds/b1",
        "workflow",
        "blind workflow mode, run 1, check v2",
    )

    def first(r):  # a run's first generation seed; its sets count on from it
        return r.seed_base + (server.ROUND_SEED_OFFSET if r.folder == "rounds" else 0)

    for b in (*reg.blind, *reg.queued):
        others = [first(r) for r in reg.known if r is not b]
        assert min(abs(first(b) - x) for x in others) >= 100, b.arm


def test_a_blind_entry_the_code_cannot_use_is_refused(tmp_path):
    f = tmp_path / "runs.toml"
    head = "[generated]\nstart_set = 1\nby_hand = 1\n"
    run = '[[run]]\narm = "x1"\nmode = "workflow"\nmodel = "qwen"\ncheck = 2\nseed_base = 5\n'
    f.write_text(head + run + "blind = true\n" + run.replace("x1", "x2"))
    reg = run_registry(f)
    assert [r.arm for r in reg.blind] == ["x1"] and [r.arm for r in reg.runs] == ["x2"]
    assert reg.seed_bases() == {"x1": 5, "x2": 5}
    f.write_text(head + run.replace("workflow", "free") + "blind = true\n")
    with pytest.raises(ValueError, match="run 'x1': blind is true or false, and true only in"):
        run_registry(f)
    f.write_text(head + run + 'blind = "yes"\n')
    with pytest.raises(ValueError, match="run 'x1': blind is true or false"):
        run_registry(f)
    # one arm, one kind of run: the server takes a run's tools from its arm
    f.write_text(head + run + "blind = true\n" + run.replace("workflow", "free"))
    with pytest.raises(ValueError, match="run 'x1' is a blind run and another run"):
        run_registry(f)


def test_a_blind_arm_gets_a_server_of_its_own_and_only_in_rounds(tmp_path):
    with pytest.raises(ValueError, match="b1: a blind run needs a server of its own, with"):
        build_server(root=tmp_path, arms=("b1", "c1"), rounds=5)
    with pytest.raises(ValueError, match="b1, b2: a blind run needs a server of its own, with"):
        build_server(root=tmp_path, arms=("b1", "b2"))
    assert not list(tmp_path.iterdir())


def _job(root, arm, job_id, spec, result, preds=None):
    d = root / arm / job_id
    d.mkdir(parents=True)
    spec = {"arm": arm, "job_id": job_id, "charged": arm != "reference"} | spec
    (d / "spec.json").write_text(json.dumps(spec))
    (d / "result.json").write_text(json.dumps(result))
    if preds is not None:
        (d / "preds_dev.json").write_text(json.dumps(preds))


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A jobs folder with the two start models and, for b1 and c1, a finished image set and
    training. D_dev here: a photo of each kind and one of "other", each a false alarm, a photo
    with nothing detected, and a photo with a panda taken for a bear and a small bear missed.
    The photos' files are numbered, as Open Images' are: no name says what a photo shows."""
    box = [0.1, 0.1, 0.5, 0.5]
    kinds, preds = {}, []
    for k, kind in enumerate([*KINDS, "other", "dog"]):
        img = tmp_path / f"{k:03d}.png"
        Image.new("RGB", (64, 48), (120, 90, 60)).save(img)
        kinds[str(img)] = kind
        dets = [[k % 2, round(0.9 - 0.05 * k, 2), box]] if k < len(KINDS) + 1 else []
        preds.append({"image": str(img), "gt": [], "dets": dets})
    pos = tmp_path / "100.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(pos)
    gt = [[1, [0.0, 0.0, 0.5, 0.5]], [0, [0.6, 0.6, 0.7, 0.7]]]
    preds.append({"image": str(pos), "gt": gt, "dets": [[0, 0.9, [0.0, 0.0, 0.5, 0.5]]]})
    monkeypatch.setattr(analysis, "kinds", lambda split: kinds)
    dev = analysis.summary(preds, kinds) | {"bear": 50.0, "panda": 60.0, "mean": 55.0}
    val = {"mean": 50.0, "fa": 30.0, "fa_n": [60, 200], "missed": 20.0}
    done = {"state": "finished", "weights": "w.pt", "dev": dev, "val": val}
    train = {"kind": "train", "started": 0, "sets": [], "set_ids": [], "train_seed": 0}
    root = tmp_path / "rounds"
    _job(root, "reference", "start0", train, done, preds)
    _job(root, "reference", "start1", train, done | {"dev": dev | {"mean": 57.0}}, preds)
    gen = {"kind": "generate", "subject": "wolf", "n": 5, "mode": "free", "scenes": ["A wolf"]}
    kept = {"n_generated": 5, "n_kept": 4, "dropped": {"OWLv2 does not find the wolf": 1}}
    for arm in ("b1", "c1"):
        _job(root, arm, "g01", gen | {"started": 1, "seed": 1}, kept | {"state": "finished"})
        t01 = train | {"started": 2, "set_ids": ["g01"], "round": 1}
        _job(root, arm, "t01", t01, done | {"val": val | {"mean": 53.0, "fa": 20.0}}, preds)
        (root / f"ready_{arm}").touch()
    return root


def _texts(srv, calls: list[tuple]) -> list[str]:
    """What an agent reads of a server: its instructions, each tool's description and
    arguments, and each call's answer, a refusal's words too."""
    out = [srv.instructions]
    for t in asyncio.run(srv.list_tools()):
        out += [t.name, t.description, json.dumps(t.input_schema)]
    for tool, args in calls:
        try:
            res = asyncio.run(srv.call_tool(tool, args))
            out += [c.text for c in res.content if getattr(c, "type", "") == "text"]
        except Exception as e:  # noqa: BLE001 (a refusal: the agent reads its words)
            out.append(f"refused: {e}")
    return out


# every tool, and every refusal that words a kind or an example of one for the other runs
CALLS = [
    ("status", {}),  # before get_task
    ("get_task", {"arm": "{arm}"}),
    ("evaluate", {"models": ["start0", "start1", "t01"]}),
    ("evaluate", {"models": []}),
    ("evaluate", {"models": ["t09"]}),
    ("show_failures", {"model": "start0"}),
    ("show_failures", {"model": "start0", "what": "false_alarms", "n": 5}),
    ("show_failures", {"model": "start0", "what": "missed"}),
    ("show_failures", {"model": "start0", "what": "missed", "kind": "bear, small"}),
    ("show_failures", {"model": "start0", "what": "confused", "kind": "panda"}),
    ("show_failures", {"model": "start0", "what": "confused", "kind": "bear"}),  # none
    ("show_failures", {"model": "start0", "what": "missed", "kind": "wolf"}),
    ("show_failures", {"model": "start0", "what": "false_alarms", "kind": "wolf"}),
    ("show_failures", {"model": "start0", "what": "all"}),
    ("generate_images", {"subject": "animal", "n": 2, "scenes": ["An animal on a log"]}),
    ("generate_images", {"subject": "wolf", "n": 2}),
    ("generate_images", {"subject": "wolf", "n": 2, "scenes": ["A fox"], "animals": ["wolf"]}),
    ("generate_images", {"subject": "wolf", "n": 2, "scenes": ["A fox"], "animals": ["bear"]}),
    ("generate_images", {"subject": "bear", "n": 99}),
    ("show_images", {"image_set": "t01"}),
    ("train", {"image_sets": ["g09"]}),
    ("train", {"train_seed": 3}),
    ("wait", {"job_id": "g01"}),
    ("wait", {"job_id": "t01"}),
    ("wait", {}),
    ("status", {}),
    ("submit_final", {"model": "t01", "report": "# Report"}),
    ("submit_final", {"model": "t01", "report": "again"}),
]


def _calls(arm: str) -> list[tuple]:
    return [(t, {k: arm if v == "{arm}" else v for k, v in a.items()}) for t, a in CALLS]


def test_no_tool_of_a_blind_run_names_a_kind(root, monkeypatch):
    sheets = []
    sheet = analysis.sheet

    def drawn(items, title, **kw):  # the words drawn into a sheet: its title and captions
        sheets.append([title, *(str(it.get("why", "")) for it in items)])
        return sheet(items, title, **kw)

    monkeypatch.setattr(analysis, "sheet", drawn)
    # the other runs' server, on the same folder and calls: the check finds what it tells them
    open_run = build_server(root=root, python="true", arms=("c1",), rounds=2, gate_wait_s=0)
    told = "\n".join(_texts(open_run, _calls("c1")))
    assert {m.lower() for m in KIND.findall(told)} == {*KINDS}  # each of them
    assert "by what is in them: teddy bear 1/1 (100%), red panda 1/1 (100%), raccoon 1/" in told
    assert "names a group, not an animal; name the animal (e.g. raccoon)" in told
    assert '"raccoon" for "A raccoon on a log"' in told and "Captions: 1. teddy bear; 2. " in told
    assert any(KIND.search(" ".join(s)) for s in sheets)
    sheets.clear()

    blind = build_server(root=root, python="true", arms=("b1",), rounds=2, gate_wait_s=0)
    texts = _texts(blind, _calls("b1"))
    told = "\n".join(texts)
    assert len(texts) == 1 + 3 * len(server.TOOLS) + len(CALLS)
    assert not KIND.search(told), KIND.search(told)
    for words in ("by what", "Open Images says", "shown.jsonl", "blind/", str(root)):
        assert words not in told, words
    # the aggregate numbers are all there, in `evaluate` and in `wait`'s report of a training
    block = (
        "## t01\n- AP: mean 55.0 (bear 50.0, panda 60.0)\n"
        "- false alarms: 88.9% of images without a bear or panda (8/9 (89%))\n"
        "- missed bears and pandas: 50.0% (1/2 (50%)); by class and size: panda, large 0/1 "
        "(0%), bear, small 1/1 (100%)\n- mixed up: panda as bear 1, bear as panda 0\n"
        "- **D_val** (numbers only; decide on these): AP 53.0, false alarms 20.0% "
    )
    assert told.count(block) == 2 and "t01 done.\n\n" + block in told
    assert "**Round 1 on D_val** (start0 → t01): AP 50.0 → 53.0 (+3.0)" in told
    # the false alarms, by number and by what each was detected as; pages for the rest
    assert (
        "start0: 8 false alarms, cases 1-8 shown (page 1 of 1). Captions: 1. detected as bear "
        "0.90; 2. detected as panda 0.85; 3. detected as bear 0.80; "
    ) in told
    assert "start0: 8 false alarms, cases 1-5 shown (page 1 of 2). Captions: 1. detected" in told
    assert (
        "start0: 1 missed (bear, small), cases 1-1 shown (page 1 of 1). Captions: 1. bear" in told
    )
    assert "Captions: 1. panda (large) as bear" in told and "start0: no confused for bear." in told
    # the refusals: a kind is not asked for by name, and no reason gives one as an example
    assert (
        "refused: Error executing tool show_failures: kind narrows missed and confused to a "
        "class or size; false alarms come with no kind in this run"
    ) in told
    assert "kind 'wolf' is none of: bear, large, medium, panda, small" in told
    assert "'animal' names a group, not an animal; name the animal (e.g. heron)" in told
    assert '"heron" for "A heron on a log"' in told
    assert "**What sets off the false alarms is not given.** `evaluate` counts" in told
    # the sheets: a title and numbered captions, and file names, with no kind
    assert sheets[0] == [
        "start0 on D_dev: false alarms",
        *(
            f"{k + 1}. detected as {('bear', 'panda')[k % 2]} {0.9 - 0.05 * k:.2f}"
            for k in range(8)
        ),
    ]
    assert len(sheets) == 5 and not any(KIND.search(" ".join(s)) for s in sheets)
    files = [str(f.relative_to(root)) for f in (root / "b1").rglob("*")]
    assert len(files) > 12 and not any(KIND.search(f.replace("_", " ")) for f in files)
    # the log of the calls, which is what the agent saw: no kind either
    assert not KIND.search((root / "b1" / "calls.jsonl").read_text())


def test_what_a_blind_run_was_shown_is_kept_with_the_kinds(root):
    """<arm>/blind/shown.jsonl: one line per show_failures call, the cases as numbered on the
    sheet, each false alarm with its photo's kind by Open Images. No tool reads it out."""
    blind = build_server(root=root, python="true", arms=("b1",), rounds=2, gate_wait_s=0)
    asyncio.run(blind.call_tool("get_task", {"arm": "b1"}))
    key = root / "b1" / "blind" / "shown.jsonl"
    assert not key.exists()
    for args in (
        {"n": 5},
        {"n": 5, "page": 2},
        {"what": "missed"},
        {"what": "confused", "kind": "bear"},
    ):
        asyncio.run(blind.call_tool("show_failures", {"model": "start0"} | args))
    with pytest.raises(Exception, match="page must be 1-2: start0 has 8 such cases"):
        asyncio.run(blind.call_tool("show_failures", {"model": "start0", "n": 5, "page": 3}))
    rows = [json.loads(x) for x in key.read_text().splitlines()]
    assert [(r["what"], r["page"], r["pages"], r["total"]) for r in rows] == [
        ("false_alarms", 1, 2, 8),
        ("false_alarms", 2, 2, 8),
        ("missed", 1, 1, 1),
        ("confused", 1, 1, 0),
    ]
    order = [*KINDS, "other"]  # the fixture's photos, the most confident detection first
    assert [(c["case"], c["kind"]) for r in rows[:2] for c in r["cases"]] == list(
        enumerate(order, 1)
    )
    first = rows[0]["cases"][0]
    assert first["image"].endswith("000.png") and first["dets"] == [[0, 0.9, [0.1, 0.1, 0.5, 0.5]]]
    assert rows[2]["cases"][0]["why"] == "bear (small)" and "kind" not in rows[2]["cases"][0]
    assert [r["sheet"] for r in rows] == [
        "001_start0_false_alarms.png",
        "002_start0_false_alarms.png",
        "003_start0_missed.png",
        None,
    ]
    assert rows[3]["cases"] == []


def test_the_blind_tool_surface_is_pinned_and_differs_in_two_tools(tmp_path, pinned_surface):
    """A blind run's agent reads these texts: pinned, written out, in a file of their own,
    tests/tool_surface_blind.json. The other runs' surface (tests/tool_surface.json) is not
    touched by it: the blind one differs from it in `evaluate` and `show_failures` alone."""
    blind = build_server(root=tmp_path, arms=("b1",), rounds=5)
    got = pinned_surface(blind, path=BLIND_SURFACE)
    want = json.loads(SURFACE.read_text())["asd-improve"]
    assert got["instructions"] == want["instructions"]
    assert [t["name"] for t in got["tools"]] == list(server.TOOLS)
    changed = [g["name"] for g, w in zip(got["tools"], want["tools"], strict=True) if g != w]
    assert changed == ["evaluate", "show_failures"]
    tools = {t["name"]: t for t in got["tools"]}
    for name in changed:
        assert tools[name]["description"] == getattr(server.BlindSession, name).__doc__
        assert all(x.startswith(" " * 8) for x in tools[name]["description"].split("\n")[1:])
    assert server.BlindSession.get_task.__doc__ == server.Session.get_task.__doc__
    assert list(tools["show_failures"]["input_schema"]["properties"]) == [
        "model",
        "what",
        "kind",
        "n",
        "page",
    ]
    assert not KIND.search(json.dumps(got))


def test_a_blind_plan_mends_label_like_names():
    from agentic_synth.improve import check, workflow

    ans = (
        '{"sets": [{"subject": "animal", "n": 2, "mode": "free", "scenes": '
        '["A red panda on a branch.", "A red panda in the snow."], "animals": ["red_panda"]}]}'
    )
    plan = workflow.parse_plan(ans, check.BLIND_EXAMPLE, mend_names=True)
    assert plan["sets"][0]["animals"] == ["red panda"]


def test_the_photo_tool_of_the_blind_runs_from_b11_names_no_kind(root, monkeypatch):
    """b11-b15 (check 3) get show_photo: one false-alarm photo with the boxes drawn in, and what
    it was detected as. The photo's kind goes to shown.jsonl, for the scorer only. Their bear and
    panda captions are checked too (check v3), and the set's job carries the check."""
    import shutil

    shutil.copytree(root / "b1", root / "b11")
    (root / "ready_b11").touch()
    old = build_server(root=root, python="true", arms=("b1",), rounds=2, gate_wait_s=0)
    new = build_server(root=root, python="true", arms=("b11",), rounds=2, gate_wait_s=0)
    old_tools = {t.name: t for t in asyncio.run(old.list_tools())}
    new_tools = {t.name: t for t in asyncio.run(new.list_tools())}
    assert list(new_tools) == [*server.TOOLS, "show_photo"] and list(old_tools) == list(
        server.TOOLS
    )
    for name in server.TOOLS:  # the other tools are b1's, to the byte
        assert new_tools[name].description == old_tools[name].description, name
    assert new_tools["show_photo"].description == server.BlindSession.show_photo.__doc__
    calls = [
        ("get_task", {"arm": "b11"}),
        *(("show_photo", {"model": "start0", "case": k}) for k in range(1, 10)),
        ("show_photo", {"model": "start0", "case": 0}),
        ("generate_images", {"subject": "bear", "n": 2, "scenes": ["A lemur on a branch"]}),
        ("generate_images", {"subject": "bear", "n": 2, "scenes": ["A giant panda on a rock"]}),
        ("generate_images", {"subject": "panda", "n": 2, "scenes": ["A panda bear eating"]}),
    ]
    texts = _texts(new, calls)
    told = "\n".join(texts)
    assert not KIND.search(told), KIND.search(told)
    assert "start0, false alarm 1 of 8: detected as bear 0.90" in told
    assert "case must be 1-8: start0 has 8 false alarms" in told
    assert "caption 1: the caption names 'lemur', not only a bear" in told
    assert "caption 1: the caption names a giant panda, not a bear" in told
    assert "no other animal; a caption that names another animal is refused" in told  # get_task
    res = asyncio.run(new.call_tool("show_photo", {"model": "start0", "case": 2}))
    images = [c for c in res.content if getattr(c, "type", "") == "image"]
    assert len(images) == 1
    shown = [
        json.loads(x) for x in (root / "b11" / "blind" / "shown.jsonl").read_text().splitlines()
    ]
    photos = [x for x in shown if x["what"] == "photo"]
    assert [x["case"] for x in photos] == [*range(1, 9), 2]
    assert {x["kind"] for x in photos} == {*KINDS, "other"}  # for the scorer, in no answer
    # a panda set's "panda bear" is a giant panda: started, with check 3 on its job
    spec = json.loads(next((root / "b11").glob("g02/spec.json")).read_text())
    assert (spec["subject"], spec["check"], spec["scenes"]) == ("panda", 3, ["A panda bear eating"])


def test_an_open_loop_run_reads_no_kind_and_plans_once(root):
    """o1-o5: OpenSession, BlindSession's tools without show_photo, one round of up to 150
    images, and the task text without the blind run's note."""
    import shutil

    shutil.copytree(root / "b1", root / "o1")
    (root / "ready_o1").touch()
    with pytest.raises(ValueError, match="an open-loop run needs a server of its own, with"):
        build_server(root=root, python="true", arms=("o1",), rounds=5)
    srv = build_server(root=root, python="true", arms=("o1",), rounds=1, round_images=150)
    assert [t.name for t in asyncio.run(srv.list_tools())] == list(server.TOOLS)
    task = "\n".join(_texts(srv, [("get_task", {"arm": "o1"})]))
    assert not KIND.search(task) and "heron" in task
    assert "**This run plans once.** It has one round: generate at most 150 images" in task
    assert "What sets off the false alarms" not in task and "no other animal" not in task
