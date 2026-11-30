"""pseudo_label and judge_images without models: the decisions, the files and the MCP tools."""

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from agentic_synth import db
from agentic_synth.mcp_server import build_server
from agentic_synth.tools import generate as gen
from agentic_synth.tools import judge as jd
from agentic_synth.tools import label as lb

NAMES = ["person", "car", "fire hydrant", "stop sign", "parking meter"]
PERSON, HYDRANT, STOP, METER = 0, 2, 3, 4
PRIORS = [gen.Prior([0.40, 0.50, 0.50, 0.80], 640, 480)]


def meta(box=(100, 100, 200, 200), mode="layout", cls="fire hydrant"):
    return {"image_id": "x", "class_name": cls, "mode": mode, "box": list(box) if box else None}


def test_layout_label_is_the_detected_box_not_the_request():
    targets = [(0.9, HYDRANT, [110, 105, 205, 215])]
    base = [(0.8, PERSON, [300, 50, 360, 200]), (0.1, PERSON, [0, 0, 10, 10])]
    d = lb.decide(meta(), targets, base, NAMES)
    assert d["kept"] and d["main"] == [110, 105, 205, 215]
    assert 0.7 < d["iou_req"] < 0.9
    assert [b["class_name"] for b in d["boxes"]] == ["fire hydrant", "person"]  # 0.1 is too low


def test_layout_drops_a_misplaced_or_missing_object():
    far = [(0.9, HYDRANT, [400, 300, 450, 380])]
    assert lb.decide(meta(), far, [], NAMES)["reason"] == "not at the requested box"
    other = [(0.9, STOP, [100, 100, 200, 200])]  # right place, wrong class
    assert lb.decide(meta(), other, [], NAMES)["reason"] == "not found"


def test_free_mode_needs_a_confident_box():
    weak = [(0.2, HYDRANT, [10, 10, 50, 90])]
    assert not lb.decide(meta(None, "free"), weak, [], NAMES)["kept"]
    sure = [(0.5, HYDRANT, [10, 10, 50, 90]), (0.4, HYDRANT, [200, 10, 250, 90])]
    d = lb.decide(meta(None, "free"), sure, [], NAMES)
    assert d["kept"] and d["iou_req"] is None and len(d["boxes"]) == 2


def test_another_target_class_on_the_same_object_is_dropped():
    targets = [(0.9, HYDRANT, [100, 100, 200, 200]), (0.6, METER, [102, 98, 200, 205]),
               (0.5, STOP, [300, 20, 360, 80]), (0.2, STOP, [400, 20, 460, 80])]  # fmt: skip
    d = lb.decide(meta(), targets, [], NAMES)
    assert [b["class_name"] for b in d["boxes"]] == ["fire hydrant", "stop sign"]


def test_nested_box_of_the_same_class_is_dropped():
    head, pole = [100, 100, 150, 160], [100, 100, 150, 400]  # meter head, and head with pole
    targets = [(0.55, METER, head), (0.47, METER, pole), (0.5, METER, [300, 100, 350, 160])]
    d = lb.decide(meta(head, cls="parking meter"), targets, [], NAMES)
    assert [b["box"] for b in d["boxes"]] == [head, [300, 100, 350, 160]]


def test_yolo_line_clips_to_the_image():
    assert lb.yolo_line(2, [-10, 0, 50, 100], 100, 200) == "2 0.250000 0.250000 0.500000 0.500000"


class FakeLabeler:
    """Finds the hydrant at the requested box in every image but the last one."""

    def label(self, paths):
        out = {}
        for i, p in enumerate(paths):
            box = json.loads(p.with_suffix(".json").read_text())["box"]
            found = [(0.9, HYDRANT, box)] if i < len(paths) - 1 else []
            out[p] = (found, [(0.7, PERSON, [1, 1, 30, 60])])
        return out


def test_ground_matches_the_closest_instance(tmp_path):
    img = tmp_path / "x.png"
    Image.new("RGB", (400, 300)).save(img)
    d = {
        "image_id": "x",
        "class_name": "parking meter",
        "path": str(img),
        "main": [10, 10, 60, 90],
        "boxes": [
            {"class_name": "parking meter", "box": [10, 10, 60, 90]},
            {"class_name": "parking meter", "box": [200, 10, 250, 90]},
        ],
    }

    class Other(FakeJudge):
        def ground(self, image, label, width, height):
            return [200, 10, 250, 90]  # the second meter

    out = jd.judge_one(Other(), d, tmp_path)
    assert out["iou_ground"] == 1.0 and out["ground_ok"]


class FakeJudge:
    """Every check passes, except "real" on the images in fail_real and the crop check on
    further boxes when fail_boxes is set."""

    def __init__(self, fail_real=(), fail_boxes=False):
        self.fail_real, self.fail_boxes, self.closed = set(fail_real), fail_boxes, False

    def p_yes(self, image, question):
        if question in (jd.TEXT_Q, jd.PLACE_Q.format(c="fire hydrant")):
            return 0.05  # asked the other way round: "no, nothing is wrong"
        if question == jd.REAL_Q and any(f in str(image) for f in self.fail_real):
            return 0.1
        if self.fail_boxes and "_extra" in str(image):
            return 0.1
        return 0.95

    def ground(self, image, label, width, height):
        return json.loads(Path(image).resolve().with_suffix(".json").read_text())["box"]

    def close(self):
        self.closed = True


def gen_folder(tmp_path, n=3):
    reqs = gen.plan_requests("fire hydrant", "layout", n, priors=PRIORS)
    gen.generate_images(reqs, tmp_path / "gen-1", FakeBackendImage())
    return tmp_path / "gen-1", reqs


class FakeBackendImage:
    def generate(self, req):
        return Image.new("RGB", (req.width, req.height), (90, 90, 90))

    def release(self):
        pass


def test_pseudo_label_writes_yolo_labels_and_links(tmp_path):
    folder, reqs = gen_folder(tmp_path)
    con = db.connect(":memory:")
    ds = lb.pseudo_label(folder, FakeLabeler(), NAMES, con, "label-1")
    assert [d["kept"] for d in ds] == [True, True, False]
    first = reqs[0].image_id
    assert (folder / "images" / f"{first}.png").resolve() == (folder / f"{first}.png").resolve()
    lines = (folder / "labels" / f"{first}.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == ["2", "0"]
    assert not (folder / "labels" / f"{reqs[2].image_id}.txt").exists()
    assert gen.label_path(folder / "images" / f"{first}.png") == folder / "labels" / f"{first}.txt"
    q = "SELECT kept, n_target, n_base FROM synth_labels ORDER BY image_id"
    assert con.execute(q).fetchall() == [(True, 1, 1), (True, 1, 1), (False, 0, 0)]


def test_combine_scores_and_names_the_weakest_check():
    good = {
        "p_present": 0.99,
        "p_real": 0.9,
        "p_crop": 0.95,
        "p_place": 0.92,
        "p_extra": 1.0,
        "p_complete": 0.93,
    }
    out = jd.combine(good, True)
    assert out["score"] == pytest.approx(0.99 * 0.9 * 0.95 * 0.92 * 0.93, abs=1e-4)
    assert out["passed"] and out["weakest"] == "p_real"
    bad = jd.combine(good | {"p_place": 0.1}, True)  # 0.07 < THRESHOLD
    assert not bad["passed"] and bad["weakest"] == "p_place"
    off = jd.combine(good, False)  # every answer is fine, but the two boxes disagree
    assert not off["passed"] and off["weakest"] == "ground"


def test_boxes_agree_only_on_overlap():
    head, head_and_pole = [100, 100, 150, 160], [100, 100, 150, 300]
    assert jd.agrees([100, 100, 150, 165], head)
    assert not jd.agrees(head_and_pole, head)  # v2: the pole box is not the head (IoU 0.3)
    assert not jd.agrees([300, 100, 350, 160], head)


def test_judge_images_skips_dropped_images_and_logs(tmp_path):
    folder, reqs = gen_folder(tmp_path)
    lb.pseudo_label(folder, FakeLabeler(), NAMES)
    con = db.connect(":memory:")
    js = jd.judge_images(folder, FakeJudge(fail_real=[reqs[1].image_id]), con, "judge-1")
    assert [j["passed"] for j in js] == [True, False]  # the third image was not labelled
    assert js[1]["weakest"] == "p_real" and js[0]["iou_ground"] > 0.99
    assert (folder / "crops" / f"{reqs[0].image_id}.jpg").exists()
    assert con.execute("SELECT count(*) FROM judge_scores").fetchone() == (2,)


class ExtraBoxLabeler(FakeLabeler):
    """Also finds a second, small "hydrant" in the corner of every image."""

    def label(self, paths):
        return {
            p: (t + [(0.5, HYDRANT, [5, 5, 25, 25])], b) if t else (t, b)
            for p, (t, b) in super().label(paths).items()
        }


def test_judge_removes_further_boxes_that_fail_the_crop_check(tmp_path):
    folder, reqs = gen_folder(tmp_path)
    lb.pseudo_label(folder, ExtraBoxLabeler(), NAMES)
    first = reqs[0].image_id
    assert len((folder / "labels" / f"{first}.txt").read_text().splitlines()) == 3
    js = jd.judge_images(folder, FakeJudge(fail_boxes=True))
    assert [j["n_dropped"] for j in js] == [1, 1] and all(j["passed"] for j in js)
    lines = (folder / "labels" / f"{first}.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == ["2", "0"]  # the main hydrant and the person
    d = json.loads((folder / "labels.json").read_text())[0]
    assert len(d["boxes"]) == 2 and d["dropped"][0]["box"] == [5, 5, 25, 25]
    # the boxes the VLM accepts stay
    folder2, _ = gen_folder(tmp_path / "b")
    lb.pseudo_label(folder2, ExtraBoxLabeler(), NAMES)
    assert [j["n_dropped"] for j in jd.judge_images(folder2, FakeJudge())] == [0, 0]


def test_mcp_label_and_judge_after_generate(tmp_path):
    judge = FakeJudge()
    server = build_server(
        backend_factory=FakeBackendImage,
        out_root=tmp_path,
        db_path=tmp_path / "t.duckdb",
        priors={"fire hydrant": PRIORS},
        labeler_factory=FakeLabeler,
        judge_factory=lambda: judge,
        names=NAMES,
    )
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"generate_images", "pseudo_label", "judge_images"} <= names
    gen_res = asyncio.run(
        server.call_tool(
            "generate_images", {"class_name": "fire hydrant", "mode": "layout", "n": 3}
        )
    ).structured_content
    run_id = gen_res["run_id"]
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("judge_images", {"run_id": run_id}))  # not labelled yet
    lab = asyncio.run(server.call_tool("pseudo_label", {"run_id": run_id})).structured_content
    assert lab["n_kept"] == 2 and lab["reasons"] == {"ok": 2, "not found": 1}
    assert lab["images"][0]["n_other_boxes"] == 1
    res = asyncio.run(server.call_tool("judge_images", {"run_id": run_id})).structured_content
    assert res["n_judged"] == 2 and res["n_passed"] == 2 and judge.closed
    for bad in ("nope", "../etc"):
        with pytest.raises(ToolError):
            asyncio.run(server.call_tool("pseudo_label", {"run_id": bad}))


def test_prefer_inner_keeps_the_meter_head():
    head, whole = (0.33, 12, [100, 100, 140, 180]), (0.40, 12, [98, 98, 142, 300])
    out = lb.prefer_inner([whole, head], {12})
    assert out == [(0.40, 12, head[2])]  # the head stays, with the better score of the pair
    # a small part (a display window) or a much less sure inner box does not replace the outer
    window = (0.35, 12, [110, 110, 120, 120])
    assert lb.prefer_inner([whole, window], {12}) == [whole, window]
    unsure = (0.15, 12, head[2])
    assert lb.prefer_inner([whole, unsure], {12}) == [whole, unsure]
    # other classes are left alone
    assert lb.prefer_inner([(0.4, 11, whole[2]), (0.33, 11, head[2])], {12}) == [
        (0.4, 11, whole[2]),
        (0.33, 11, head[2]),
    ]


def test_small_requests_match_by_centre_and_size():
    req = [100, 100, 112, 124]  # side 17 px
    drawn = [96, 96, 116, 136]  # 1.7x larger, slightly off: IoU 0.36
    assert lb.at_request(drawn, req) and not lb.at_request([140, 100, 152, 124], req)
    assert not lb.at_request([98, 98, 160, 220], req)  # far too large
    big = [100, 100, 200, 300]  # large requests keep the IoU rule
    assert not lb.at_request([130, 140, 230, 340], big)
    d = lb.decide(meta(req, cls="fire hydrant"), [(0.8, HYDRANT, drawn)], [], NAMES)
    assert d["kept"] and d["main"] == drawn and d["iou_req"] < 0.5
