"""generate_images without a GPU: prompts, box placement, planning, the batch loop and MCP."""

import asyncio
import json
import random
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from agentic_synth import db
from agentic_synth.boxes import grid_to_xyxy, iou, xyxy_to_grid
from agentic_synth.mcp_server import TOOLS, Session, build_server
from agentic_synth.tools import generate as gen
from agentic_synth.tools import prompts

PRIORS = [gen.Prior([0.40, 0.50, 0.50, 0.80], 640, 480), gen.Prior([0.1, 0.1, 0.2, 0.3], 480, 640)]


class FakeBackend:
    def __init__(self):
        self.calls, self.releases = [], 0

    def generate(self, req):
        self.calls.append(req)
        return Image.new("RGB", (req.width, req.height), (90, 90, 90))

    def release(self):
        self.releases += 1


@pytest.fixture
def background(tmp_path):
    p = tmp_path / "bg.jpg"
    Image.new("RGB", (640, 427)).save(p)
    return p


def test_tag_object_tags_first_mention_or_appends():
    s = prompts.tag_object("A stop sign at a corner, another stop sign behind.", "stop sign")
    assert s == "A stop sign <obj_1> at a corner, another stop sign behind."
    assert prompts.tag_object("A quiet street.", "parking meter").endswith(
        "A parking meter <obj_1> is in the scene."
    )


def test_layout_prompt_carries_the_grid_box():
    p = prompts.layout_prompt("fire hydrant", [100, 200, 300, 400], random.Random(0))
    (el,) = prompts.elements(p)
    assert el["id"] == "obj_1" and el["bbox"] == [100, 200, 300, 400]
    assert "<obj_1>" in p and "fire hydrant" in el["desc"]


def test_insert_prompt_adds_a_new_element_to_reference_0():
    p = prompts.insert_prompt("parking meter", [500, 100, 900, 200], random.Random(0))
    (el,) = prompts.elements(p)
    assert p.startswith("In <ref_image_0>, add ")
    assert el["from"] is None and el["src_bbox"] is None and el["tgt_bbox"] == [500, 100, 900, 200]


def test_free_prompt_has_no_box_and_uses_scene_when_given():
    assert prompts.elements(prompts.free_prompt("stop sign", random.Random(0))) == []
    assert prompts.free_prompt("stop sign", random.Random(0), "My scene.") == "My scene."


def test_place_box_keeps_area_aspect_and_bounds():
    prior = PRIORS[0]  # 64 x 144 px box in 640 x 480: area 3 %, aspect 0.444
    for s in range(50):
        b = gen.place_box(prior, 640, 480, random.Random(s))
        area = (b[2] - b[0]) * (b[3] - b[1]) / (640 * 480)
        assert 0.03 * 0.8**2 - 1e-9 <= area <= 0.03 * 1.25**2 + 1e-9
        assert (b[2] - b[0]) / (b[3] - b[1]) == pytest.approx(64 / 144)
        assert b[0] >= 0 and b[1] >= 0 and b[2] <= 640 and b[3] <= 480


def test_place_box_enforces_min_area():
    tiny = gen.Prior([0.5, 0.5, 0.51, 0.52], 640, 480)
    b = gen.place_box(tiny, 640, 480, random.Random(0))
    assert (b[2] - b[0]) * (b[3] - b[1]) / (640 * 480) == pytest.approx(gen.MIN_AREA_FRAC)


def test_plan_is_deterministic_and_sizes_fit_flux(background):
    kw = {"priors": PRIORS, "backgrounds": [background]}
    a = gen.plan_requests("fire hydrant", "layout", 5, seed=1, **kw)
    assert a == gen.plan_requests("fire hydrant", "layout", 5, seed=1, **kw)
    assert a != gen.plan_requests("fire hydrant", "layout", 5, seed=2, **kw)
    assert len({r.image_id for r in a}) == len({r.seed for r in a}) == 5
    for r in a:
        assert r.width % 16 == 0 and r.height % 16 == 0
        (el,) = prompts.elements(r.prompt)
        # the grid in the prompt is the requested box, up to grid rounding
        assert iou(grid_to_xyxy(el["bbox"], r.width, r.height), r.box) > 0.9


def test_plan_modes(background):
    kw = {"priors": PRIORS, "backgrounds": [background]}
    (free,) = gen.plan_requests("stop sign", "free", 1, **kw)
    assert free.box is None and free.generator == "z-image-turbo"
    (ins,) = gen.plan_requests("stop sign", "insert", 1, **kw)
    assert ins.background == str(background) and (ins.width, ins.height) == (640, 432)
    assert ins.generator == "flux3-klein"
    assert prompts.elements(ins.prompt)[0]["tgt_bbox"] == xyxy_to_grid(ins.box, 640, 432)
    scenes = gen.plan_requests("stop sign", "layout", 3, scenes=["A stop sign in Oslo."], **kw)
    assert all(r.prompt.startswith("A stop sign <obj_1> in Oslo.") for r in scenes)


def test_plan_rejects_unknown_class_and_mode():
    with pytest.raises(ValueError):
        gen.plan_requests("car", "layout", 1, priors=PRIORS)
    with pytest.raises(ValueError):
        gen.plan_requests("stop sign", "inpaint", 1, priors=PRIORS)


def test_generate_images_one_model_at_a_time_and_resumes(tmp_path, background):
    kw = {"priors": PRIORS, "backgrounds": [background]}
    reqs = gen.plan_requests("fire hydrant", "layout", 2, **kw)
    reqs += gen.plan_requests("fire hydrant", "free", 2, **kw)
    con = db.connect(":memory:")
    fake = FakeBackend()
    rows = gen.generate_images(reqs, tmp_path / "out", fake, con, "run-1")
    assert [r.generator for r in fake.calls] == ["flux3-klein"] * 2 + ["z-image-turbo"] * 2
    assert fake.releases == 2
    for r in rows:
        assert Path(r["path"]).exists()
        assert json.loads(Path(r["path"]).with_suffix(".json").read_text())["prompt"] == r["prompt"]
    n, boxed = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE mode = 'layout' AND req_box != 'null') "
        "FROM gen_images WHERE run_id = 'run-1'"
    ).fetchone()
    assert (n, boxed) == (4, 2)
    again = FakeBackend()
    rows = gen.generate_images(reqs, tmp_path / "out", again, None)
    assert again.calls == [] and all(r["resumed"] for r in rows)


def test_contact_sheet(tmp_path, background):
    reqs = gen.plan_requests("parking meter", "layout", 3, priors=PRIORS)
    rows = gen.generate_images(reqs, tmp_path, FakeBackend())
    gen.contact_sheet(rows, tmp_path / "sheet.jpg", tile=100, cols=2)
    assert Image.open(tmp_path / "sheet.jpg").size == (200, 200)


def test_label_path_and_read_yolo(tmp_path):
    img = tmp_path / "coco" / "images" / "train2017" / "000001.jpg"
    lbl = gen.label_path(img)
    assert lbl == tmp_path / "coco" / "labels" / "train2017" / "000001.txt"
    lbl.parent.mkdir(parents=True)
    lbl.write_text("10 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.2 0.2\n")
    (c, b), _ = gen.read_yolo(lbl)
    assert c == 10 and b == pytest.approx([0.4, 0.3, 0.6, 0.7])


def test_mcp_server_lists_and_runs_generate_images(tmp_path, background, pinned_surface):
    fake = FakeBackend()
    server = build_server(
        backend_factory=lambda: fake,
        out_root=tmp_path,
        db_path=tmp_path / "t.duckdb",
        priors={"stop sign": PRIORS},
        backgrounds=[background],
    )
    tools = asyncio.run(server.list_tools())
    assert [t.name for t in tools] == [*TOOLS, "budget_status"]
    pinned_surface(server)  # every description and argument, written out in tool_surface.json
    for t in tools:  # a tool's description is its method's docstring, as it stands
        assert t.description == getattr(Session, t.name).__doc__
    (tool,) = [t for t in tools if t.name == "generate_images"]
    assert {"class_name", "mode", "n", "seed", "scenes"} <= set(tool.input_schema["properties"])
    res = asyncio.run(
        server.call_tool("generate_images", {"class_name": "stop sign", "mode": "insert", "n": 2})
    )
    assert not res.is_error
    out = res.structured_content
    assert out["n_images"] == 2 and len(fake.calls) == 2
    assert all(Path(i["path"]).exists() and len(i["requested_box"]) == 4 for i in out["images"])
    bads = (
        {"n": 0},
        {"n": 1, "mode": "inpaint"},
        {"n": 1, "class_name": "car"},
        {"n": 1, "class_name": "panda"},
        {"n": 1, "size": "tiny"},
    )  # experiment B classes are not agent tools
    for bad in bads:
        args = {"class_name": "stop sign", "mode": "free"} | bad
        with pytest.raises(ToolError):
            asyncio.run(server.call_tool("generate_images", args))


def test_size_sets_the_box_area_or_the_words(background):
    for size, (lo, hi) in gen.SIZES.items():
        reqs = gen.plan_requests("fire hydrant", "layout", 20, 3, priors=PRIORS, size=size)
        areas = [(r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) / (r.width * r.height) for r in reqs]
        assert all(lo * 0.999 <= a <= hi * 1.001 for a in areas), size
    small = gen.plan_requests(
        "fire hydrant", "insert", 5, 0, priors=PRIORS, backgrounds=[background], size="small"
    )
    assert all((r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) < 32**2 for r in small)
    # without a size the prior's area is kept, and never under MIN_AREA_FRAC
    plain = gen.plan_requests("fire hydrant", "layout", 20, 3, priors=PRIORS)
    assert (
        min((r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) / (r.width * r.height) for r in plain)
        >= gen.MIN_AREA_FRAC * 0.999
    )
    (free,) = gen.plan_requests(
        "stop sign", "free", 1, 0, scenes=["A stop sign at dusk."], priors=PRIORS, size="small"
    )
    words = prompts.SIZE_WORDS["small"].format(c="stop sign")
    assert free.prompt == f"A stop sign at dusk. {words}" and free.box is None
    with pytest.raises(ValueError, match="size"):
        gen.plan_requests("stop sign", "layout", 1, priors=PRIORS, size="huge")


# ---- experiment B: bear / panda ----------------------------------------------------------


def test_bear_and_panda_share_settings_and_use_animal_lists():
    assert prompts.SETTINGS["bear"] is prompts.SETTINGS["panda"]
    rng = random.Random(0)
    for cls in ("bear", "panda"):
        _, caption = prompts.template_scene(cls, rng)
        street_only = set(prompts.VIEW) - set(prompts.ANIMAL_VIEW)
        assert not any(v in caption for v in street_only)
        assert "<obj_1>" in prompts.tag_object(caption, cls)


def test_street_prompts_unchanged_by_animal_lists():
    # the street classes draw from the same lists in the same order as before
    _, caption = prompts.template_scene("fire hydrant", random.Random(0))
    assert any(s in caption for s in prompts.SETTINGS["fire hydrant"])
    assert any(v in caption for v in prompts.VIEW)


def test_generic_priors_cover_sizes_and_stay_in_frame():
    pri = gen.generic_priors(400, seed=1)
    areas = [(p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in pri]
    assert min(areas) >= 0.005 and max(areas) <= 0.81
    assert min(areas) < 0.03 and max(areas) > 0.3
    assert all(0 <= p.box[0] < p.box[2] <= 1 and 0 <= p.box[1] < p.box[3] <= 1 for p in pri)
    assert gen.generic_priors(5, seed=1) == gen.generic_priors(5, seed=1)


def test_plan_requests_for_panda_with_generic_priors():
    reqs = gen.plan_requests("panda", "layout", 4, priors=gen.generic_priors(50))
    assert all("giant panda" in r.prompt and r.box for r in reqs)
    assert reqs[0].image_id == "panda_layout_s0_0000"
