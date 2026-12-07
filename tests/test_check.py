"""The look-alike check's rules (improve/check.py) on hand-made OWLv2 box scores."""

from pathlib import Path

from PIL import Image

from agentic_synth.improve import check


class Vlm:
    def __init__(self, p: float) -> None:
        self.p, self.calls = p, 0

    def __call__(self) -> float:
        self.calls += 1
        return self.p


def test_v1_best_label_per_box():
    # the group word loses to giant panda on a black-and-white face: dropped
    assert check.v1([(0.2, 0.35, 0.3)], "animal") == check.SEES_V1
    # named, the same box is the animal's
    assert check.v1([(0.2, 0.35, 0.5)], "skunk") is None
    # for a red panda only bear counts; the animal must still win a box
    assert check.v1([(0.1, 0.8, 0.5), (0.05, 0.1, 0.4)], "red panda") is None
    assert check.v1([(0.1, 0.8, 0.5)], "red panda") == check.not_found("red panda")
    assert check.v1([(0.6, 0.2, 0.5)], "red panda") == check.SEES_V1
    assert check.v1([(0.05, 0.05, 0.15)], "raccoon") == check.not_found("raccoon")


def test_v2_asks_the_vlm_only_when_owlv2_flags():
    vlm = Vlm(0.9)
    assert check.v2([(0.1, 0.1, 0.6)], "raccoon", vlm) is None
    assert check.v2([(0.5, 0.2, 0.6)], "raccoon", vlm) is None  # bear below the raccoon
    assert vlm.calls == 0
    assert check.v2([(0.92, 0.4, 0.5)], "wolverine", vlm) == check.SEES_V2
    assert vlm.calls == 1


def test_v2_vlm_overrules_owlv2_and_the_animal_is_found_on_any_box():
    no = Vlm(0.03)
    # OWLv2 scores the red panda higher as bear and giant panda; the VLM says no: kept
    assert check.v2([(0.68, 0.65, 0.67)], "red panda", no) is None
    assert no.calls == 1
    # not found: the animal stays under 0.2 on every box
    assert check.v2([(0.68, 0.65, 0.15)], "red panda", no) == check.not_found("red panda")


def test_caption_problem():
    assert check.caption_problem("A Raccoon on a log at night", "raccoon") is None
    assert "group" in check.caption_problem("an animal in a tree", "animal")
    assert "does not name" in check.caption_problem("in a tree", "red panda")
    assert "empty" in check.caption_problem("a raccoon", " ")
    # a bear or panda has a box: named as the animal of an image with none, v2 would keep it
    for animal in ("bear", "Bear", "pandas", "Giant Panda", "polar bears", "grizzly"):
        assert "is a bear or panda" in check.caption_problem(f"A {animal} by a river", animal)
    assert check.v2([(0.9, 0.1, 0.9)], "Bear", lambda: 1.0) is None  # why: the scores are equal
    for animal in ("red panda", "teddy bear", "teddy bears", "koala"):  # look-alikes
        assert check.caption_problem(f"A {animal} on a branch", animal) is None


def test_set_problem_is_the_rule_for_a_set_with_no_box():
    captions = ["A raccoon on a log", "A skunk in grass", "A red panda on a branch"]
    animals = ["raccoon", "skunk", "red panda"]
    assert check.set_problem(captions, animals) is None  # one animal per caption
    assert check.set_problem(captions[:1] * 3, ["raccoon"]) is None  # or one for all
    assert check.set_problem([], ["raccoon"]) == ("scenes", 0, "")  # no caption: no image
    assert check.set_problem(captions, animals[:2]) == ("animals", 0, "")  # 2 for 3 captions
    assert check.set_problem(captions, []) == ("animals", 0, "")
    what, k, why = check.set_problem(captions, ["raccoon"])  # the second caption shows a skunk
    assert (what, k) == ("caption", 1) and why == check.caption_problem(captions[1], "raccoon")
    assert check.set_problem(captions, ["raccoon", "skunk", "panda"])[:2] == ("caption", 2)


def test_animal_of_follows_the_captions():
    from agentic_synth.improve.worker import animal_of

    spec = {"subject": "look-alikes", "scenes": ["a", "b", "c"], "animals": ["fox", "cat", "cow"]}
    assert [animal_of(spec, i) for i in range(5)] == ["fox", "cat", "cow", "fox", "cat"]
    assert animal_of({"subject": "skunk", "scenes": ["x", "y"], "animals": ["skunk"]}, 1) == "skunk"
    assert animal_of({"subject": "red panda", "scenes": ["x", "y"]}, 3) == "red panda"  # older jobs


# --- check v3: bear and panda sets ---------------------------------------------------------------


def test_v3_refuses_a_bear_or_panda_caption_that_names_another_animal():
    from agentic_synth.improve.check import positive_problem as problem

    for caption, subject in [
        ("A brown bear in a river", "bear"),
        ("A sloth bear on a rock", "bear"),  # a bear whose name has "sloth"
        ("A polar bear with a red toy ball", "bear"),  # a toy next to it, not a toy bear
        ("A giant panda eating bamboo", "panda"),
        ("A panda bear in the snow", "panda"),  # the giant panda's other name
        ("", "bear"),  # templates: no caption
    ]:
        assert problem(caption, subject) is None, caption
    for caption, subject, word in [
        ("A red panda on a branch", "panda", "'red panda'"),
        ("Two red pandas in a tree", "panda", "'red panda'"),
        ("A Red-Panda in the snow", "panda", "'red panda'"),
        ("A teddy bear on a couch", "bear", "'teddy'"),
        ("A bear and a ring-tailed lemur on a log", "bear", "'lemur'"),
        ("A koala bear in a eucalyptus tree", "bear", "'koala'"),
        ("A giant panda sleeping on a rock", "bear", "a giant panda, not a bear"),
        ("A panda bear on the grass", "bear", "a giant panda, not a bear"),
        ("A panda is interacting with a bear.", "panda", "a bear, not a panda"),
    ]:
        why = problem(caption, subject)
        assert why and f"names {word}" in why, (caption, why)
    assert "category" not in str(problem("A cat-like bear", "bear"))  # whole words: "cat" here


def test_v3_keeps_a_bear_or_panda_image_only_if_the_vlm_sees_it(tmp_path, monkeypatch):
    """The worker under check v3 (spec["check"] = 3), with OWLv2, the generator and the VLM
    stood in for: OWLv2 finds the animal in every image, the VLM in two of three."""
    from types import SimpleNamespace

    from agentic_synth.improve import worker
    from agentic_synth.models import owlv2
    from agentic_synth.tools import generate as gen

    class Owl:
        def detect(self, png, query, threshold):
            return [(0.9, (0.0, 0.0, 32.0, 24.0))]

        def close(self):
            pass

    asked = []

    def p_yes(self, image, question=check.VLM_QUESTION):
        asked.append((Path(image).name, question))
        return {"j_000.png": 0.9, "j_001.png": 0.2, "j_002.png": 0.7}[Path(image).name]

    def generate_images(reqs, out, backend):
        out.mkdir(parents=True, exist_ok=True)
        for r in reqs:
            Image.new("RGB", (64, 48)).save(out / f"{r.image_id}.png")
        return [{"gen_s": 1.0} for _ in reqs]

    reqs = [SimpleNamespace(image_id=f"j_{i:03d}", class_name="panda") for i in range(3)]
    monkeypatch.setattr(worker, "requests", lambda spec: reqs)
    monkeypatch.setattr(owlv2, "Owlv2", Owl)
    monkeypatch.setattr(gen, "generate_images", generate_images)
    monkeypatch.setattr(gen, "MfluxBackend", lambda: None)
    monkeypatch.setattr(worker.LazyVlm, "p_yes", p_yes)
    spec = {"subject": "panda", "n": 3, "mode": "free", "scenes": [], "seed": 1, "job_id": "j"}
    bear = worker.run_generate(tmp_path / "bear", spec | {"subject": "bear", "check": 3})
    assert bear["dropped"] == {"the VLM does not see a bear": 1, check.SEES_PANDA: 2}
    not_asked = [x for x in asked if x[1] == check.NOT_QUESTION["bear"]]
    assert not_asked == [(f"j_00{i}.png", check.NOT_QUESTION["bear"]) for i in (0, 2)]
    asked.clear()
    v2 = worker.run_generate(tmp_path / "v2", spec)
    assert (v2["n_kept"], v2["check"], asked) == (3, "v2", [])  # OWLv2 alone
    v3 = worker.run_generate(tmp_path / "v3", spec | {"check": 3})
    assert (v3["n_kept"], v3["check"]) == (2, "v3")
    assert v3["dropped"] == {"the VLM does not see a giant panda": 1}
    assert asked == [(f"j_00{i}.png", check.POSITIVE_QUESTION["panda"]) for i in range(3)]
    assert v3["vlm_p_yes"] == {"j_000.png": 0.9, "j_001.png": 0.2, "j_002.png": 0.7}
    kept = (tmp_path / "v3" / "kept.txt").read_text().split()
    assert [Path(k).name for k in kept] == ["j_000.png", "j_002.png"]
    assert (tmp_path / "v3" / "labels" / "j_000.txt").read_text().startswith("1 ")  # a panda box
    assert not (tmp_path / "v3" / "labels" / "j_001.txt").exists()
