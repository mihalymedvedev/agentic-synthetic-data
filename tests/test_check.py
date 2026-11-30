"""The look-alike check's rules (improve/check.py) on hand-made OWLv2 box scores."""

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
