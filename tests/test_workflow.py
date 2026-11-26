import json

import pytest

from agentic_synth.improve.workflow import ROUND_IMAGES, parse_plan


def _answer(sets, reason="look-alikes first"):
    return "Here is the plan:\n" + json.dumps({"sets": sets, "reason": reason})


def test_plan_kept_as_generate_images_takes_it():
    plan = parse_plan(_answer([
        {"subject": "Red panda", "n": 10, "mode": "layout",
         "scenes": ["A red panda on a branch", "A red panda in the snow"]},
        {"subject": "bear", "n": 5, "mode": "layout", "animals": ["bear"]},
    ]))  # fmt: skip
    red, bear = plan["sets"]
    assert red == {"subject": "red panda", "n": 10, "mode": "free", "animals": ["red panda"],
                   "scenes": ["A red panda on a branch", "A red panda in the snow"]}  # fmt: skip
    assert bear == {"subject": "bear", "n": 5, "mode": "layout", "scenes": []}
    assert plan["reason"] == "look-alikes first"


def test_plan_over_the_round_budget_is_scaled_down():
    plan = parse_plan(_answer([
        {"subject": "panda", "n": 30},
        {"subject": "raccoon", "n": 30, "scenes": ["A raccoon on a fence"]},
    ]))  # fmt: skip
    ns = [s["n"] for s in plan["sets"]]
    assert sum(ns) == ROUND_IMAGES and min(ns) >= 1


@pytest.mark.parametrize(
    ("sets", "why"),
    [
        ([{"subject": "skunk", "n": 5}], "scenes are required"),
        ([{"subject": "other", "n": 3, "animals": ["red panda"], "scenes": ["A forest"]}],
         "does not name"),
        ([{"subject": "other", "n": 3, "animals": ["skunk", "raccoon"],
           "scenes": ["A skunk", "A raccoon", "A skunk again"]}], "one per caption"),
        ([{"subject": "bear", "n": 0}], "no usable set"),
    ],
)  # fmt: skip
def test_plan_refused_with_the_reason(sets, why):
    with pytest.raises(ValueError, match=why):
        parse_plan(_answer(sets))


def test_answer_without_json_is_refused():
    with pytest.raises(ValueError, match="no JSON"):
        parse_plan("I would generate red pandas.")
