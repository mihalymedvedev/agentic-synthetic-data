"""improve/rules.py: the stop rule, the best model on D_val, the submit rule and the verdicts on
a run's rounds, as pure functions of D_val results. The server's and the reports' use of them
on job folders and stored runs is in test_improve.py, test_workflow.py and test_blind_report.py.
"""

import subprocess
import sys

import pytest

from agentic_synth.improve import rules, server, workflow
from agentic_synth.improve.rules import BEST_AP, PATIENCE, STOP_AP, STOP_FA

START = {"mean": 50.0, "fa": 30.0}


def val(ap: float, fa: float) -> dict:
    return {"mean": ap, "fa": fa}


def test_the_constants_are_the_ones_the_runs_had():
    """The numbers are part of the experiments: the task text, the round reports and the
    reports' texts quote them, and every stored run stopped and submitted by them."""
    assert (STOP_AP, STOP_FA, PATIENCE, BEST_AP) == (1.5, 3.0, 2, 1.0)
    assert rules.weak_rounds_to_stop(1) == 1 and rules.weak_rounds_to_stop(2) == PATIENCE


def test_the_module_reads_no_job_and_needs_no_mcp():
    """A report script takes the rules without the server: a fresh interpreter that imports the
    module has neither the MCP library nor the server, and the server's names are these."""
    code = (
        "import sys\n"
        "import agentic_synth.improve.rules\n"
        "assert not [m for m in sys.modules if m == 'mcp' or m.startswith('mcp.')]\n"
        "assert 'agentic_synth.improve.server' not in sys.modules\n"
        "assert 'agentic_synth.improve.jobs' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for name in ("STOP_AP", "STOP_FA", "PATIENCE", "BEST_AP"):  # one definition, read by all
        assert getattr(server, name) is getattr(rules, name)
    assert workflow.pick_round is rules.pick_round and workflow.BEST_AP is BEST_AP


@pytest.mark.parametrize(
    ("gain", "cut", "weak"),
    [
        (0.4, -2.0, True),  # a little more AP, more false alarms
        (STOP_AP, 0.0, False),  # the AP gain is at the limit: not less than it
        (STOP_AP - 0.1, STOP_FA, False),  # the cut is at the limit
        (STOP_AP - 0.1, STOP_FA - 0.5, True),  # both just under
        (-3.0, STOP_FA + 2, False),  # a large cut is enough, whatever the AP
        (0.0, 0.0, True),  # the same model again
    ],
)
def test_stop_rule(gain, cut, weak):
    assert rules.stop_rule(START, val(START["mean"] + gain, START["fa"] - cut)) is weak


def test_compare_is_the_round_against_its_bar():
    v = rules.compare(("t01", val(52.0, 25.0)), val(53.0, 21.0))
    assert (v["prev"], v["prev_val"], v["val"]) == ("t01", val(52.0, 25.0), val(53.0, 21.0))
    assert (v["gain"], v["cut"], v["weak"]) == (1.0, 4.0, False)
    assert rules.compare(("t01", val(52.0, 25.0)), val(53.0, 23.0))["weak"] is True


def test_best_on_val():
    best = rules.best_on_val
    models = [("start0", START), ("t01", val(48.9, 10.0)), ("t02", val(49.0, 29.0))]
    # t01 has the fewest false alarms, but is more than BEST_AP below start0; t02 is just within
    assert best(models, START) == ("t02", val(49.0, 29.0))
    assert best(models[:2], START) == ("start0", START)
    assert best(models[1:2], START) is None  # no model that near start0's AP
    assert best([], START) is None
    # as few false alarms: the higher AP; all equal: the oldest
    tie = [("t01", val(51.0, 20.0)), ("t02", val(53.0, 20.0)), ("t03", val(53.0, 20.0))]
    assert best(tie, START)[0] == "t02"


@pytest.mark.parametrize(
    ("rounds", "pick"),
    [
        ([(50.0, 21.0), (54.7, 19.0), (52.5, 21.0)], 2),  # the fewest D_val false alarms
        ([(47.6, 5.0), (49.2, 24.0), (49.7, 20.0)], 3),  # round 1: more than 1 AP below start0
        ([(49.0, 20.0), (52.7, 20.0)], 2),  # as few false alarms: the higher AP
        ([(52.7, 20.0), (52.7, 20.0)], 1),  # all equal: the earlier round
        ([(49.0, 24.0)], 1),  # 1 point below start0 is still within the rule
        ([(48.99, 5.0), (40.0, 1.0)], None),  # no round within 1 AP: start0 is submitted
        ([], None),
    ],
)
def test_pick_round_is_the_best_of_the_rounds(rounds, pick):
    hist = [{"round": k, "model": f"t{k:02d}", "val": val(*r)} for k, r in enumerate(rounds, 1)]
    got = rules.pick_round(hist, START)
    assert (got and got["round"]) == pick
    assert got is None or got is hist[pick - 1]  # the round's own record, not a copy
    best = rules.best_on_val([(h["model"], h["val"]) for h in hist], START)
    assert (best and best[0]) == (got and got["model"])


def test_the_first_rule_compares_with_the_previous_round_and_ends_at_a_weak_one():
    rounds = [
        ("t01", val(53.0, 22.0)),  # +3 AP on start0
        ("t02", val(51.0, 27.0)),  # worse than t01: weak
        ("t03", val(51.5, 23.5)),  # against t02, not t01: 3.5 points fewer
    ]
    vs = rules.verdicts(rounds, START, 1)
    assert [v["prev"] for v in vs] == ["start0", "t01", "t02"]
    assert [v["weak"] for v in vs] == [False, True, False]
    assert [v["stop"] for v in vs] == [False, True, False]  # one weak round is the end
    assert [v["weak_run"] for v in vs] == [0, 1, 0]
    assert vs[1]["gain"] == -2.0 and vs[1]["cut"] == -5.0 and vs[1]["prev_val"] == rounds[0][1]


def test_stop_rule_v2_compares_with_the_best_model_and_takes_two_weak_rounds_in_a_row():
    rounds = [
        ("t01", val(53.0, 20.0)),
        ("t02", val(52.0, 26.0)),  # worse: weak, and it does not lower the bar
        ("t03", val(53.0, 22.0)),  # against t01, not t02 (4 points fewer than t02): weak
    ]
    vs = rules.verdicts(rounds, START, 2)
    assert [v["prev"] for v in vs] == ["start0", "t01", "t01"]
    assert [v["weak"] for v in vs] == [False, True, True]
    assert [v["weak_run"] for v in vs] == [0, 1, 2]
    assert [v["stop"] for v in vs] == [False, False, True]
    assert [v["best"] for v in vs] == ["t01"] * 3 and [v["submit"] for v in vs] == ["t01"] * 3
    # the same rounds under the first rule: t03 is compared with t02 and is not weak
    assert [v["stop"] for v in rules.verdicts(rounds, START, 1)] == [False, True, False]
    assert rules.verdicts([], START, 2) == []


def test_stop_rule_v2_names_start0_as_the_best_but_submits_a_round():
    """No round beats start0: the bar stays start0's. The model to submit is still the best of
    the rounds' models, and start0 only if none of them is within BEST_AP of its AP."""
    vs = rules.verdicts([("t01", val(50.0, 31.0)), ("t02", val(53.0, 30.5))], START, 2)
    assert [(v["prev"], v["best"], v["submit"]) for v in vs] == [
        ("start0", "start0", "t01"),
        ("start0", "start0", "t02"),
    ]
    assert [v["weak"] for v in vs] == [True, False] and [v["weak_run"] for v in vs] == [1, 0]
    far = rules.verdicts([("t01", val(48.9, 10.0))], START, 2)[0]  # 1.1 AP below start0
    assert (far["weak"], far["best"], far["submit"]) == (False, "start0", "start0")
    # each verdict's submit is what the submit rule picks from the rounds so far
    hist = [{"model": "t01", "val": val(50.0, 31.0)}, {"model": "t02", "val": val(53.0, 30.5)}]
    assert rules.pick_round(hist, START)["model"] == vs[-1]["submit"]
