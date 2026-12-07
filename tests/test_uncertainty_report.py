"""scripts/uncertainty_report.py, the intervals next to Experiment B's verdicts, without a model:
its pieces on numbers worked out by hand, the report on stored results that are made up here,
and on the stored results in evidence/ its verdicts against the other reports' and its text
against reports/uncertainty.md."""

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from agentic_synth.config import AgentRun, RunRegistry
from agentic_synth.improve import analysis

REPO = Path(__file__).parents[1]
EVIDENCE = REPO / "evidence" / "runs"
REPORTS = REPO / "reports"
no_evidence = pytest.mark.skipif(not (EVIDENCE / "rounds").is_dir(), reason="no evidence/ folder")


@pytest.fixture(scope="module")
def ur():
    spec = importlib.util.spec_from_file_location(
        "uncertainty_report", REPO / "scripts" / "uncertainty_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def from_evidence(ur, monkeypatch):
    """The script's folders set to evidence/runs, as `make verify` sets them (ASD_RUNS_DIR)."""
    monkeypatch.setattr(ur, "ROOT", EVIDENCE / "rounds")
    monkeypatch.setattr(ur.ir, "RUNS_DIR", EVIDENCE)
    monkeypatch.setattr(ur.ir, "IMPROVE_DIR", EVIDENCE / "improve")
    monkeypatch.setattr(ur.mr, "RUNS", EVIDENCE)
    return ur


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_the_interval_over_a_few_values(ur):
    lo, hi = ur.t_interval([-10.0, -8.0, -12.0])  # mean -10, standard deviation 2
    half = 4.303 * 2 / math.sqrt(3)
    assert (lo, hi) == pytest.approx((-10 - half, -10 + half))
    lo, hi = ur.t_interval([1.0, 2.0, 3.0, 4.0, 5.0])  # five values: 4 degrees of freedom
    assert hi - 3 == pytest.approx(2.776 * math.sqrt(2.5) / math.sqrt(5))
    assert ur.t_interval([4.0, 4.0, 4.0]) == (4.0, 4.0)
    # Student's t at 97.5%, to three decimals, falling towards the normal distribution's 1.960
    assert ur.T975[2] == 4.303 and ur.T975[4] == 2.776
    assert list(ur.T975.values()) == sorted(ur.T975.values(), reverse=True)
    assert min(ur.T975.values()) > ur.Z975 == 1.960
    with pytest.raises(ValueError, match="no t value for 11 values"):
        ur.t_interval([0.0] * 11)


def test_the_interval_from_the_photo_counts(ur):
    # 100 of 400 photos against 200 of 400: sqrt(0.25 x 0.75 / 400 + 0.5 x 0.5 / 400)
    se = ur.count_se([100, 400], [200, 400])
    assert se == pytest.approx(100 * math.sqrt(0.00046875 + 0.000625))
    assert ur.count_se([200, 400], [100, 400]) == pytest.approx(se)  # either way round
    assert ur.count_se([0, 400], [0, 400]) == 0.0
    # three data seeds: the mean difference +/- 1.96 x the mean of the three standard errors
    run, ctrl = [[100, 400], [80, 400], [120, 400]], [[200, 400]] * 3
    ses = [ur.count_se(r, c) for r, c in zip(run, ctrl, strict=True)]
    lo, hi = ur.count_interval([-25.0, -30.0, -20.0], run, ctrl)
    assert (lo, hi) == pytest.approx((-25 - 1.96 * sum(ses) / 3, -25 + 1.96 * sum(ses) / 3))
    # no narrower than if the three seeds' errors were independent
    assert sum(ses) / 3 >= math.sqrt(sum(s * s for s in ses)) / 3


def test_the_false_alarm_clause_with_a_margin(ur):
    cases = [[-1.0, -3.0, 0.5], [-2.5, -4.0, -0.5], [-2.0, -2.0, -9.0], [1.0, -0.5, -0.4]]
    for d_fa in cases:  # with no margin it is the success rule's clause
        assert ur.fa_clause(d_fa) is analysis.success(d_fa, 0.0)
    assert [ur.fa_clause(d) for d in cases] == [True, True, True, False]
    # fewer by more than 2 points: on average, and on at least 2 of the 3 data seeds
    assert [ur.fa_clause(d, 2.0) for d in cases] == [False, True, False, False]
    for d_fa in cases:  # with the margin it is the clause of the rule with a minimum effect
        assert ur.fa_clause(d_fa, 2.0) is analysis.success(d_fa, 0.0, 2.0)
    assert not ur.fa_clause([-2.0, -2.0, -2.0], 2.0)  # by the margin exactly is not by more


def test_numbers_and_names(ur):
    assert (ur.signed(-0.04), ur.signed(0.04), ur.signed(1.25, 2)) == ("0.0", "0.0", "+1.25")
    assert ur.signed(-0.004, 2) == "0.00" and ur.signed(-12.34) == "-12.3"
    assert ur.span((-3.21, 0.0)) == "-3.2 to 0.0"
    assert ur.mean_range([1.0, -2.0, -5.0]) == "-2.0 (-5.0 to +1.0)"
    by_name = {ur.name_of(r): r for r in ur.REG.every}
    assert len(by_name) == len(ur.REG.every) == 36  # every run has a name of its own
    assert by_name["free q1"].mode == "free" and by_name["rounds q1"].mode == "rounds"
    assert by_name["a1"].mode == "free" and "free a1" not in by_name
    assert {ur.group_of(r) for r in ur.REG.every} == set(ur.GROUPS)
    assert ur.group_of(by_name["b6"]) == "workflow mode, blind, stop rule v2"
    assert ur.group_of(by_name["b11"]) == ur.GROUPS[-2]  # check v3, the server's photo tool
    assert ur.group_of(by_name["o1"]) == ur.GROUPS[-1]  # the open loop
    assert ur.group_of(by_name["c1"]) == ur.group_of(by_name["a1"]) == "Opus 5.5 as the agent"


def make_scores(root: Path, arm: str, test: list[tuple[float, int]], of: int = 400) -> None:
    """A run's stored D_test results: (AP, photos with a detection) per data seed."""
    for ds, (ap, fired) in enumerate(test):
        res = {"mean": ap, "fa": 100 * fired / of, "fa_n": [fired, of], "missed": 20.0}
        write(
            root / "rounds" / "final" / f"{arm}_d{ds}" / "result.json",
            {"state": "finished", "test": res},
        )


def test_the_report_on_stored_results(ur, tmp_path, monkeypatch):
    """Five runs that are made up, against a control that fires on 120 of 400 photos (30%) and
    has AP 56 on every data seed. The training-seed noise is set to 2.0 points of false alarms
    and 0.6 of AP."""
    root = tmp_path / "runs"
    monkeypatch.setattr(ur, "ROOT", root / "rounds")
    monkeypatch.setattr(ur.ir, "RUNS_DIR", root)
    monkeypatch.setattr(ur.ir, "IMPROVE_DIR", root / "improve")
    noise = {"false alarms at 0.25": (2.0, 4.1, 8), "AP": (0.6, 1.6, 6)}
    monkeypatch.setattr(
        ur, "seed_noise", lambda m: dict(zip(("mean", "max", "pairs"), noise[m], strict=True))
    )
    runs = (
        AgentRun("w1", "workflow", "qwen", 2, 900),
        AgentRun("w2", "workflow", "qwen", 2, 700),
        AgentRun("w3", "workflow", "qwen", 2, 1100),  # not scored: in no table
    )
    blind = (
        AgentRun("b1", "workflow", "qwen", 2, 1300, blind=True),
        AgentRun("b2", "workflow", "qwen", 2, 1400, blind=True),
        AgentRun("b6", "workflow", "qwen", 2, 1800, blind=True, stop=2),  # alone in its group
    )
    monkeypatch.setattr(ur, "REG", RunRegistry(start_set=396, by_hand=136, runs=runs, blind=blind))
    monkeypatch.setattr(ur.ir, "REG", ur.REG)  # no seed0: data seed 0 is the run's own model
    counts = {f"{t}_as_{p}": 0 for t in ("bear", "panda") for p in ("bear", "panda", "missed")}
    counts |= {"bear_as_bear": 8, "panda_as_missed": 2, "neg_images": 400}

    def bears(name: str, fired: int) -> None:
        write(
            root / "bears" / f"bears_{name}.json",
            {
                "test": {"bear": 0.56, "panda": 0.56},
                "test_confusion": counts | {"neg_images_with_detection": fired},
            },
        )

    for arm, fired in (("real50_pos", 120), ("real50_neg", 80)):
        # at training seeds 0 and 1 on every data seed; the hand-chosen set's row is at
        # training seed 1 on data seed 0
        for ds in range(3):
            bears(f"{arm}_s{ds}", fired)
            bears(f"{arm}_s{ds}_t1", fired)
    for ds in range(3):  # the control at training seed 2 fires on 150: its mean is 32.5%
        bears(f"real50_pos_s{ds}_t2", 150)
    make_scores(root, "w1", [(56.5, 80), (56.5, 88), (56.5, 72)])  # -10, -8, -12 points
    make_scores(root, "w2", [(55.5, 116), (55.5, 108), (55.5, 122)])  # -1, -3, +0.5
    make_scores(root, "b1", [(54.7, 80)] * 3)  # 10 points fewer, but 1.3 AP below the control
    make_scores(root, "b2", [(57.0, 124), (56.0, 128), (55.0, 100)])  # +1, +2, -5
    make_scores(root, "b6", [(56.0, 60), (57.0, 60), (58.0, 60)])
    make_scores(root, "w3", [(56.0, 60), (57.0, 60)])  # two data seeds only

    lines = ur.report()
    text = "\n".join(lines)
    assert all(ord(ch) < 128 for ch in text)  # plain ASCII: no dash but the hyphen
    assert "D_test's 400 photos without a bear or panda" in text
    assert "**With a margin of 2.0 points.**" in text and "over 8 pairs of models" in text
    named, blind1 = "workflow mode, kinds named, stop rule v1", "workflow mode, blind, stop rule v1"
    # w1: -10 +/- 4.303 x 2 / sqrt(3) over the seeds; +/- 1.96 x 3.04 from the counts
    assert (
        f"| w1 | {named} | -10.0 (-12.0 to -8.0) | 3 of 3 | -15.0 to -5.0 | -16.0 to -4.0 | "
        "+0.50 | +0.5 to +0.5 | met | yes | +1.50 |" in lines
    )
    # w2 meets the rule, but not by more than the noise: of false alarms, or of AP
    assert (
        f"| w2 | {named} | -1.2 (-3.0 to +0.5) | 2 of 3 | -5.5 to +3.2 | -7.5 to +5.1 | "
        "-0.50 | -0.5 to -0.5 | met | no | +0.50 (within the noise) |" in lines
    )
    # b1 fails on AP alone, by less than the AP noise
    assert (
        f"| b1 | {blind1} | -10.0 (-10.0 to -10.0) | 3 of 3 | -10.0 to -10.0 | -16.0 to -4.0 | "
        "-1.30 | -1.3 to -1.3 | not met | yes | -0.30 (within the noise) |" in lines
    )
    assert (
        f"| b2 | {blind1} | -0.7 (-5.0 to +2.0) | 1 of 3 | -10.1 to +8.7 | -7.0 to +5.7 | "
        "0.00 | -2.5 to +2.5 | not met | no | +1.00 |" in lines
    )
    assert not any(x.startswith("| w3 |") for x in lines)
    assert "- 3 of the 5 runs met the success rule. 2 of them still pass" in text  # not w2
    assert (
        "- 2 runs did not meet the rule. 1 of them passed the false-alarm clause and failed on "
        "AP; 1 of the 2 pass that clause with the margin too." in lines
    )
    assert (
        "- The false-alarm interval over the data seeds lies below zero for 3 of the 5 runs, "
        "and the interval from the photo counts for 3. Both do for 3." in lines
    )
    assert (
        "- Met the rule with an AP within the training-seed noise of the limit: w2. Did not "
        "meet it, with an AP that close below the limit: b1." in lines
    )
    # the look-alikes chosen by hand: compared like a run, with no verdict
    assert (
        "| look-alikes chosen by hand, no agent | - | -10.0 (-10.0 to -10.0) | 3 of 3 | "
        "-10.0 to -10.0 | -16.0 to -4.0 | 0.00 | 0.0 to 0.0 | - | yes | +1.00 |" in lines
    )
    assert not any("image sets at training seed 0 |" in x for x in lines)  # none stored here
    # the groups, by their runs' means: w1 and w2 at -10 and -1.17, t with 1 degree of freedom
    half = 12.706 * (10 - 7 / 6) / 2  # their standard deviation / sqrt(2) is half their distance
    mid = -(10 + 7 / 6) / 2
    assert (
        f"| {named} | w1, w2 | 2 of 2 | 1 of 2 | -5.6 (-10.0 to -1.2) | "
        f"{mid - half:+.1f} to {mid + half:+.1f} | 0.0 (-0.5 to +0.5) | -6.4 to +6.4 |" in lines
    )
    assert any(x.startswith(f"| {blind1} | b1, b2 | 0 of 2 | 1 of 2 | -5.3 (") for x in lines)
    assert not any(x.startswith("| workflow mode, blind, stop rule v2 |") for x in lines)  # one run
    # against the mean of the control's three models on each data seed: 32.5% and AP 56
    part = lines[lines.index("## Against the control's mean over its training seeds") :]
    for ds in range(3):
        assert f"| {ds} | 30.0%, 30.0%, 37.5% | 32.5% | 56.0, 56.0, 56.0 | 56.0 |" in part
    assert (
        "Over the 9 models the control's false alarms are 32.5% on average (30.0 to 37.5%). "
        "Within a data seed the training seeds differ by a standard deviation of 4.3 points "
        "(pooled over the data seeds), so the mean of 3 models has a standard error of about "
        "2.5 points, and one model of about 4.3." in part
    )
    # w1 at -12.5 and w2 at -3.7 against the mean; b2 at -1.5, -0.5 and -7.5
    # with the minimum effect: w2 at -3.5, -5.5 and -2.0 still meets it, b2 not (one seed)
    named_row = (
        f"| {named} | w1, w2 | 2 of 2 | 2 of 2 | 2 of 2 | -8.1 (-12.5 to -3.7) | "
        "0.0 (-0.5 to +0.5) |"
    )
    assert named_row in part
    blind_row = f"| {blind1} | b1, b2 | 0 of 2 | 1 of 2 | 0 of 2 | -7.8 (-12.5 to -3.2) |"
    assert any(x.startswith(blind_row) for x in part)
    assert (
        "- 4 of the 5 runs meet the rule against the control's mean, 3 against its one model."
        in part
    )
    assert (
        "- The verdict changes for: b2, met (-3.2 points of false alarms, fewer on 3 of 3 data "
        "seeds; AP 0.00) against the mean, not met (-0.7 points of false alarms, fewer on 1 of "
        "3 data seeds; AP 0.00) against the control's model." in part
    )
    assert any(
        x.startswith("- **The rule with a minimum effect,** fixed on 2026-12-02")
        and x.endswith("3 of the 5 runs meet it. Against the mean, the margin turns these "
                       "runs' verdicts: b2.")
        for x in part
    )  # fmt: skip


@no_evidence
def test_the_verdicts_are_the_other_reports(from_evidence):
    """This report gives no verdict of its own: every run's is the one in improve.md, rounds.md
    or blind.md, and so are the two for a1's and a2's sets at training seed 0."""
    ur = from_evidence
    runs, others, _ = ur.rows()
    assert len(runs) == 36 and [x["name"] for x in others][1:] == [
        "a1's image sets at training seed 0",
        "a2's image sets at training seed 0",
    ]
    said = {}
    for report, folder in (("improve.md", "improve"), ("rounds.md", "rounds")):
        text = (REPORTS / report).read_text()
        for arm, verdict in re.findall(
            r"^- \*\*(\w+): (success|no success)\*\* by the rule", text, re.M
        ):
            said[f"{folder}/{arm}"] = verdict == "success"
        for arm, verdict in re.findall(
            r"^- (\w+)'s sets at training seed 0, .*: (success|no success) by the rule", text, re.M
        ):
            said[f"{arm}'s image sets at training seed 0"] = verdict == "success"
    for row in (REPORTS / "blind.md").read_text().splitlines():
        cells = [c.strip() for c in row.split("|")]
        if len(cells) == 16 and re.fullmatch(r"[wbo]\d+", cells[1]):
            said.setdefault(f"rounds/{cells[1]}", cells[11] == "met")
            assert said[f"rounds/{cells[1]}"] == (cells[11] == "met")  # w1 to w4: in both
    assert len(said) == 38
    for x in runs:
        assert x["ok"] is said[x["run"].path] and x["verdict"], x["name"]
    for x in others[1:]:
        assert x["ok"] is said[x["name"]] and x["verdict"]
    assert not others[0]["verdict"]  # the look-alikes chosen by hand: no verdict in the reports
    assert sum(x["ok"] for x in runs) == 27  # b11-b13 too; o1-o3 not


@no_evidence
def test_against_the_control_mean_one_verdict_changes(from_evidence):
    """On the stored results, against the mean of the control's models at training seeds 0, 1
    and 2 on each data seed: 29 runs meet the rule, and the ones that change are b5 and o1."""
    ur = from_evidence
    runs, _, _ = ur.rows()
    models = ur.control_models()
    assert [len(ms) for ms in models.values()] == [3, 3, 3]
    vs = {x["name"]: ur.against_mean(x, models) for x in runs}
    assert [x["name"] for x in runs if vs[x["name"]]["ok"] != x["ok"]] == ["b5", "o1"]
    assert sum(v["ok"] for v in vs.values()) == 29


@no_evidence
def test_the_rule_with_a_minimum_effect_on_the_stored_runs(from_evidence):
    """The rule fixed on 2026-12-02 before the D_test results of b11-b13 and o1-o3 were read:
    the three blind runs with check v3 meet it, the three open-loop runs do not, and of the 30
    runs before them 23 do."""
    ur = from_evidence
    runs, _, _ = ur.rows()
    models = ur.control_models()
    ok = {x["name"]: ur.against_mean(x, models, analysis.MIN_EFFECT)["ok"] for x in runs}
    new = ("b11", "b12", "b13", "o1", "o2", "o3")
    assert [ok[a] for a in new] == [True, True, True, False, False, False]
    assert sum(v for k, v in ok.items() if k not in new) == 23
    # against the mean, the margin turns the verdicts of these runs only
    plain = {x["name"]: ur.against_mean(x, models)["ok"] for x in runs}
    assert sorted(k for k in ok if ok[k] != plain[k]) == ["b5", "o1", "rounds q2"]


@no_evidence
def test_the_margin_is_the_training_seed_noise_of_matched_recall(from_evidence):
    """The margin and the AP noise are the numbers reports/matched_recall.md prints."""
    table = (REPORTS / "matched_recall.md").read_text()
    for metric in ("false alarms at 0.25", "AP"):
        noise = from_evidence.seed_noise(metric)
        row = f"| {metric} | {noise['mean']:.1f} | {noise['max']:.1f} | {noise['pairs']} |"
        assert row in table.splitlines(), row
    assert from_evidence.seed_noise("false alarms at 0.25")["mean"] == 2.0


@no_evidence
def test_the_report_in_reports_is_what_evidence_gives(from_evidence):
    """reports/uncertainty.md is the script's output on evidence/, to the byte, and twice the
    same: nothing in it is drawn at random. `make verify` checks the same through git."""
    text = "\n".join(from_evidence.report())
    assert text == "\n".join(from_evidence.report())
    assert text == (REPORTS / "uncertainty.md").read_text()
    assert all(ord(ch) < 128 for ch in text)
