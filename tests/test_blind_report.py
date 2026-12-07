"""scripts/blind_report.py, the report on the blind runs and the runs with stop rule v2, without
a model: its pieces on stored results that are made up here, and its stop-rule verdicts against
the ones the runs themselves stored (evidence/)."""

import importlib.util
import json
from pathlib import Path

import pytest

from agentic_synth.config import AgentRun, RunRegistry, run_registry

REPO = Path(__file__).parents[1]
EVIDENCE = REPO / "evidence" / "runs" / "rounds"


@pytest.fixture(scope="module")
def br():
    spec = importlib.util.spec_from_file_location(
        "blind_report", REPO / "scripts" / "blind_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def val(ap: float, fa: float) -> dict:
    return {"mean": ap, "fa": fa}


def test_the_stop_rules_verdicts_round_by_round(br):
    start = val(52.0, 22.0)
    rounds = [
        {"model": "t01", "val": val(54.0, 16.0)},  # +2 AP: not weak
        {"model": "t02", "val": val(54.5, 15.0)},  # +0.5 AP, 1 point fewer: weak, but the best
        {"model": "t03", "val": val(50.0, 10.0)},  # fewer false alarms, but 2 AP below start0
        {"model": "t04", "val": val(55.0, 14.5)},  # against t02, not t03: weak
    ]
    v2 = br.verdicts(rounds, start, 2)
    assert [x["prev"] for x in v2] == ["start0", "t01", "t02", "t02"]
    assert [x["weak"] for x in v2] == [False, True, False, True]  # t03: 5 points fewer
    assert [x["weak_run"] for x in v2] == [0, 1, 0, 1]
    v1 = br.verdicts(rounds, start, 1)  # the first rule: against the previous round's model
    assert [x["prev"] for x in v1] == ["start0", "t01", "t02", "t03"]
    assert [x["weak"] for x in v1] == [False, True, False, False]  # t04: +5 AP on t03


@pytest.mark.skipif(not (EVIDENCE / "b6").is_dir(), reason="no evidence of the later runs")
def test_the_verdicts_are_the_ones_the_runs_stored(br):
    """A run with stop rule v2 kept the server's verdict on every round (workflow/rounds.json);
    the report works it out again from the D_val results. The two agree for every such run."""
    start = json.loads((EVIDENCE / "reference" / "start0" / "result.json").read_text())["val"]
    reg = run_registry()
    arms = [r.arm for r in (*reg.unlisted, *reg.blind) if r.stop == 2]
    assert len(arms) == 13  # w5-w9, b6-b13
    for arm in arms:
        rounds = json.loads((EVIDENCE / arm / "workflow" / "rounds.json").read_text())
        stored = [{k: h["verdict"][k] for k in ("prev", "weak", "weak_run")} for h in rounds]
        assert br.verdicts(rounds, start, 2) == stored, arm


def test_a_name_and_a_kind(br):
    assert br.agrees("Striped Skunk", "skunk") and br.agrees("stuffed animals", "teddy bear")
    assert br.agrees("two dogs", "dog") and br.agrees("Red  Panda", "red panda")
    assert not br.agrees("ring-tailed lemur", "raccoon") and not br.agrees("catfish", "cat")
    assert not br.agrees("wolverine", "other")  # a photo of none of the seven kinds: no kind
    # a caption of a bear or panda set that names another animal
    assert br.names_other("A red panda in a zoo") and br.names_other("A raccoon near water")
    assert br.names_other("A teddy bear sitting on a couch")
    assert not br.names_other("A polar bear on the ice") and not br.names_other("A baby panda")


def make_run(root: Path, r: AgentRun, rounds: list[tuple], test: list[tuple], **kw) -> None:
    """A workflow run's stored record. rounds: (D_val AP, D_val false alarms) per round, each
    with one bear set of 10 images; test: (AP, false alarms) on D_test per data seed."""
    d = root / "rounds" / r.arm
    hist, sets = [], []
    for k, (ap, fa) in enumerate(rounds, 1):
        job = f"g{k:02d}"
        scenes = kw.get("scenes", ["A bear in a forest"])
        spec = {"kind": "generate", "subject": "bear", "n": 10, "mode": "free", "scenes": scenes}
        write(d / job / "spec.json", spec | {"arm": r.arm, "started": float(k)})
        write(d / job / "result.json", {"state": "finished", "n_kept": 8, "n_generated": 10})
        write(d / job / "kept.txt", "\n".join(f"x/images/{job}_{i:03d}.png" for i in range(8)))
        sets.append(job)
        hist.append(
            {
                "round": k,
                "sets": [{"subject": "bear", "n": 10, "job": job, "kept": 8}],
                "model": f"t{k:02d}",
                "dev": val(ap + 1, fa + 2),
                "val": val(ap, fa),
            }
        )
        write(d / "workflow" / f"r{k}" / "plan.json", {})
        write(d / "workflow" / f"r{k}" / "planner_raw_0.txt", "an answer")
    write(d / "workflow" / "r1" / "planner_raw_1.txt", "a second answer")
    write(d / "workflow" / "rounds.json", hist)
    sub = kw.get("submitted", len(rounds))
    fin = {"model": f"t{sub:02d}", "set_ids": sets[:sub], "images_used": 10 * len(rounds)}
    write(d / "final.json", fin)
    write(d / "report.md", "the code's note\n")
    calls = [{"t": 0.0, "tool": "get_task", "seconds": 1.0}]
    calls += [{"t": 3600.0, "tool": "train", "seconds": 0.0}]
    if kw.get("starts") == 2:  # started again in round 2, 10 hours later, for half an hour
        calls += [{"t": 36000.0, "tool": "get_task", "seconds": 0.0}]
        calls += [{"t": 37800.0, "tool": "submit_final", "seconds": 0.0}]
    write(d / "calls.jsonl", "\n".join(json.dumps(c) for c in calls) + "\n")
    for ds, (ap, fa) in enumerate(test):
        res = {"state": "finished", "test": {"mean": ap, "fa": fa, "missed": 20.0}}
        write(root / "rounds" / "final" / f"{r.arm}_d{ds}" / "result.json", res)


def test_the_report_on_stored_results(br, tmp_path, monkeypatch):
    """Six runs that are made up, one per group, against a control with 30% false alarms and
    AP 56 on every data seed and at every training seed."""
    root = tmp_path / "runs"
    monkeypatch.setattr(br, "ROOT", root / "rounds")
    monkeypatch.setattr(br.ir, "RUNS_DIR", root)
    w1 = AgentRun("w1", "workflow", "qwen", 2, 900)
    w5 = AgentRun("w5", "workflow", "qwen", 2, 2000, stop=2, listed=False)
    b1 = AgentRun("b1", "workflow", "qwen", 2, 1300, blind=True)
    b6 = AgentRun("b6", "workflow", "qwen", 2, 1800, blind=True, stop=2)
    b11 = AgentRun("b11", "workflow", "qwen", 3, 3500, blind=True, stop=2)
    o1 = AgentRun("o1", "open", "qwen", 2, 3000, listed=False)
    monkeypatch.setattr(br, "FIRST", (w1,))
    monkeypatch.setattr(br, "LATER", (w5, o1, b1, b6, b11))
    # none has a seed0: each keeps its own model on data seed 0, at training seed 0
    reg = RunRegistry(
        start_set=396, by_hand=136, runs=(w1,), blind=(b1, b6, b11), unlisted=(w5, o1)
    )
    monkeypatch.setattr(br.ir, "REG", reg)
    counts = {f"{t}_as_{p}": 0 for t in ("bear", "panda") for p in ("bear", "panda", "missed")}
    counts |= {"bear_as_bear": 8, "panda_as_missed": 2, "neg_images": 10}
    for arm, fired in (("real50_synth", 3), ("real50_pos", 3), ("real50_neg", 2)):
        # the reference rows: the control and the hand-chosen set at training seed 1 on data seed
        # 0; the control's mean: its models at training seeds 0, 1 and 2 on every data seed
        for name in (f"s{ds}{t}" for ds in range(3) for t in ("", "_t1", "_t2")):
            write(
                root / "bears" / f"bears_{arm}_{name}.json",
                {
                    "test": {"bear": 0.56, "panda": 0.56},
                    "test_confusion": counts | {"neg_images_with_detection": fired},
                },
            )
    start = {"dev": val(53.0, 25.0), "val": val(52.0, 22.0)}
    write(root / "rounds" / "reference" / "start0" / "result.json", start)
    make_run(root, w1, [(54.0, 16.0), (54.2, 15.0)], [(56.5, 20.0)] * 3)
    make_run(root, w5, [(54.0, 16.0), (54.5, 15.0), (54.6, 14.9)], [(57.0, 18.0)] * 3, starts=2)
    # b1: no fewer false alarms than the control on two data seeds, and 2 AP below it
    make_run(root, b1, [(52.5, 21.0)], [(54.0, 31.0), (54.0, 32.0), (54.0, 20.0)])
    # b6: 10 points fewer false alarms on every data seed, but 1.5 AP below the control
    red = ["A red panda on a branch", "A bear in the snow"]
    make_run(root, b6, [(54.0, 16.0), (53.0, 12.0)], [(54.5, 20.0)] * 3, scenes=red, submitted=2)
    # b11: 3 points fewer false alarms on two data seeds, 1 more on the third: the success rule
    # is met, the rule with a minimum effect is not (more than 2 fewer on average and on two)
    make_run(root, b11, [(54.0, 16.0)], [(56.5, 27.0), (56.5, 27.0), (56.5, 31.0)])
    # o1: one round, no stop rule; its bear set's caption names a red panda
    make_run(root, o1, [(54.0, 16.0)], [(56.0, 25.0)] * 3, scenes=["A red panda in a tree"])
    naming = [
        {"round": 1, "image": "x/aa.jpg", "vlm_name": "Red Panda", "true_kind": "red panda"},
        {"round": 1, "image": "x/bb.jpg", "vlm_name": "ring-tailed lemur", "true_kind": "raccoon"},
        {"round": 1, "image": "x/cc.jpg", "vlm_name": "Wolverine", "true_kind": "other"},
        {"round": 1, "image": "x/dd.jpg", "vlm_name": "tree trunk", "true_kind": "red panda"},
    ]
    write(root / "rounds" / "b6" / "blind" / "naming_r1.json", naming)
    again = [x | {"round": 2} for x in naming[:2]]  # the model still fires on two of them
    write(root / "rounds" / "b6" / "blind" / "naming_r2.json", again)
    write(root / "rounds" / "b11" / "blind" / "naming_r1.json", naming[:3])  # counted apart

    lines = br.report()
    text = "\n".join(lines)
    assert all(ord(ch) < 128 for ch in text)  # plain ASCII: no dash but the hyphen
    assert "| w1: kinds named, stop rule v1 | 1 | 1 | 1 | 20.0% (20.0 to 20.0) | " in text
    assert "| b1: blind, stop rule v1 | 1 | 0 | 0 | 27.7% (27.7 to 27.7) | " in text
    assert "| b6: blind, stop rule v2 | 1 | 0 | 0 | 20.0% (20.0 to 20.0) | 54.5 (" in text
    assert "| b11: blind by the server, check v3, stop rule v2 | 1 | 1 | 0 | 28.3% (" in text
    assert "| o1: open loop | 1 | 1 | 1 | 25.0% (25.0 to 25.0) | 56.0 (" in text
    # every run against the control, and against its mean, with the part a run failed on
    assert "| 3 of 3 | +0.50 | met | -10.0 (-10.0 to -10.0) | +0.50 | met |" in text
    assert "| -2.3 (-10.0 to +2.0) | 1 of 3 | -2.00 | not met: false alarms and AP | " in text
    assert "| -10.0 (-10.0 to -10.0) | 3 of 3 | -1.50 | not met: AP |" in text
    assert (
        "| -1.7 (-3.0 to +1.0) | 2 of 3 | +0.50 | met | -1.7 (-3.0 to +1.0) | +0.50 | "
        "not met: false alarms |" in text
    )
    # the open loop: one round, no stop rule's columns
    assert "| 1 | t01 (submitted) | 8 | 55.0 | 18.0% | 54.0 | 16.0% |" in lines
    assert any(x.startswith("The open loop has one round. Submitted t01: 8 generated images")
               for x in lines)  # fmt: skip
    assert "1 open-loop run" in lines[2] and "(v3 in b11)" in lines[2]
    # w5 under stop rule v2: two weak rounds in a row end it; 1.5 h, without the break
    assert "| 2 | t02 | 16 | 55.5 | 17.0% | 54.5 | 15.0% | t01 | yes | 1 |" in lines
    assert "| 3 | t03 (submitted) | 24 | 55.6 | 16.9% | 54.6 | 14.9% | t02 | yes | 2 |" in lines
    assert any(x.startswith("The stop rule ended the run after round 3. Submitted t03: 24 ge")
               for x in lines)  # fmt: skip
    # started again in round 2: that round's answers on file are the last start's
    assert (
        "Planner answers on file: 4 for 3 rounds. More were given: the later start's answers "
        "replaced the earlier start's of the same number, and the plan is the answer written "
        "last. The run took 1.5 h in 2 starts: it was started again in round 2." in lines
    )
    assert (
        "Planner answers: 2 for 1 round (1 sent back by the plan check). The run took 1.0 h."
        in lines
    )  # b1
    # b1 under the first rule: one weak round is the end
    assert "| 1 | t01 (submitted) | 8 | 53.5 | 23.0% | 52.5 | 21.0% | start0 | met |" in lines
    # the names, next to Open Images' kinds
    assert "6 names in 2 rounds of 1 run (b6), for 4 different photos." in text
    assert "| red panda | 3 | 2 | tree trunk 1 |" in lines
    assert "| raccoon | 2 | 0 | ring-tailed lemur 2 |" in lines
    assert "| other | 1 | - | wolverine 1 |" in lines
    assert "- **2 of 5 names (40%) are the photo's kind** by that rule." in lines
    later = (
        "In b11, which got each photo from the server's `show_photo`, the look step gave 3 "
        "names in 1 round for 3 different photos. 1 of the 2 names for photos of the seven "
        "kinds (50%)"
    )
    assert any(x.startswith(later) for x in lines)  # b11's names: counted apart, not in the table
    assert any(x.startswith("- **Of the other 3, 2 fit what the box holds, by eye.**")
               for x in lines)  # fmt: skip
    # b6's bear sets have a red panda in every other caption: 5 of 10 images, 4 of them kept
    assert '| b6 | g01 | bear | 5 of 10 | 4 | yes | "A red panda on a branch" |' in lines
    assert any(x.startswith("- In the blind runs (b1 to b6): 8 such images in the submitted "
                            "models' trainings, in 1 of 2 runs (b6).") for x in lines)  # fmt: skip
    assert any(x.startswith("- In the runs with the kinds named (w1 to w5): 0 such images")
               for x in lines)  # fmt: skip
    assert any(x.startswith("- In the blind runs with check v3 (b11): 0 such images")
               for x in lines)  # fmt: skip
    assert any(x.startswith("- In the open-loop runs (o1): 8 such images in the submitted "
                            "models' trainings, in 1 of 1 run (o1).") for x in lines)  # fmt: skip
