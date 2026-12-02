"""The scripts, without a model: every name one of them takes from another module of this repo
is defined there, and check_retrain.py's summary on stored results made up here.

A script's step that needs the GPU is not run by any test, and neither is an import inside it.
ruff sees a name that is not defined, but not an attribute of a module: check_retrain.py's
summary once called two functions that matched_recall.py no longer had, and nothing said so
until the step was run."""

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
SCRIPTS = REPO / "scripts"
SRC = REPO / "src"


def source_of(module: str) -> Path | None:
    """The file of a module of this repo: a script by its name, or a module of the package."""
    if "." not in module and (SCRIPTS / f"{module}.py").exists():
        return SCRIPTS / f"{module}.py"
    if module.split(".")[0] == "agentic_synth":
        base = SRC.joinpath(*module.split("."))
        for f in (base.with_suffix(".py"), base / "__init__.py"):
            if f.exists():
                return f
    return None


def top_names(path: Path) -> set[str]:
    """The names a module binds at its top level: functions, classes, assignments (a bare
    annotation too: a name the module gives through __getattr__) and imports, also inside an
    if, a try, a with or a loop there."""
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                for part in ("body", "orelse", "finalbody"):
                    visit(getattr(node, part, []))
                for handler in getattr(node, "handlers", []):
                    visit(handler.body)

    visit(ast.parse(path.read_text()).body)
    return names


def references(path: Path) -> list[tuple[int, str, str]]:
    """(line, module, name) for every name a file takes from a module of this repo, at any
    depth of the file, inside a function too: `from module import name`, and `alias.name` where
    alias is such a module, imported as a whole."""
    tree = ast.parse(path.read_text())
    aliases: dict[str, str] = {}
    refs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if source_of(a.name) and (a.asname or "." not in a.name):
                    aliases[a.asname or a.name] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if not source_of(node.module):
                continue
            for a in node.names:
                if source_of(f"{node.module}.{a.name}"):  # a module of the package
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
                else:
                    refs.append((node.lineno, node.module, a.name))
    for node in ast.walk(tree):
        whole = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        if whole and node.value.id in aliases:
            refs.append((node.lineno, aliases[node.value.id], node.attr))
    return refs


def undefined(path: Path) -> list[str]:
    out = []
    for line, module, name in references(path):
        if name not in top_names(source_of(module)) and not source_of(f"{module}.{name}"):
            out.append(f"{path.relative_to(REPO)}:{line}: {module} has no {name}")
    return out


def test_every_name_taken_from_another_module_is_defined_there():
    # the scripts, the archived ones too (the Makefile still runs one), and the package
    files = [*sorted(SCRIPTS.rglob("*.py")), *sorted((SRC / "agentic_synth").rglob("*.py"))]
    assert len(files) > 80 and SCRIPTS / "check_retrain.py" in files
    assert [x for f in files for x in undefined(f)] == []


def test_the_check_finds_a_name_that_is_gone(tmp_path, monkeypatch):
    """The mistake it is there for: a function's own import, and two calls into that module."""
    (tmp_path / "curves.py").write_text("GRID = [1]\n\n\ndef at_recall(c, r):\n    return c\n")
    script = tmp_path / "summary.py"
    script.write_text(
        "from curves import GRID, TOL\n\n\n"
        "def step():\n"
        "    import curves as mr\n\n"
        "    return mr.at(GRID, 0.25), mr.matched(GRID, TOL), mr.at_recall(GRID, 80)\n"
    )
    monkeypatch.setattr(sys.modules[__name__], "SCRIPTS", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    assert undefined(script) == [
        "summary.py:1: curves has no TOL",
        "summary.py:7: curves has no at",
        "summary.py:7: curves has no matched",
    ]


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_check_retrain_summary_on_stored_results(tmp_path, monkeypatch):
    """`check_retrain.py summary`, the step behind the check report's retrain table, on stored
    results that are made up: a control and one run, on three data seeds. False alarms at equal
    recall are read from the curves as scripts/matched_recall.py reads them
    (improve/analysis.py: at_threshold, at_recall)."""
    spec = importlib.util.spec_from_file_location("check_retrain", SCRIPTS / "check_retrain.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    runs = tmp_path / "runs"
    monkeypatch.setattr(cr, "RUNS_DIR", runs)
    monkeypatch.setattr(cr, "OUT", runs / "checkv2")
    monkeypatch.setattr(cr.ir, "RUNS_DIR", runs)
    monkeypatch.setattr(cr, "RUNS", ("a1",))

    def curve(*points):  # (threshold, false alarms, missed), in percent
        return {"curve": [{"t": t, "fa": fa, "missed": m} for t, fa, m in points]}

    ultra = {"map50_95": 0.5, "map50": 0.75, "p": 0.7, "r": 0.6}
    counts = {f"{t}_as_{p}": 0 for t in ("bear", "panda") for p in ("bear", "panda", "missed")}
    counts |= {"bear_as_bear": 8, "panda_as_missed": 2, "neg_images": 10}
    val1, curves1, curves2, fired = {}, {}, {}, {}
    for ds in cr.SEEDS:
        control = f"bears/real50_pos_s{ds}"
        # the control finds 80% at 0.25: every model's threshold is set to find as many
        curves1[control] = curve((0.1, 40.0, 10.0), (0.25, 30.0, 20.0), (0.5, 20.0, 40.0))
        val1[control] = ultra
        test = {"bear": 0.5, "panda": 0.6}
        confusion = counts | {"neg_images_with_detection": 3 + ds}
        write(
            runs / "bears" / f"bears_real50_pos_s{ds}.json",
            {"test": test, "test_confusion": confusion},
        )
        fired[f"bears_real50_pos_s{ds}"] = {"Red panda": 16} if ds else {}
        v1 = f"improve/final/a1_t0_d{ds}"
        # v1 finds the 80% at 0.25, just; v2 still finds them at 0.5; on data seed 2, never
        curves1[v1] = curve((0.1, 25.0, 20.0), (0.25, 22.0, 20.004), (0.5, 9.0, 50.0))
        curves2[f"a1_d{ds}"] = curve((0.1, 21.0, 5.0), (0.25, 15.0, 10.0), (0.5, 12.344, 20.0))
        if ds == 2:
            curves2["a1_d2"] = curve((0.1, 21.0, 25.0), (0.25, 15.0, 30.0))
        val1[v1] = ultra | {"p": 0.8}
        result = {"test": {"fa": 22.0, "fa_by_kind": {"red panda": [8, 32]}}}
        write(runs / v1 / "result.json", result)
        result["test"] = {"fa": 15.0, "fa_by_kind": {"red panda": [4, 32]}}
        write(runs / "checkv2" / "retrain" / f"a1_d{ds}" / "result.json", result)
        write(runs / "checkv2" / "val" / f"a1_d{ds}.json", ultra | {"r": 0.65})
    write(runs / "val_metrics" / "summary.json", val1)
    write(runs / "reinfer" / "curves.json", curves1)
    write(runs / "checkv2" / "curves.json", curves2)
    write(runs / "bears" / "lookalike.json", {"fired": fired, "images": {"Red panda": 32}})
    write(runs / "checkv2" / "sets" / "a1.json", {"sets": [], "set_ids": [], "added": 52})

    cr.step_summary()
    out = json.loads((runs / "checkv2" / "retrain.json").read_text())
    assert list(out) == ["control", "target_recall", "a1"] and out["target_recall"] == [80.0] * 3
    control = out["control"]["v1"]
    assert [c["fa"] for c in control] == [30.0, 40.0, 50.0]  # at 0.25, from the stored counts
    assert [c["fa_eq"] for c in control] == [30.0] * 3  # its own threshold, 0.25
    assert [c["red_panda"] for c in control] == [0.0, 50.0, 50.0]
    a1 = out["a1"]
    assert a1["added"] == 52 and len(a1["v1"]) == len(a1["v2"]) == 3
    # v1: 20.004% missed at 0.25 is 20.0 after the rounding, so 0.25 still finds the 80%
    assert [r["fa_eq"] for r in a1["v1"]] == [22.0] * 3 and a1["v1"][0]["fa"] == 22.0
    assert [r["fa_eq"] for r in a1["v2"][:2]] == [12.34] * 2  # the highest threshold: 0.5
    assert math.isnan(a1["v2"][2]["fa_eq"])  # no threshold finds as many
    assert (a1["v1"][0]["red_panda"], a1["v2"][0]["red_panda"]) == (25.0, 12.5)
    assert a1["v1"][0]["p"] == pytest.approx(80.0) and a1["v2"][0]["r"] == pytest.approx(65.0)
    assert a1["v2"][1]["map50_95"] == 50.0


def test_false_alarms_at_the_training_pools_mix(tmp_path, monkeypatch):
    """matched_recall.py's estimate at the pool's mix, on stored results that are made up: each
    kind's false alarms on D_test, weighted by the kind's share of the pool the training sets'
    look-alike photos are sampled from. The kinds' counts are the sets' manifest's."""
    spec = importlib.util.spec_from_file_location("matched_recall", SCRIPTS / "matched_recall.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    runs = tmp_path / "runs"
    monkeypatch.setattr(mr, "RUNS", runs)
    monkeypatch.setattr(mr, "BEARS_DIR", tmp_path)
    # D_test: as many red pandas as dogs, and 5 photos of no kind; the pool: 9 dogs in 10
    test = {"Red panda": 20, "Dog": 20, "other": 5}
    train = {f"neg_s{k}": {"Dog": 9 - k, "Red panda": 1 + k} for k in range(3)}
    pool = {"Red panda": 10, "Dog": 90}
    write(
        tmp_path / "manifest.json",
        {"pool_neg_by_kind": pool, "negatives_by_kind": train | {"test": test}},
    )
    control = tuple(f"bears/real50_pos_s{k}" for k in range(3))
    run = tuple(f"rounds/final/c1_d{k}" for k in range(3))
    # the control fires on 16 of the 20 red pandas, 2 of the 20 dogs and the 5 others
    fired = {f"bears_real50_pos_s{k}": {"Red panda": 16, "Dog": 2, "other": 5} for k in range(3)}
    write(runs / "bears" / "lookalike.json", {"images": test, "fired": fired})
    for k in range(3):  # the run fixed red pandas, and on data seed 2 it fires on more dogs
        by_kind = {"red panda": [2 * k, 20], "dog": [2 + 2 * (k == 2), 20], "other": [5, 5]}
        write(
            runs / "rounds" / "final" / f"c1_d{k}" / "result.json",
            {"test": {"fa_by_kind": by_kind}},
        )
    rows = [("the control", control, [51.1] * 3), ("a run", run, [15.6, 20.0, 28.9])]

    lines, mix = mr.pool_section(rows, control)
    assert mix == {"red panda": 0.1, "dog": 0.9}
    assert mr.stored_kinds("bears/real50_pos_s0") == {
        "red panda": [16, 20], "dog": [2, 20], "other": [5, 5],
    }  # fmt: skip
    # 23 of D_test's 45 photos, but 0.1 x 80% + 0.9 x 10% at the pool's mix: "other" has no share
    assert mr.at_mix(mr.stored_kinds("bears/real50_pos_s0"), mix) == pytest.approx(17.0)
    assert "| red panda | 10 | 10.00% | 1, 2, 3 | 20 | 44.4% |" in lines
    assert "| all seven | 100 | 100% | 10, 10, 10 | 40 | 88.9% |" in lines
    assert "| the control | 51.1 (51.1 to 51.1) | 17.0 (17.0 to 17.0) | - |" in lines
    # the run: 0.9 x 10% dogs + 0.1 x 0%, 10%, 20% red pandas; on data seed 2 its dogs are 20%
    assert "| a run | 21.5 (15.6 to 28.9) | 13.0 (9.0 to 20.0) | 2 of 3 seeds |" in lines
    assert any(
        "one dog photo is 4.5 points of the estimate, one red panda photo 0.5" in x for x in lines
    )

    assert mr.stored_kinds("bears/real50_neg_s0") is None  # an arm the look-alike step never ran
    with pytest.raises(SystemExit, match="real50_neg_s0 has no stored false alarms by kind"):
        hand = tuple(f"bears/real50_neg_s{k}" for k in range(3))
        mr.pool_section([("by hand", hand, [20.0] * 3)], control)
    by_kind = {"red panda": [0, 19], "dog": [2, 20], "other": [5, 5]}  # another D_test
    write(runs / "rounds" / "final" / "c1_d1" / "result.json", {"test": {"fa_by_kind": by_kind}})
    with pytest.raises(SystemExit, match="c1_d1 has no stored .* or they are not counted on"):
        mr.pool_section(rows, control)
