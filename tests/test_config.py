import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from agentic_synth import config
from agentic_synth.config import generators, hub_pin, load_registry, run_registry

EVIDENCE = Path(__file__).parents[1] / "evidence" / "runs"


def test_generators_have_roles_and_cli():
    gens = generators()
    assert {"z-image-turbo", "flux3-klein"} <= set(gens)
    assert gens["z-image-turbo"].role == "free"
    assert gens["flux3-klein"].role == "layout"
    assert all(g.cli.startswith("mflux-generate-") for g in gens.values())


def test_registry_lists_judge_and_labeler():
    reg = load_registry()
    assert reg["vlm"]["judge"]["hf_repo"]
    assert reg["labeler"]["owlv2"]["hf_repo"]


def test_every_model_is_pinned_to_a_commit(tmp_path):
    reg = load_registry()
    models = [spec for group in reg.values() for spec in group.values()]
    assert len(models) == 4
    for spec in models:
        rev = spec["revision"]
        assert len(rev) == 40 and set(rev) <= set("0123456789abcdef")
        assert hub_pin(spec["hf_repo"]) == {"revision": rev}
    assert [g.revision for g in generators().values()] == [m["revision"] for m in models[:2]]
    assert hub_pin("someone/another-model") == {}  # not in the registry: the library's default
    other = tmp_path / "models.toml"
    other.write_text('[vlm.judge]\nhf_repo = "a/b"\n')  # a registry entry with no pin
    assert hub_pin("a/b", other) == {}


def test_runs_dir_follows_the_environment(tmp_path, monkeypatch):
    assert config.runs_dir({}) == config.REPO_ROOT / "runs"
    assert config.runs_dir({"ASD_RUNS_DIR": ""}) == config.REPO_ROOT / "runs"
    assert config.runs_dir({"ASD_RUNS_DIR": str(tmp_path)}) == tmp_path.resolve()
    monkeypatch.chdir(tmp_path)  # a relative folder is taken from where the command runs
    assert config.runs_dir({"ASD_RUNS_DIR": "evidence/runs"}) == Path.cwd() / "evidence" / "runs"
    assert config.DB_PATH == config.RUNS_DIR / "asd.duckdb"


def test_device_is_mps_on_a_mac_and_follows_the_environment(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert config.default_device() == "mps" and config.device({}) == "mps"
    assert config.device({"ASD_DEVICE": "cpu"}) == "cpu"
    assert config.device({"ASD_DEVICE": ""}) == "mps"
    monkeypatch.setattr(sys, "platform", "linux")
    for found, name in ((True, "cuda"), (False, "cpu")):
        cuda = types.SimpleNamespace(is_available=lambda found=found: found)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        assert config.default_device() == name and config.device({}) == name
    assert config.device({"ASD_DEVICE": "cuda:1"}) == "cuda:1"
    monkeypatch.setitem(sys.modules, "torch", None)  # the model-free install has no PyTorch
    assert config.default_device() == "cpu"
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())  # or one that is broken
    assert config.default_device() == "cpu"


def test_the_device_is_worked_out_when_a_model_runs_and_not_at_import():
    """Off a Mac the default device takes PyTorch's import. The servers and the reports' scripts
    import the detector's modules for their constants and run no model, so nothing may read
    config.DEVICE while it is imported. A fresh interpreter, so that no earlier test has."""
    code = (
        "import sys\n"
        "import agentic_synth.improve.server, agentic_synth.tune.server, agentic_synth.mcp_server\n"
        "import agentic_synth.improve.worker, agentic_synth.tune.worker\n"
        "from agentic_synth import config\n"
        "assert 'DEVICE' not in vars(config), 'config.DEVICE was read at an import'\n"
        "assert 'torch' not in sys.modules, 'PyTorch was imported'\n"
        "first = config.DEVICE\n"
        "assert vars(config)['DEVICE'] == first == config.device()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    with pytest.raises(AttributeError, match="has no attribute 'DEVISE'"):
        _ = config.DEVISE
    src = Path(config.__file__).parent
    names = re.compile(r"^\s*from agentic_synth\.config import [^\n]*\bDEVICE\b", re.M)
    at_import = [p.name for p in src.rglob("*.py") if names.search(p.read_text())]
    assert at_import == []  # `from config import DEVICE` reads it as the module is imported


def test_one_device_for_every_detector(tmp_path, monkeypatch):
    """Every call that runs the detector gets config.DEVICE, as it is when the call is made, or
    the device its caller names. The detector here is a recorder of its keyword arguments."""
    from agentic_synth.detector import bears_eval, yolo
    from agentic_synth.improve import analysis
    from agentic_synth.tune import worker

    seen = []

    class Yolo:
        def __init__(self, weights):
            pass

        def predict(self, batch, **kw):
            seen.append(("predict", kw["device"]))
            none = types.SimpleNamespace(tolist=list)
            boxes = types.SimpleNamespace(cls=none, conf=none, xyxyn=none)
            return [types.SimpleNamespace(boxes=boxes) for _ in batch]

        def train(self, **kw):
            seen.append(("train", kw["device"]))

        def val(self, **kw):
            seen.append(("val", kw["device"]))
            box = types.SimpleNamespace(all_ap=[], ap_class_index=[])
            return types.SimpleNamespace(box=box, names={})

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Yolo))
    (tmp_path / "dev.txt").write_text(f"{tmp_path / 'images' / 'a.jpg'}\n")
    for module in (bears_eval, analysis):
        monkeypatch.setattr(module, "BEARS_DIR", tmp_path)
    monkeypatch.setattr(config, "DEVICE", "cuda:7")  # not this machine's default
    bears_eval.confusion(Path("w.pt"), "dev")
    analysis.predict(Path("w.pt"), "dev")
    yolo.train("name", tmp_path / "data.yaml", 1, start=Path("w.pt"))
    yolo.evaluate(Path("w.pt"), tmp_path / "data.yaml", "tag")
    assert [call for call, _ in seen] == ["predict", "predict", "train", "val"]
    assert {device for _, device in seen} == {"cuda:7"}
    assert worker.common()["device"] == "cuda:7" and "device" not in yolo.COMMON
    monkeypatch.setattr(config, "DEVICE", "cpu")  # read at each call, not kept from the first
    assert yolo.common() == yolo.COMMON | {"device": "cpu"}
    bears_eval.confusion(Path("m.onnx"), "dev", device="cuda:1")  # the caller's device wins
    analysis.predict(Path("w.pt"), "dev", device="cuda:1")
    assert seen[-2:] == [("predict", "cuda:1")] * 2
    src = Path(config.__file__).parent
    hard = [
        p.name
        for p in src.rglob("*.py")
        if p.name != "config.py" and ('"mps"' in p.read_text().replace('== "mps"', ""))
    ]
    assert hard == []  # the device is named in config.py only; owlv2.py only compares with it
    devices = [m for p in src.rglob("*.py") for m in re.findall(r"device=([\w.]+)", p.read_text())]
    assert len(devices) == 4 and set(devices) == {"config.DEVICE", "device"}


def test_the_models_are_loaded_at_their_pinned_commits(monkeypatch):
    reg, seen = load_registry(), []

    def load(repo, **kw):
        seen.append((repo, kw))
        return "model", "processor"

    monkeypatch.setitem(sys.modules, "mlx_vlm", types.SimpleNamespace(load=load))
    from agentic_synth.improve import workflow
    from agentic_synth.models.vlm import Vlm

    judge = reg["vlm"]["judge"]
    assert Vlm().model == "model" and workflow.load_planner() == ("model", "processor")
    assert seen == [(judge["hf_repo"], {"revision": judge["revision"]})] * 2
    Vlm("someone/another-model")  # a model of the caller's own choice is not pinned
    assert seen[-1] == ("someone/another-model", {})

    class Loaded:
        def __init__(self, repo, kw):
            seen.append((repo, kw))

        @classmethod
        def from_pretrained(cls, repo, **kw):
            return cls(repo, kw)

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

    mps = types.SimpleNamespace(is_available=lambda: True)
    torch = types.SimpleNamespace(backends=types.SimpleNamespace(mps=mps))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(Owlv2ForObjectDetection=Loaded, Owlv2Processor=Loaded),
    )
    from agentic_synth.models.owlv2 import Owlv2

    owl, pin = reg["labeler"]["owlv2"], {"revision": reg["labeler"]["owlv2"]["revision"]}
    model = Owlv2()
    assert seen[-2:] == [(owl["hf_repo"], pin)] * 2  # the processor and the model
    assert model.device == model.model.device == config.DEVICE


def test_the_local_agents_load_their_model_at_its_pinned_commit(monkeypatch):
    """The two loops that run Qwen as the agent: Experiment B's (improve/qwen_agent.py, with
    mlx-vlm) and Experiment A's planner (agent/planners.py, with mlx-lm). Each loads the model
    again for every step; the libraries here only note what they were asked to load."""
    judge, seen = load_registry()["vlm"]["judge"], []
    pin = {"revision": judge["revision"]}

    class Done(Exception):
        pass

    class Tokenizer:
        def apply_chat_template(self, *a, **kw):
            raise Done  # the model is loaded: the step need not go on

    def load(repo, **kw):
        seen.append((repo, kw))
        return "model", Tokenizer()

    lib = types.SimpleNamespace(load=load, generate=None)
    for name in ("mlx_vlm", "mlx_lm"):
        monkeypatch.setitem(sys.modules, name, lib)
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=None))
    monkeypatch.setitem(sys.modules, "mlx.core", types.SimpleNamespace())
    from agentic_synth.agent.planners import LocalPlanner
    from agentic_synth.improve.qwen_agent import Qwen

    agent = Qwen(tools=[], task="t")
    planner = LocalPlanner()
    planner.start("system", "task", [])
    for step in (agent.step, planner.generate):
        with pytest.raises(Done):
            step()
    assert seen == [(judge["hf_repo"], pin)] * 2
    planner = LocalPlanner(repo="someone/another-model")  # the caller's own model: not pinned
    planner.start("system", "task", [])
    with pytest.raises(Done):
        planner.generate()
    assert seen[-1] == ("someone/another-model", {})


def test_the_run_registry_names_every_run_and_its_seeds():
    reg = run_registry()
    assert (reg.start_set, reg.by_hand) == (396, 136)
    assert " ".join(r.path for r in reg.runs) == (
        "improve/a1 improve/a2 rounds/c1 rounds/c2 improve/q1 improve/q2 rounds/q1 rounds/q2 "
        "rounds/q3 rounds/q4 rounds/q5 rounds/w1 rounds/w2 rounds/w3 rounds/w4"
    )
    # the runs' generation seeds are history. q3 and w1 were given no base: both ran on 900,
    # then the server's default for an arm it did not know, and the registry says so
    seeds = {"a1": 100, "a2": 200, "q1": 300, "q2": 400, "c1": 500, "c2": 600, "w2": 700}
    seeds |= {"q3": 900, "w1": 900, "q4": 1100, "w3": 1100, "q5": 1200, "w4": 1200}
    # the blind-discovery runs are not among reg.runs (tests/test_blind.py); their seeds are here
    seeds |= {"b1": 1300, "b2": 1400, "b3": 1500, "b4": 1600, "b5": 1700}
    # the runs with stop rule v2: five blind ones, and w5 to w9, which are not listed (they
    # are in reports/blind.md, not in the first reports' tables)
    seeds |= {
        "b6": 1800,
        "b7": 1900,
        "w5": 2000,
        "b8": 2100,
        "b9": 2200,
        "w6": 2300,
        "w7": 2400,
        "w8": 2500,
        "b10": 2600,
        "w9": 2700,
    }
    # the next queue's runs: o1-o5 open loop, b11-b15 blind with check 3. o1-o3 and b11-b13 ran
    # and are scored; o4, o5, b14 and b15 were not run, and stay queued
    queued = {f"o{k}": 2900 + 100 * k for k in range(1, 6)}
    queued |= {f"b{k}": 3400 + 100 * (k - 10) for k in range(11, 16)}
    assert reg.seed_bases() == seeds | queued
    assert len(set((seeds | queued).values())) == len(seeds | queued) - 3  # q3 = w1, q4 = w3, ...
    assert [(r.arm, r.mode, r.check, r.blind, r.stop) for r in reg.queued] == [
        *((f"o{k}", "open", 2, False, 1) for k in (4, 5)),
        *((f"b{k}", "workflow", 3, True, 2) for k in (14, 15)),
    ]
    assert not set(reg.queued) & set(reg.every) and reg.known == (*reg.every, *reg.queued)
    assert reg.open_arms() == {f"o{k}" for k in range(1, 6)}
    assert (reg.check_of("b11"), reg.check_of("o1"), reg.check_of("b6")) == (3, 2, 2)
    assert reg.queued[0].label == "open loop, run 4, check v2"
    assert [(r.path, r.stop, r.listed) for r in reg.unlisted] == [
        *((f"rounds/w{k}", 2, False) for k in (5, 6, 7, 8, 9)),
        *((f"rounds/o{k}", 1, False) for k in (1, 2, 3)),
    ]
    assert reg.unlisted[0].label == "workflow mode, run 5, check v2, stop rule v2"
    assert reg.stop2_arms() == {"b6", "b7", "w5", "b8", "b9", "w6", "w7", "w8", "b10", "w9"} | {
        f"b{k}" for k in range(11, 16)
    }
    assert all(r.stop == 1 and r.listed for r in reg.runs)  # the reports' runs: the first rule
    assert reg.every == (*reg.runs, *reg.blind, *reg.unlisted)
    by = {r.path: r for r in reg.runs}
    assert by["improve/a1"].label == "Claude Code, run 1"
    assert by["rounds/q3"].label == "Qwen3.5-9B in rounds, run 3, check v2"
    assert by["rounds/w2"].label == "workflow mode, run 2, check v2"
    agents = [by[p].agent for p in ("rounds/c2", "improve/q1", "rounds/w4")]
    assert agents == ["claude", "qwen", "workflow"]
    assert by["improve/q1"].scored == "" and by["rounds/q1"].images == 0  # the start model
    assert by["improve/q2"].scored == "improve/final/q2_t0_d{k}" and by["improve/q2"].images == 148


def test_a_registry_entry_the_code_cannot_use_is_refused(tmp_path):
    f = tmp_path / "runs.toml"
    head = "[generated]\nstart_set = 1\nby_hand = 1\n"
    run = '[[run]]\narm = "x1"\nmode = "rounds"\nmodel = "qwen"\ncheck = 2\n'
    f.write_text(head + run)  # once such a run got the default, 900: q3's and w1's seeds
    with pytest.raises(ValueError, match="run 'x1' has no seed_base"):
        run_registry(f)
    f.write_text(head + run + "seed_base = 5\n")
    assert run_registry(f).seed_bases() == {"x1": 5}
    f.write_text(head + (run + "seed_base = 5\n") * 2)
    with pytest.raises(ValueError, match="run 'x1' is listed twice in rounds/"):
        run_registry(f)
    f.write_text(head + run + "seed_base = 5\n" + run.replace("rounds", "free") + "seed_base = 6\n")
    with pytest.raises(ValueError, match="run 'x1' has two seed bases, 5 and 6"):
        run_registry(f)
    f.write_text(head + run.replace("qwen", "gpt") + "seed_base = 5\n")
    with pytest.raises(ValueError, match="model 'gpt' is not known"):
        run_registry(f)
    # a misspelt key: once a TypeError from the dataclass, with no word of the file or the run
    f.write_text(head + run + "seed_base = 5\nnobox = 3\nscore = 'x'\n")
    with pytest.raises(ValueError, match="run 'x1' has the unknown key nobox, score; a run's"):
        run_registry(f)
    # stop rule v2 and a run kept out of the reports
    f.write_text(head + run + "seed_base = 5\nstop = 2\nlisted = false\n")
    reg = run_registry(f)
    assert reg.runs == () and [r.arm for r in reg.unlisted] == ["x1"]
    assert reg.stop2_arms() == {"x1"} and reg.seed_bases() == {"x1": 5}
    for stop in ("3", "0", "true", '"2"'):
        f.write_text(head + run + f"seed_base = 5\nstop = {stop}\n")
        with pytest.raises(ValueError, match="run 'x1': stop is 1 or 2, and 2 only in rounds or"):
            run_registry(f)
    f.write_text(head + run.replace("rounds", "free") + "seed_base = 5\nstop = 2\n")
    with pytest.raises(ValueError, match="run 'x1': stop is 1 or 2, and 2 only in rounds or"):
        run_registry(f)
    f.write_text(head + run + "seed_base = 5\nlisted = 0\n")
    with pytest.raises(ValueError, match="run 'x1': listed is true or false"):
        run_registry(f)
    # an arm's free run is not its rounds run: only the second has a stop rule
    f.write_text(
        head + run.replace("rounds", "free") + "seed_base = 5\n" + run + "seed_base = 5\nstop = 2\n"
    )
    assert run_registry(f).stop2_arms() == {"x1"}
    f.write_text(head + "by_hnd = 2\n" + run + "seed_base = 5\n")
    with pytest.raises(ValueError, match=r"\[generated\] has \['by_hand', 'by_hnd', 'start_set'\]"):
        run_registry(f)


def test_stored_results_come_from_runs_or_from_evidence(tmp_path, monkeypatch):
    """The reports that read no model (matched_recall.py, val_report.py): the folder
    ASD_RUNS_DIR names, else runs/ where it has the file they need, else evidence/runs."""
    assert config.EVIDENCE_DIR == config.REPO_ROOT / "evidence" / "runs"
    env = {"ASD_RUNS_DIR": str(tmp_path)}
    assert config.stored_runs_dir("reinfer/curves.json", env) == tmp_path.resolve()
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)  # a clone: no runs/ folder
    assert config.stored_runs_dir("reinfer/curves.json", {}) == config.EVIDENCE_DIR
    (tmp_path / "runs" / "reinfer").mkdir(parents=True)
    assert config.stored_runs_dir("reinfer/curves.json", {}) == config.EVIDENCE_DIR
    (tmp_path / "runs" / "reinfer" / "curves.json").write_text("{}")
    assert config.stored_runs_dir("reinfer/curves.json", {}) == tmp_path / "runs"
    assert config.stored_runs_dir("val_metrics/summary.json", {}) == config.EVIDENCE_DIR


@pytest.mark.skipif(not EVIDENCE.is_dir(), reason="no evidence/ folder")
def test_the_run_registry_is_what_the_runs_left_in_evidence():
    """Every data-agent run in evidence/ has its entry, with the seeds its image sets were
    generated at, the image check they went through, and the kept images of the sets it
    submitted. JSON only; no model is read."""
    from agentic_synth.improve.server import ROUND_SEED_OFFSET

    reg = run_registry()
    logs = [p for folder in ("improve", "rounds") for p in EVIDENCE.glob(f"{folder}/*/calls.jsonl")]
    # every run: the first reports' (reg.runs) and the later workflow runs' (reports/blind.md)
    assert sorted(r.path for r in reg.every) == sorted(f"{p.parts[-3]}/{p.parts[-2]}" for p in logs)
    assert len(reg.every) == 36
    for r in reg.every:
        d = EVIDENCE / r.path
        sets = sorted(d.glob("g[0-9][0-9]"))
        specs = {j.name: json.loads((j / "spec.json").read_text()) for j in sets}
        results = {j.name: json.loads((j / "result.json").read_text()) for j in sets}
        first = r.seed_base + (ROUND_SEED_OFFSET if r.folder == "rounds" else 0)
        assert [s["seed"] for s in specs.values()] == list(range(first, first + len(sets))), r.path
        assert {res.get("check", "v1") for res in results.values()} == {f"v{r.check}"}, r.path
        kept = {"boxed": 0, "no_box": 0}
        for s in json.loads((d / "final.json").read_text())["set_ids"]:
            box = specs[s]["subject"] in ("bear", "panda")
            kept["boxed" if box else "no_box"] += results[s]["n_kept"]
        assert kept == {"boxed": r.boxed, "no_box": r.no_box}, r.path
