"""Project paths, the device, the model registry (configs/models.toml) and the run registry
(configs/runs.toml).

Two settings come from the environment:
- ASD_RUNS_DIR: a folder to use in place of runs/, with the same layout. evidence/runs, the
  published copy of the logs and stored results, is enough for the reports that read no model
  (`make verify`).
- ASD_DEVICE: the device of the PyTorch models, in place of the default.

DEVICE is worked out when it is first read, not when this module is imported (__getattr__): off
a Mac the default takes PyTorch's import, which the reports and a server's start do not need.
"""

from __future__ import annotations

import os
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "runs"  # the published copy of runs/, in git


def runs_dir(env: Mapping[str, str] = os.environ) -> Path:
    """runs/ in the repo: every run's logs, stored results and weights, local and not in git.
    ASD_RUNS_DIR names another folder; a relative one is taken from the working directory."""
    other = env.get("ASD_RUNS_DIR")
    return Path(other).resolve() if other else REPO_ROOT / "runs"


def stored_runs_dir(needs: str, env: Mapping[str, str] = os.environ) -> Path:
    """Where a report that reads no model finds the stored results: the folder ASD_RUNS_DIR
    names, if it names one (make verify); else runs/, if it has the file `needs`, as on the
    machine that ran the experiments; else evidence/runs, their published copy, as on a clone."""
    if env.get("ASD_RUNS_DIR"):
        return runs_dir(env)
    local = REPO_ROOT / "runs"
    return local if (local / needs).exists() else EVIDENCE_DIR


def default_device() -> str:
    """On a Mac "mps", where every run of this repo was made. Elsewhere "cuda" if PyTorch finds
    one, else "cpu"; neither was tried here."""
    if sys.platform == "darwin":
        return "mps"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 (no PyTorch, as in the model-free install, or a broken one)
        return "cpu"


def device(env: Mapping[str, str] = os.environ) -> str:
    """The device of every PyTorch model here, YOLO26n and OWLv2: ASD_DEVICE ("cpu", "cuda",
    "cuda:1", "mps") if it is set, else default_device()."""
    return env.get("ASD_DEVICE") or default_device()


RUNS_DIR = runs_dir()
DB_PATH = RUNS_DIR / "asd.duckdb"
DEVICE: str  # device(), from the first time it is read on


def __getattr__(name: str) -> str:
    """config.DEVICE, worked out at its first read and kept. Read it where a model is about to
    run (config.DEVICE inside the function), not at a module's import."""
    if name == "DEVICE":
        globals()["DEVICE"] = found = device()
        return found
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class GeneratorSpec:
    name: str
    role: str
    cli: str
    base_model: str
    hf_repo: str
    license: str
    gated: bool
    steps: int
    quantize: int
    saved_path: str
    revision: str = ""  # the repo's commit; mflux pins it itself (configs/models.toml)

    @property
    def saved_dir(self) -> Path:
        return REPO_ROOT / self.saved_path

    def model_arg(self) -> list[str]:
        """`--model` flags for the mflux CLI: the saved quantized copy if present, else the Hub."""
        if self.saved_dir.is_dir():
            return ["--model", str(self.saved_dir), "--base-model", self.base_model]
        return ["--model", self.base_model, "-q", str(self.quantize)]


def load_registry(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "models.toml", "rb") as f:
        return tomllib.load(f)


def generators(path: Path | None = None) -> dict[str, GeneratorSpec]:
    reg = load_registry(path)
    return {name: GeneratorSpec(name=name, **spec) for name, spec in reg["generators"].items()}


def hub_pin(repo: str, path: Path | None = None) -> dict[str, str]:
    """The keyword that loads a registry model at its pinned commit: {"revision": commit} for a
    Hugging Face repo the registry lists with one, {} for any other, which then loads as the
    library does by default. For from_pretrained (transformers) and load (mlx-vlm, mlx-lm)."""
    for group in load_registry(path).values():
        for spec in group.values():
            if spec.get("hf_repo") == repo and spec.get("revision"):
                return {"revision": spec["revision"]}
    return {}


MODES = ("free", "rounds", "workflow", "open")
AGENT_OF = {"opus": "claude", "qwen": "qwen"}  # who ran the loop, outside workflow mode
NAME_OF = {"opus": "Claude Code", "qwen": "Qwen3.5-9B"}


SEED0_TS = 1  # the training seed of the runs' models on data seed 0 in the tables (seed0)
# The hand-made arms the runs are compared with, also trained at SEED0_TS on data seed 0
# (scripts/seed_queue.sh). The start set and the other arms are at training seed 0 throughout.
SEED0_ARMS = ("real50_pos", "real50_neg")


def arm_model(arm: str, k: int) -> str:
    """A hand-made arm's model on data seed k in the tables (bears/<arm>_s<k>): on data seed 0
    at SEED0_TS for SEED0_ARMS, as the runs' seed0 models; a1's and a2's, of training seed 0,
    are compared with the arms' seed-0 models by the scripts that compare (improve_run.py)."""
    return f"bears/{arm}_s{k}" + (f"_t{SEED0_TS}" if k == 0 and arm in SEED0_ARMS else "")


@dataclass(frozen=True)
class AgentRun:
    """One agent run of Experiment B, as configs/runs.toml lists it. The file says what each
    field is."""

    arm: str
    mode: str
    model: str
    check: int
    seed_base: int
    boxed: int = 0
    no_box: int = 0
    scored: str = ""
    seed0: str = ""  # its model on data seed 0 in place of scored's, one it did not pick
    note: str = ""
    blind: bool = False  # the tools do not say what is in the photos behind the false alarms
    stop: int = 1  # the stop rule's version in a round-based run: 2 is the rule with patience
    listed: bool = True  # False: not in the first reports' tables; reports/blind.md has it
    queued: bool = False  # True: a run of the next queue, in no report yet (RunRegistry.queued)

    @property
    def folder(self) -> str:
        """The run's jobs folder in runs/: improve in free mode, rounds in the other two."""
        return "improve" if self.mode == "free" else "rounds"

    @property
    def path(self) -> str:
        """The run in runs/ and in evidence/runs/: improve/a1, rounds/q3."""
        return f"{self.folder}/{self.arm}"

    @property
    def agent(self) -> str:
        """Who ran the loop: claude, qwen, or workflow for the fixed code (the open loop too)."""
        return "workflow" if self.mode in ("workflow", "open") else AGENT_OF[self.model]

    def model_on(self, k: int) -> str:
        """The model that stands for the run on data seed k in the tables: seed0 on data seed
        0 when the run has one, else scored's."""
        return self.seed0 if k == 0 and self.seed0 else self.scored.format(k=k)

    @property
    def images(self) -> int:
        """The images its submitted sets add to the start set."""
        return self.boxed + self.no_box

    @property
    def label(self) -> str:
        """The run's name in the reports' tables, "Qwen3.5-9B in rounds, run 3, check v2". Its
        number is the arm's."""
        who = NAME_OF[self.model] + (" in rounds" if self.mode == "rounds" else "")
        if self.mode == "workflow":
            who = "workflow mode"
        if self.mode == "open":
            who = "open loop"
        if self.blind:
            who = f"blind {who}"
        label = f"{who}, run {self.arm[1:]}" + (f", check v{self.check}" if self.check > 1 else "")
        return label + (", stop rule v2" if self.stop == 2 else "")


@dataclass(frozen=True)
class RunRegistry:
    start_set: int  # generated bears and pandas in the start set S
    by_hand: int  # the control's extra bears and pandas, and the look-alikes chosen by hand
    runs: tuple[AgentRun, ...]  # the runs of the first reports' tables (rounds.md and the like)
    # The blind-discovery runs (blind = true), apart from `runs`: the first reports go through
    # `runs`, and are what they were without these. reports/blind.md has them, and evidence/.
    blind: tuple[AgentRun, ...] = ()
    # The other runs kept out of the first reports (listed = false): also apart from `runs`,
    # and also in reports/blind.md and in evidence/.
    unlisted: tuple[AgentRun, ...] = ()
    # The runs of the next queue (queued = true): in no report, and not in `every`, until they
    # are scored and moved. The server and the workflow know them (`known`).
    queued: tuple[AgentRun, ...] = ()

    @property
    def every(self) -> tuple[AgentRun, ...]:
        """All the runs of the reports: `runs`, then the blind ones, then the unlisted ones."""
        return (*self.runs, *self.blind, *self.unlisted)

    @property
    def known(self) -> tuple[AgentRun, ...]:
        """Every run of the file, the queued ones too: what the server may start."""
        return (*self.every, *self.queued)

    def seed_bases(self) -> dict[str, int]:
        """Each arm's seed base, the blind, unlisted and queued runs' too. An arm that is a run
        in both folders (q1, q2) has one."""
        return {r.arm: r.seed_base for r in self.known}

    def stop2_arms(self) -> set[str]:
        """The arms whose round-based run ends by stop rule v2 (stop = 2; improve/rules.py).
        An arm has at most one run in rounds/, so the arm names it."""
        return {r.arm for r in self.known if r.folder == "rounds" and r.stop == 2}

    def blind_arms(self) -> set[str]:
        """The arms whose server tools do not say what is in the false-alarm photos."""
        return {r.arm for r in self.known if r.blind}

    def open_arms(self) -> set[str]:
        """The open-loop arms (mode "open"): one round, planned without the model's results."""
        return {r.arm for r in self.known if r.mode == "open"}

    def check_of(self, arm: str) -> int:
        """The image check an arm's sets go through (improve/check.py): its run's `check`."""
        return max((r.check for r in self.known if r.arm == arm), default=2)


def run_registry(path: Path | None = None) -> RunRegistry:
    """configs/runs.toml: Experiment B's agent runs, in the file's order, and the two counts of
    images generated outside them. ValueError for an entry the code cannot use: a field is
    missing (a run with no seed base has no generation seeds), a key is none of AgentRun's
    fields (a misspelt one), its mode or model is not known, the run is listed twice, or the
    same arm's other run has another seed base. A run with blind = true goes to the registry's
    `blind`, not to its `runs`; it cannot be a free-mode run, and its arm is no other run's.
    A run with queued = true goes to `queued`, whatever else it is. A run with listed = false
    that is not blind goes to `unlisted`; an open-loop run must have it. stop is 1 or 2, and 2 only
    in rounds or workflow mode: a free run has no rounds to stop."""
    path = path or CONFIG_DIR / "runs.toml"
    with open(path, "rb") as f:
        reg = tomllib.load(f)
    known = [f.name for f in fields(AgentRun)]
    runs: list[AgentRun] = []
    for entry in reg["run"]:
        name = f"{path.name}: run {entry.get('arm', '?')!r}"
        missing = [k for k in ("arm", "mode", "model", "check", "seed_base") if k not in entry]
        if missing:
            raise ValueError(f"{name} has no {', '.join(missing)}")
        unknown = [k for k in entry if k not in known]
        if unknown:
            raise ValueError(
                f"{name} has the unknown key {', '.join(unknown)}; a run's keys are "
                f"{', '.join(known)}"
            )
        r = AgentRun(**entry)
        if r.mode not in MODES or r.model not in NAME_OF:
            raise ValueError(f"{name}: mode {r.mode!r} or model {r.model!r} is not known")
        if not isinstance(r.blind, bool) or (r.blind and r.mode == "free"):
            raise ValueError(f"{name}: blind is true or false, and true only in rounds or workflow")
        if r.stop not in (1, 2) or isinstance(r.stop, bool) or (r.stop == 2 and r.mode == "free"):
            raise ValueError(f"{name}: stop is 1 or 2, and 2 only in rounds or workflow")
        if not isinstance(r.listed, bool):
            raise ValueError(f"{name}: listed is true or false")
        if not isinstance(r.queued, bool):
            raise ValueError(f"{name}: queued is true or false")
        if r.mode == "open" and (r.blind or r.stop != 1):
            raise ValueError(f"{name}: an open-loop run has one round: no blind, no stop")
        if r.mode == "open" and r.listed:
            # the first reports' tables need each model run again at a low threshold
            raise ValueError(f"{name}: an open-loop run is not in the first reports: listed false")
        if r.check not in (1, 2, 3) or (r.check == 3 and r.mode == "free"):
            raise ValueError(f"{name}: check is 1, 2 or 3, and 3 only in rounds, workflow, open")
        for other in runs:
            if other.path == r.path:
                raise ValueError(f"{name} is listed twice in {r.folder}/")
            if other.arm == r.arm and other.seed_base != r.seed_base:
                raise ValueError(f"{name} has two seed bases, {other.seed_base} and {r.seed_base}")
            if other.arm == r.arm and (other.blind or r.blind):
                # the server takes a run's tools from its arm: one arm, one kind of run
                raise ValueError(f"{name} is a blind run and another run")
        runs.append(r)
    counts = reg["generated"]
    if sorted(counts) != ["by_hand", "start_set"]:
        raise ValueError(f"{path.name}: [generated] has {sorted(counts)}, not by_hand, start_set")
    done = [r for r in runs if not r.queued]
    return RunRegistry(
        runs=tuple(r for r in done if not r.blind and r.listed),
        blind=tuple(r for r in done if r.blind),
        unlisted=tuple(r for r in done if not r.blind and not r.listed),
        queued=tuple(r for r in runs if r.queued),
        **counts,
    )
