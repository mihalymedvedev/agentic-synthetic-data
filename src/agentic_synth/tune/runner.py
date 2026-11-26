"""Tuning runs on disk, one directory each, so an MCP server, a script and a report can all read
them without a database lock: spec.json (what to train), progress.jsonl (one line per epoch, plus
the D_dev curve), result.json (when done), stop (asks the worker to stop after this epoch).

runs/tune/<arm>/<run_id>/  with arm = reference | agent | random | final.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR
from agentic_synth.tune import space

TUNE_DIR = RUNS_DIR / "tune"
N_REAL = 50  # real images per class in the tuned experiment
VAL_STEPS = 100  # D_dev curve point about every this many steps


def read_list(name: str) -> list[str]:
    return (BEARS_DIR / f"{name}.txt").read_text().split()


def train_list(config: dict, data_seed: int) -> list[str]:
    """The training images for a config, built like scripts/bears_run.py's arm lists (the
    default config gives arm real50_neg's list); real_repeat appends the real bear/panda images
    again (Ultralytics keeps duplicates)."""
    c = space.validate(config)
    neg = read_list(f"neg_s{data_seed}")
    ft = read_list(f"ft_real_n{N_REAL}_s{data_seed}")  # real images + the same negatives
    lines = list(dict.fromkeys(ft + neg))
    neg_set = set(neg)
    real = [x for x in ft if x not in neg_set]
    lines += real * (c["real_repeat"] - 1)
    lines += read_list("synth")
    if c["synth_neg"]:
        lines += read_list("synth_neg")
    if c["synth_pos"]:
        lines += read_list("synth_pos")
    return lines


@dataclass
class Run:
    dir: Path

    @property
    def run_id(self) -> str:
        return self.dir.name

    @property
    def spec(self) -> dict:
        return json.loads((self.dir / "spec.json").read_text())

    @property
    def result(self) -> dict | None:
        f = self.dir / "result.json"
        return json.loads(f.read_text()) if f.exists() else None

    def progress(self) -> list[dict]:
        f = self.dir / "progress.jsonl"
        if not f.exists():
            return []
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]

    def alive(self) -> bool:
        try:
            pid = int((self.dir / "pid").read_text())
        except (FileNotFoundError, ValueError):
            return False
        try:  # our own child: reap it if it has ended, so it does not linger as a zombie
            done, _ = os.waitpid(pid, os.WNOHANG)
            return done != pid
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def state(self) -> str:
        r = self.result
        if r is not None:
            return r["state"]
        return "running" if self.alive() else "failed"

    def steps_done(self) -> int:
        r = self.result
        if r is not None:
            return r.get("steps_done", 0)
        p = [x for x in self.progress() if x.get("kind") == "epoch"]
        return p[-1]["step"] if p else 0

    def charge(self) -> int:
        """Budget steps: what ran once the run is over, the full plan while it runs."""
        if self.result is not None or not self.alive():
            return self.steps_done()
        return self.spec["planned_steps"]

    def request_stop(self) -> None:
        (self.dir / "stop").write_text(str(time.time()))


class Arm:
    """One tuner's runs (agent, random, ...) with its step budget."""

    def __init__(self, name: str, budget_steps: int | None = None, data_seed: int = 0,
                 root: Path = TUNE_DIR) -> None:  # fmt: skip
        self.name = name
        self.dir = root / name
        self.budget_steps = budget_steps
        self.data_seed = data_seed

    def runs(self) -> list[Run]:
        if not self.dir.is_dir():
            return []
        return [Run(d) for d in sorted(self.dir.iterdir()) if (d / "spec.json").exists()]

    def run(self, run_id: str) -> Run:
        r = Run(self.dir / run_id)
        if not run_id.replace("_", "").isalnum() or not (r.dir / "spec.json").exists():
            raise KeyError(run_id)
        return r

    def active(self) -> Run | None:
        return next((r for r in self.runs() if r.result is None and r.alive()), None)

    def spent(self) -> int:
        return sum(r.charge() for r in self.runs() if r.spec.get("charged", True))

    def left(self) -> int | None:
        return None if self.budget_steps is None else self.budget_steps - self.spent()

    def start(self, config: dict, train_seed: int = 0, note: str = "", curves: bool = True,
              stop_epoch: int | None = None, data_seed: int | None = None,
              eval_splits: tuple[str, ...] = ("dev",), charged: bool = True,
              run_id: str | None = None, python: str = sys.executable) -> Run:  # fmt: skip
        """Start a training in its own process (one at a time); raises ValueError if it does not
        fit: another run is active, or the plan exceeds the steps left."""
        config = space.validate(config)
        if self.active() is not None:
            raise ValueError(f"run {self.active().run_id} is still training; one at a time")
        seed = self.data_seed if data_seed is None else data_seed
        n_images = len(train_list(config, seed))
        p = space.plan(config, n_images)
        planned = p.steps if stop_epoch is None else min(p.epochs, stop_epoch) * p.per_epoch
        left = self.left()
        if charged and left is not None and planned > left:
            raise ValueError(f"the plan needs {planned} steps ({p.epochs} epochs x {p.per_epoch}); "
                             f"{left} are left")  # fmt: skip
        if run_id is None:
            run_id = f"r{len(self.runs()) + 1:02d}"
        d = self.dir / run_id
        d.mkdir(parents=True, exist_ok=False)
        spec = {"arm": self.name, "run_id": run_id, "config": config, "train_seed": train_seed,
                "data_seed": seed, "note": note, "curves": curves, "stop_epoch": stop_epoch,
                "eval_splits": list(eval_splits), "charged": charged, "n_images": n_images,
                "epochs": p.epochs, "per_epoch": p.per_epoch, "planned_steps": planned,
                "val_every_epochs": max(1, round(VAL_STEPS / p.per_epoch)),
                "started": time.time()}  # fmt: skip
        (d / "spec.json").write_text(json.dumps(spec, indent=1))
        log = (d / "worker.log").open("w")
        cmd = [python, "-m", "agentic_synth.tune.worker", str(d)]
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (d / "pid").write_text(str(proc.pid))
        return Run(d)

    def wait(self, run: Run, timeout_s: float | None = None, poll_s: float = 10.0) -> str:
        t0 = time.time()
        while run.result is None and run.alive():
            if timeout_s is not None and time.time() - t0 >= timeout_s:
                break
            time.sleep(poll_s)
        return run.state()


def dev_score(result: dict | None) -> float | None:
    """The tuning objective: D_dev AP50-95 x 100, mean of bear and panda."""
    if not result or "dev" not in result:
        return None
    return result["dev"]["mean"]


def fa_limit(root: Path = TUNE_DIR, margin: float = 3.0) -> float | None:
    """The false-alarm limit both tuners get: the default recipe's mean D_dev rate over the
    reference runs, plus a margin in points; None before the reference runs exist."""
    refs = [r.result for r in Arm("reference", root=root).runs() if r.result and "dev" in r.result]
    if not refs:
        return None
    return sum(r["dev"]["fa"] for r in refs) / len(refs) + margin


def pick(runs: list[dict], fa_limit: float) -> dict | None:
    """The selection rule both tuners are held to: the best D_dev AP among finished runs whose
    D_dev look-alike false-alarm rate is within the limit."""
    ok = [r for r in runs if r.get("dev") and r["dev"]["fa"] <= fa_limit]
    return max(ok, key=lambda r: r["dev"]["mean"], default=None)
