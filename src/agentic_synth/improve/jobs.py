"""Jobs on disk, one directory each, like the tuning runs (tune/runner.py): spec.json, pid,
worker.log, result.json. A job is a generation (images + OWLv2 check), a training, or the
analysis of existing weights. One job at a time over all arms: there is one GPU.

runs/improve/<arm>/<job_id>/   arm = reference | a1 | a2 | final
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR
from agentic_synth.detector.yolo import PROJECT
from agentic_synth.tune.runner import Run

IMPROVE_DIR = RUNS_DIR / "improve"
BASE = PROJECT / "base" / "weights" / "last.pt"
ITERS = 1000
N_REAL = 50


def read_list(name: str) -> list[str]:
    return (BEARS_DIR / f"{name}.txt").read_text().split()


def base_list(data_seed: int) -> list[str]:
    """The start model's training set: Experiment B's arm real50_synth (50 real images per class
    with the 200 real negatives, then the synthetic set S)."""
    real = read_list(f"ft_real_n{N_REAL}_s{data_seed}")
    neg = read_list(f"neg_s{data_seed}")
    return list(dict.fromkeys(real + neg)) + read_list("synth")


class Arm:
    def __init__(self, name: str, root: Path = IMPROVE_DIR, budget_images: int | None = None,
                 budget_trainings: int | None = None) -> None:  # fmt: skip
        self.name = name
        self.root = root.resolve()  # a relative root breaks the paths in data.yaml and kept.txt
        self.dir = self.root / name
        self.budget_images = budget_images
        self.budget_trainings = budget_trainings

    def jobs(self) -> list[Run]:
        if not self.dir.is_dir():
            return []
        return [Run(d) for d in sorted(self.dir.iterdir()) if (d / "spec.json").exists()]

    def job(self, job_id: str) -> Run:
        r = Run(self.dir / job_id)
        if not job_id.replace("_", "").isalnum() or not (r.dir / "spec.json").exists():
            raise KeyError(job_id)
        return r

    def images_used(self) -> int:
        used = 0
        for r in self.jobs():
            sp = r.spec
            if sp["kind"] != "generate" or not sp.get("charged", True):
                continue
            res = r.result
            if res is not None:
                used += res.get("n_generated", 0)
            elif r.alive():
                used += sp["n"]
            else:
                used += len(list((r.dir / "raw").glob("*.png")))
        return used

    def trainings_used(self) -> int:
        trainings = [r for r in self.jobs() if r.spec["kind"] == "train" and r.spec["charged"]]
        return sum(1 for r in trainings if r.state() in ("running", "finished"))

    def next_id(self, prefix: str) -> str:
        n = sum(1 for r in self.jobs() if r.run_id.startswith(prefix))
        return f"{prefix}{n + 1:02d}"

    def start(self, kind: str, payload: dict, charged: bool = True, job_id: str | None = None,
              python: str = sys.executable) -> Run:  # fmt: skip
        """Start a job in its own process; ValueError if any job is running in any arm."""
        busy = any_active(self.root)
        if busy is not None:
            raise ValueError(
                f"job {busy.spec['arm']}/{busy.run_id} is still running; one at a time"
            )
        job_id = job_id or self.next_id({"generate": "g", "train": "t"}.get(kind, "x"))
        d = self.dir / job_id
        d.mkdir(parents=True, exist_ok=False)
        spec = {"kind": kind, "arm": self.name, "job_id": job_id, "charged": charged,
                "started": time.time()} | payload  # fmt: skip
        (d / "spec.json").write_text(json.dumps(spec, indent=1))
        log = (d / "worker.log").open("w")
        cmd = [python, "-m", "agentic_synth.improve.worker", str(d)]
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


def any_active(root: Path = IMPROVE_DIR) -> Run | None:
    if not root.is_dir():
        return None
    for arm in sorted(p for p in root.iterdir() if p.is_dir()):
        for r in Arm(arm.name, root).jobs():
            if r.result is None and r.alive():
                return r
    return None
