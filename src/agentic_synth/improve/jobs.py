"""Jobs on disk, one directory each, like the tuning runs (tune/runner.py): spec.json, pid,
worker.log, result.json. A job is a generation (images + OWLv2 check), a training, or the
analysis of existing weights. One job at a time over all arms: there is one GPU.

runs/improve/<arm>/<job_id>/   arm = reference | a1 | a2 | final

The budget counts what a job leaves on disk:
- images: every image a generation made, kept or not. A running job counts all it asked for, a
  job that has ended, finished or failed, the images it made (images_of);
- trainings: the running and the finished ones. A failed training gave no model: it uses up
  neither a training nor, in rounds, the round (Arm.counted_trainings).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from agentic_synth.config import RUNS_DIR
from agentic_synth.data.bears import BEARS_DIR
from agentic_synth.detector.yolo import PROJECT
from agentic_synth.tune.runner import Run

IMPROVE_DIR = RUNS_DIR / "improve"
BASE = PROJECT / "base" / "weights" / "last.pt"
ITERS = 1000
N_REAL = 50
LOCK = ".start.lock"  # in the jobs folder; held only while a job is being started
DEAD = "the worker ended without a result (it was killed, or it crashed)"
# How Arm.start's refusal ends while another job has the GPU. It says nothing about the request,
# so a caller that reads it (improve/workflow.py) waits and asks again.
BUSY = "is still running; one at a time"


def read_list(name: str) -> list[str]:
    return (BEARS_DIR / f"{name}.txt").read_text().split()


def base_list(data_seed: int) -> list[str]:
    """The start model's training set: Experiment B's arm real50_synth (50 real images per class
    with the 200 real negatives, then the synthetic set S)."""
    real = read_list(f"ft_real_n{N_REAL}_s{data_seed}")
    neg = read_list(f"neg_s{data_seed}")
    return list(dict.fromkeys(real + neg)) + read_list("synth")


def write_json(path: Path, data: dict) -> None:
    """The whole file or none of it: a reader never finds half a result. The temporary file is
    this process's and this thread's own, so two writers of one path never share it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def result_of(run: Run) -> dict | None:
    """A job's result, or None while its worker runs. A worker that ended without writing one
    (killed, out of memory) gets a failed result here, in the job's folder: without it the job
    would look unfinished to everything that waits for its result."""
    res = run.result
    if res is not None or run.alive():
        return res
    res = run.result  # the worker may have written it as it ended
    if res is None:
        res = {"state": "failed", "error": DEAD}
        write_json(run.dir / "result.json", res)
    return res


def images_of(run: Run) -> int:
    """The images a generation job counts for, in the budget and in its round: every image it
    made, kept or not. While it runs, all it asked for; once it has ended, the images it made. A
    failed job has no count in its result: its images are the ones in raw/."""
    res = run.result
    if res is not None and "n_generated" in res:
        return res["n_generated"]
    if res is None and run.alive():
        return run.spec["n"]
    return len(list((run.dir / "raw").glob("*.png")))


def model_overwritten(run: Run) -> bool:
    """Whether the model file in a job's result has been replaced since the job ended, so that
    the result is no longer that file's. For a training: its model folder is marked as another
    job's (worker.claim). For a folder from before the marks, and for a job that only scored a
    model: the file is newer than the job's result. That happened to the free-mode q2's models
    and to the free mode's start1, which the free-mode q1 submitted: the rounds-mode runs of the
    same names trained into their folders. Scoring such a file again would give the later
    model's numbers under the earlier run's name."""
    res = run.result or {}
    if not res.get("weights"):
        return False
    w = Path(res["weights"])
    if not w.is_file():
        return False
    mark = w.parent.parent / "job.txt"
    if run.spec["kind"] == "train" and mark.exists():
        return mark.read_text() != str(run.dir.resolve())
    return w.stat().st_mtime > (run.dir / "result.json").stat().st_mtime


@contextlib.contextmanager
def start_lock(root: Path) -> Iterator[None]:
    """One starter at a time, over every process and thread that uses this jobs folder, so the
    check that no job runs and the start of the next one are one step. The lock is the kernel's
    (flock on a file in the folder): it goes when its holder does, however that ends."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the file gives the lock back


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

    def generations(self) -> list[Run]:
        """The generation jobs that count against the budget."""
        return [r for r in self.jobs()
                if r.spec["kind"] == "generate" and r.spec.get("charged", True)]  # fmt: skip

    def images_used(self) -> int:
        return sum(images_of(r) for r in self.generations())

    def counted_trainings(self) -> list[Run]:
        """The trainings that count against the budget, oldest first: running or finished."""
        t = [r for r in self.jobs() if r.spec["kind"] == "train" and r.spec["charged"]
             and r.state() in ("running", "finished")]  # fmt: skip
        return sorted(t, key=lambda r: r.spec["started"])

    def trainings_used(self) -> int:
        return len(self.counted_trainings())

    def round_images_used(self) -> int:
        """Round-based runs: the images of the current round. A round ends when a training that
        counts starts, so a failed training leaves the round, and its images, as they were."""
        t = self.counted_trainings()
        since = t[-1].spec["started"] if t else 0
        return sum(images_of(r) for r in self.generations() if r.spec["started"] > since)

    def next_id(self, prefix: str) -> str:
        n = sum(1 for r in self.jobs() if r.run_id.startswith(prefix))
        while (self.dir / f"{prefix}{n + 1:02d}").exists():  # a folder left without its spec
            n += 1
        return f"{prefix}{n + 1:02d}"

    def start(self, kind: str, payload: dict, charged: bool = True, job_id: str | None = None,
              python: str = sys.executable, replace: bool = False) -> Run:  # fmt: skip
        """Start a job in its own process; ValueError if any job is running in any arm. The
        check and the start are one step (start_lock): of two starters, the second finds the
        first one's job. replace: run job_id again in its folder, which is emptied first. That
        too is inside the step, after the check, so a job that still runs is never removed: the
        call is refused as for any other running job."""
        with start_lock(self.root):
            busy = any_active(self.root)
            if busy is not None:
                raise ValueError(f"job {busy.spec['arm']}/{busy.run_id} {BUSY}")
            job_id = job_id or self.next_id({"generate": "g", "train": "t"}.get(kind, "x"))
            d = self.dir / job_id
            if replace and d.exists():  # it has ended: no job runs now, this one included
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=False)
            # The starter's pid stands in until the worker has one, so a job on disk (spec.json)
            # always has a live process behind it: that is how the others see that it runs.
            (d / "pid").write_text(str(os.getpid()))
            spec = {"kind": kind, "arm": self.name, "job_id": job_id, "charged": charged,
                    "started": time.time()} | payload  # fmt: skip
            (d / "spec.json").write_text(json.dumps(spec, indent=1))
            cmd = [python, "-m", "agentic_synth.improve.worker", str(d)]
            try:
                with (d / "worker.log").open("w") as log:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)  # fmt: skip
            except OSError as e:  # no worker: the job has failed, it does not run
                failed = {"state": "failed", "error": f"the worker did not start: {e}"}
                write_json(d / "result.json", failed)
                raise
            tmp = d / "pid.tmp"
            tmp.write_text(str(proc.pid))
            os.replace(tmp, d / "pid")
        return Run(d)

    def wait(self, run: Run, timeout_s: float | None = None, poll_s: float = 10.0) -> str:
        """Wait until the job has ended, or the time is up; its state. A job whose worker ended
        without a result is failed from here on (result_of)."""
        t0 = time.time()
        while result_of(run) is None:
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
