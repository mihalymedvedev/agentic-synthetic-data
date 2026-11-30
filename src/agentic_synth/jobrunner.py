"""Jobs on disk, one folder each, each run by a worker process of its own: what the tuning runs
(tune/runner.py) and the data agent's jobs (improve/jobs.py) both need.

A job's folder has spec.json (what to do), pid (its worker), worker.log and, once it has ended,
result.json. So an MCP server, a script and a report can all read a job without a database lock.
One job at a time over a whole runs folder: there is one GPU. Here are the job as its files
(Run), the lock that makes the check for a running job and the start of the next one a single
step (start_lock, running, spawn), and the write of a result (write_json).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

LOCK = ".start.lock"  # in the runs folder; held only while a run is being started
# How a start's refusal ends while another run has the GPU. It says nothing about the request,
# so a caller that reads it (improve/workflow.py, the scripts' ensure) waits or asks again.
BUSY = "is still running; one at a time"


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


def write_json(path: Path, data: dict) -> None:
    """The whole file or none of it: a reader never finds half a result. The temporary file is
    this process's and this thread's own, so two writers of one path never share it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


@contextlib.contextmanager
def start_lock(root: Path) -> Iterator[None]:
    """One starter at a time, over every process and thread that uses this runs folder, so the
    check that nothing runs and the start of the next run are one step. The lock is the kernel's
    (flock on a file in the folder): it goes when its holder does, however that ends."""
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / LOCK, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing the file gives the lock back


def running(root: Path) -> Run | None:
    """The run that has the GPU: the first one, over all arms of a runs folder, that has no
    result yet and a live process behind it."""
    if not root.is_dir():
        return None
    for arm in sorted(p for p in root.iterdir() if p.is_dir()):
        for d in sorted(arm.iterdir()):
            if (d / "spec.json").exists():
                r = Run(d)
                if r.result is None and r.alive():
                    return r
    return None


def spawn(d: Path, spec: dict, cmd: list[str], replace: bool = False) -> Run:
    """Make a run's folder and start its worker, `cmd` plus the folder. Call it inside
    start_lock, after the check that nothing runs. replace: an earlier run of this name is
    removed first; the check before has shown that it ended, so a run that still trains is
    never removed."""
    if replace and d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=False)
    # The starter's pid stands in until the worker has one, so a run on disk (spec.json) always
    # has a live process behind it: that is how the others see that it runs.
    (d / "pid").write_text(str(os.getpid()))
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    try:
        with (d / "worker.log").open("w") as log:
            proc = subprocess.Popen(
                [*cmd, str(d)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
    except OSError as e:  # no worker: the run has failed, it does not run
        failed = {"state": "failed", "error": f"the worker did not start: {e}"}
        write_json(d / "result.json", failed)
        raise
    tmp = d / "pid.tmp"
    tmp.write_text(str(proc.pid))
    os.replace(tmp, d / "pid")
    return Run(d)
