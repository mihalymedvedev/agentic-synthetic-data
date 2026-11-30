"""Fixtures shared by the tests: a worker that only sleeps, for the jobs (test_improve.py) and
the tuning runs (test_tune.py), and the three MCP servers' pinned tool surface."""

import asyncio
import contextlib
import json
import os
import signal
from pathlib import Path

import pytest

SURFACE = Path(__file__).parent / "tool_surface.json"


@pytest.fixture
def sleeper(tmp_path):
    """A worker that does nothing for a minute, in place of the Python that runs a job."""
    exe = tmp_path / "worker.sh"
    exe.write_text("#!/bin/sh\nexec sleep 60\n")
    exe.chmod(0o755)
    yield str(exe)
    for f in tmp_path.rglob("pid"):  # no worker outlives its test
        pid = int(f.read_text())
        with contextlib.suppress(ChildProcessError):  # ended and collected: not ours any more
            if os.waitpid(pid, os.WNOHANG) == (0, 0):  # our child, and it still runs
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def tool_surface(server) -> dict:
    """What a server shows its agent before any call: its instructions and, for each tool in
    the server's order, the name, the description and the arguments' schema."""
    tools = asyncio.run(server.list_tools())
    return {
        "instructions": server.instructions,
        "tools": [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ],
    }


@pytest.fixture
def pinned_surface():
    """check(server): the server's tool surface is the copy pinned in tests/tool_surface.json,
    to the byte. The surface is part of the experiments: the runs' agents read these texts, so
    a changed word, line break or default is a change of the setup, and has to be made here too.
    The texts are written out in the file, not read from the code they are compared with.

    To pin a surface that was changed on purpose: ASD_PIN_SURFACE=1 uv run pytest, then look at
    the file's diff. check(server, path=...) pins a surface in a file of its own: the blind
    runs' asd-improve server, which has the same name, is in tests/tool_surface_blind.json."""

    def check(server, path: Path = SURFACE) -> dict:
        got = tool_surface(server)
        pinned = json.loads(path.read_text()) if path.exists() else {}
        if os.environ.get("ASD_PIN_SURFACE"):
            pinned[server.name] = got
            path.write_text(json.dumps(pinned, indent=1, ensure_ascii=False) + "\n")
        want = pinned[server.name]
        assert [t["name"] for t in got["tools"]] == [t["name"] for t in want["tools"]]
        for g, w in zip(got["tools"], want["tools"], strict=True):
            assert g["description"] == w["description"], g["name"]
            assert g["input_schema"] == w["input_schema"], g["name"]
        assert got == want
        return got

    return check
