"""The agent loop without models: a scripted planner, a fake MCP session, budgets and logging."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from agentic_synth import db
from agentic_synth.agent import loop
from agentic_synth.agent.planners import Call, ClaudePlanner, Result, Turn, cost, parse_qwen

TOOLS = ["analyze_failures", "generate_images", "pseudo_label", "judge_images", "train_detector"]


class FakeSession:
    def __init__(self):
        self.calls = []

    async def list_tools(self):
        return NS(
            tools=[
                NS(name=t, description=f"{t} tool", input_schema={"type": "object"}) for t in TOOLS
            ]
        )

    async def call_tool(self, name, args, read_timeout_seconds=None):
        self.calls.append((name, args))
        if name == "pseudo_label" and args.get("run_id") == "nope":
            return NS(structured_content=None, content=[NS(text="unknown run_id")], is_error=True)
        return NS(structured_content={"tool": name, "ok": True}, content=[], is_error=False)


class Scripted:
    """Plays a fixed list of turns; records what the loop gives back."""

    name, model = "scripted", "script-1"

    def __init__(self, turns):
        self.turns, self.given = list(turns), []

    def start(self, system, task, tools):
        self.system, self.task, self.tools = system, task, tools

    def step(self):
        return self.turns.pop(0)

    def give(self, results, note=""):
        self.given.append((results, note))


def turn(*calls, text=""):
    return Turn(
        text,
        [Call(f"c{k}", n, a) for k, (n, a) in enumerate(calls)],
        "tool_use" if calls else "end_turn",
        100,
        20,
        usd=0.01,
    )


def run(planner, budget, tmp_path):
    session = FakeSession()
    db_path, out_dir = tmp_path / "t.duckdb", tmp_path / "agent"
    out = asyncio.run(
        loop.run_agent(planner, "Improve fire hydrant.", budget, session, db_path, out_dir=out_dir)
    )
    return out, session


def test_a_round_then_a_report(tmp_path):
    planner = Scripted(
        [
            turn(("analyze_failures", {"model_id": "baseline", "class_name": "fire hydrant"})),
            turn(("generate_images", {"class_name": "fire hydrant", "mode": "free", "n": 50})),
            turn(
                ("generate_images", {"class_name": "fire hydrant", "mode": "free", "n": 8}),
                ("pseudo_label", {"run_id": "nope"}),
            ),
            turn(text="Small far hydrants were missed; I generated 8."),
        ]
    )
    out, session = run(planner, loop.Budget(minutes=60, images=10, trainings=1), tmp_path)
    assert out["stop"] == "done" and out["steps"] == 4 and out["images"] == 8
    assert out["report"].startswith("Small far") and out["usd"] == pytest.approx(0.04)
    assert [n for n, _ in session.calls] == ["analyze_failures", "generate_images", "pseudo_label"]
    refused, note = planner.given[1]
    assert refused[0].is_error and "only 10 generated images" in refused[0].content
    assert "Budget left" in note and "10 images" in note
    third, _ = planner.given[2]
    assert [r.is_error for r in third] == [False, True] and third[1].content == "unknown run_id"
    assert "Budget for the whole experiment: 60 minutes, 10 generated images" in planner.system
    assert [t["name"] for t in planner.tools] == TOOLS
    con = db.connect(tmp_path / "t.duckdb")
    kinds = con.execute("SELECT kind, count(*) FROM agent_steps GROUP BY 1 ORDER BY 1").fetchall()
    assert kinds == [("plan", 4), ("tool", 4)]
    assert con.execute("SELECT stop, images FROM agent_runs").fetchall() == [("done", 8)]
    con.close()
    rows = (tmp_path / "agent" / f"{out['run_id']}.jsonl").read_text().splitlines()
    assert len(rows) == 8 and json.loads(rows[1])["result"].startswith('{"tool"')


def test_budget_runs_out_and_the_planner_writes_a_report(tmp_path):
    planner = Scripted(
        [
            turn(("generate_images", {"n": 4})),
            turn(("train_detector", {"gen_run_ids": ["g1"]})),
            turn(("generate_images", {"n": 1}), text="Final: one training, 4 images."),
        ]
    )
    out, session = run(planner, loop.Budget(120, images=4, trainings=1, steps=3), tmp_path)
    assert out["stop"] == "budget" and out["trainings"] == 1
    assert out["report"] == "Final: one training, 4 images."
    assert "do not call any more tools" in planner.given[-1][1]
    assert [n for n, _ in session.calls] == ["generate_images", "train_detector"]


def test_refuse_by_time_and_trainings():
    b, s = loop.Budget(minutes=30, images=100, trainings=1), loop.Spent()
    assert "45 min" in loop.refuse(b, s, "train_detector", {})
    assert loop.refuse(b, s, "generate_images", {"n": 10}) is None  # 5 min
    assert "min are left" in loop.refuse(b, s, "generate_images", {"n": 100})
    assert loop.refuse(b, s, "judge_images", {"run_id": "x"}) is None
    s.trainings = 1
    assert "no training runs" in loop.refuse(loop.Budget(600, trainings=1), s, "train_detector", {})


def test_parse_qwen_tool_calls():
    qwen = pytest.importorskip("mlx_lm.tool_parsers.qwen3_coder")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "analyze_failures",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_id": {"type": "string"},
                        "class_name": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_images",
                "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
            },
        },
    ]
    out = (
        "Let me think.</think>\n\nI will look first.\n<tool_call>\n<function=analyze_failures>\n"
        "<parameter=model_id>\n''\n</parameter>\n<parameter=class_name>\nfire hydrant\n"
        "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=generate_images>\n"
        "<parameter=n>\n12\n</parameter>\n</function>\n</tool_call>"
    )
    text, calls = parse_qwen(out, qwen.parse_tool_call, tools)
    assert text == "I will look first."
    assert [(c.name, c.args) for c in calls] == [
        ("analyze_failures", {"model_id": "", "class_name": "fire hydrant"}),
        ("generate_images", {"n": 12}),
    ]
    _, bad = parse_qwen("<tool_call>\nno function here", qwen.parse_tool_call, tools)
    assert bad[0].name == "_invalid"


class FakeMessages:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def create(self, **kw):
        self.requests.append(kw)
        return self.responses.pop(0)


def message(content, stop="tool_use"):
    usage = NS(
        input_tokens=1000,
        output_tokens=200,
        cache_read_input_tokens=5000,
        cache_creation_input_tokens=0,
    )
    return NS(content=content, stop_reason=stop, usage=usage, model="claude-opus-5-5")


def test_claude_planner_keeps_the_raw_content_and_counts_cost():
    blocks = [
        NS(type="thinking", thinking=""),
        NS(type="text", text="Looking first."),
        NS(
            type="tool_use",
            id="tu1",
            name="analyze_failures",
            input={"model_id": "baseline", "class_name": "stop sign"},
        ),
    ]
    msgs = FakeMessages([message(blocks), message([NS(type="text", text="Done.")], "end_turn")])
    p = ClaudePlanner(client=NS(beta=NS(messages=msgs)))
    p.start(
        "system",
        "task",
        [{"name": "analyze_failures", "description": "d", "input_schema": {"type": "object"}}],
    )
    t = p.step()
    assert t.text == "Looking first." and t.calls[0].args["class_name"] == "stop sign"
    assert t.usd == pytest.approx(cost("claude-opus-5-5", 1000, 200, 5000, 0))
    assert p.messages[1] == {"role": "assistant", "content": blocks}  # unchanged, thinking kept
    req = msgs.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["output_config"] == {"effort": "high"}
    assert req["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in req["betas"]
    p.give([Result("tu1", "analyze_failures", '{"recall": 0.5}', False)], "Budget left: 9 min.")
    assert p.messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "tu1", "content": '{"recall": 0.5}'},
        {"type": "text", "text": "Budget left: 9 min."},
    ]
    assert p.step().stop == "end_turn"


def test_claude_planner_without_the_sdk_says_how_to_get_it(monkeypatch):
    import sys

    # the anthropic package is in neither the agent extra nor uv.lock (pyproject.toml)
    monkeypatch.setitem(sys.modules, "anthropic", None)  # as if it were not installed
    with pytest.raises(ImportError, match="needs the anthropic package.*uv pip install anthropic"):
        ClaudePlanner()


def test_server_side_budget_refuses_counts_and_logs(tmp_path):
    from mcp.server.mcpserver.exceptions import ToolError
    from PIL import Image

    from agentic_synth.agent.budget import Budget
    from agentic_synth.mcp_server import build_server
    from agentic_synth.tools import generate as gen

    class Backend:
        def generate(self, req):
            return Image.new("RGB", (req.width, req.height))

        def release(self):
            pass

    server = build_server(
        backend_factory=Backend,
        out_root=tmp_path,
        db_path=tmp_path / "t.duckdb",
        priors={"stop sign": [gen.Prior([0.4, 0.5, 0.5, 0.8], 640, 480)]},
        budget=Budget(minutes=60, images=3, trainings=0),
        log_calls=True,
    )

    def call(tool, args):
        return asyncio.run(server.call_tool(tool, args)).structured_content

    with pytest.raises(ToolError, match="over budget: only 3 generated images"):
        call("generate_images", {"class_name": "stop sign", "mode": "free", "n": 4})
    ok = call("generate_images", {"class_name": "stop sign", "mode": "free", "n": 3})
    assert ok["n_images"] == 3
    status = call("budget_status", {})
    assert status["images_left"] == 0 and status["trainings_left"] == 0
    assert status["minutes_left"] > 59  # the clock started at the first call, not at build time
    with pytest.raises(ToolError, match="no training runs"):
        call("train_detector", {"gen_run_ids": ["x"]})
    con = db.connect(tmp_path / "t.duckdb")
    rows = con.execute("SELECT name, is_error FROM agent_steps ORDER BY step").fetchall()
    con.close()
    assert rows == [("generate_images", True), ("generate_images", False), ("train_detector", True)]
