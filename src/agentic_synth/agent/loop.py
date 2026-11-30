"""The agent loop: a planner calls the MCP server's tools until the job is done or the budget is.

The loop starts the MCP server (src/agentic_synth/mcp_server.py) as a child process over stdio,
lists its tools and hands them to the planner. Every tool call is checked against the budget
before it runs: wall-clock minutes, generated images, training runs, planner dollars and planner
turns. A call that does not fit comes back to the planner as an error saying what is left, and
after every turn the planner is told the remaining budget. When the budget runs out, the planner
gets one last turn, without tools, to write its report. Stop reasons: done (the planner stopped
calling tools), budget, steps, refusal, max_tokens.

Every planner turn and tool call goes to DuckDB (agent_steps; one agent_runs row per run) and to
runs/agent/<run_id>.jsonl with the full tool results. The loop only opens the database between
tool calls: the server writes to the same file while a tool runs.

Usage:
  uv run asd-agent --planner local --class "fire hydrant" --minutes 240 --images 120 --trainings 3
  uv run asd-agent --planner claude ...     # needs ANTHROPIC_API_KEY or an `ant auth login` profile
                                            # and `uv pip install anthropic` (not in uv.lock)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from agentic_synth import db
from agentic_synth.agent.budget import Budget, Spent, exhausted, refuse, remaining
from agentic_synth.agent.planners import ClaudePlanner, LocalPlanner, Planner, Result, Turn
from agentic_synth.config import DB_PATH, REPO_ROOT, RUNS_DIR

AGENT_DIR = RUNS_DIR / "agent"
MAX_RESULT_CHARS = 20000

SYSTEM = """\
You run an experiment: improve a few-shot object detector (YOLO26n, trained on {n_shot} real \
images per class) on rare COCO classes with synthetic images, using the tools of an MCP server. \
Every model runs locally on one Mac, so images and training runs are expensive.

A round usually looks like this: analyze_failures on the current best model to see which \
conditions it misses (the slices with the lowest recall, and words for them); generate_images \
with scenes that target those conditions; pseudo_label and judge_images on that run; then \
train_detector on the judged runs you want in the training set (all images that passed in them \
are used) and compare with the baseline. Changes smaller than baseline_seed_spread are noise. \
Earlier runs stay usable, so a new training can combine old and new runs.

What earlier experiments on this setup measured (use it to plan):
- free mode: about 25 s per image and 85% pass the judge; the most AP per GPU hour. It cannot \
make an object small: words like "far away" are ignored, the objects come out large.
- layout mode: about 32 s per image and about 50% pass. The only mode that sets the object's \
size: use size="small" for small, distant objects. Scene words do not change a box.
- insert mode: about 60 s per image, about 30% pass, often an implausible placement. Avoid it.
- More judged images helped in every run (7 to 136 images, each step better), so use the image \
budget; do not stop while images and time are left.
- Generate for the conditions the model misses (the lowest-recall slices of analyze_failures, \
for each class), in about their share of the real objects. In COCO many of these objects are \
small and far away (half of the parking meters). Large, clear, close-up objects the model \
already finds add little, and too many of them hurt: a model trained on close-up parking \
meters got worse on the real test set.
- A training takes about 25 minutes. A good plan: generate and judge for the weak slices of \
every class first, then train once on all judged runs, then analyse the new model, generate \
for what it still misses, and train again on everything.

Budget for the whole experiment: {budget}. After every turn you get the budget that is left; a \
tool call that does not fit is refused. When the budget is used up, or further rounds are \
unlikely to help, stop calling tools and write a short report: what you tried, what the D_dev \
numbers showed, and what you would try next."""


def tool_text(res) -> tuple[str, bool]:
    """A CallToolResult as text for the planner: the structured result as compact JSON."""
    if getattr(res, "structured_content", None):
        text = json.dumps(res.structured_content, separators=(",", ":"))
    else:
        text = "\n".join(getattr(c, "text", "") for c in res.content or [])
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...[cut]"
    return text, bool(getattr(res, "is_error", False))


class Log:
    """agent_steps rows and a JSONL transcript; the database is opened only for each write."""

    def __init__(self, db_path, run_id: str, out_dir: Path = AGENT_DIR):
        self.db_path, self.run_id = db_path, run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = out_dir / f"{run_id}.jsonl"

    def write(self, row: dict) -> None:
        with self.jsonl.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        con = db.connect(self.db_path)
        try:
            db.insert_agent_step(con, self.run_id, row)
        finally:
            con.close()


async def run_agent(
    planner: Planner,
    task: str,
    budget: Budget,
    session,
    db_path=DB_PATH,
    n_shot: int = 20,
    out_dir: Path = AGENT_DIR,
) -> dict:
    """Drive one experiment over an initialised MCP ClientSession."""
    con = db.connect(db_path)
    run_id = db.new_run(
        con,
        "agent",
        {"planner": planner.name, "model": planner.model, "task": task, "budget": asdict(budget)},
    )
    con.close()
    log, spent = Log(db_path, run_id, out_dir), Spent()
    listed = await session.list_tools()
    tools = [
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
        for t in listed.tools
    ]
    planner.start(SYSTEM.format(n_shot=n_shot, budget=budget.text()), task, tools)
    stop, report = "steps", ""

    def record(turn: Turn) -> None:
        spent.steps += 1
        spent.usd += turn.usd
        log.write(
            {
                "step": spent.steps,
                "kind": "plan",
                "name": planner.name,
                "text": turn.text,
                "args": [asdict(c) for c in turn.calls],
                "stop": turn.stop,
                "input_tokens": turn.input_tokens,
                "output_tokens": turn.output_tokens,
                "cache_read_tokens": turn.cache_read_tokens,
                "usd": turn.usd,
                "minutes": spent.minutes(),
            }
        )

    while True:
        turn = await asyncio.to_thread(planner.step)
        record(turn)
        report = turn.text or report
        if turn.stop in ("refusal", "max_tokens") and not turn.calls:
            stop = turn.stop
            break
        if not turn.calls:
            stop = "done"
            break
        results = []
        for c in turn.calls:
            t0 = time.time()
            why = (
                "unknown tool (malformed call)"
                if c.name == "_invalid"
                else refuse(budget, spent, c.name, c.args)
            )
            if why:
                results.append(Result(c.id, c.name, f"Not run: {why}.", True))
            else:
                try:
                    res = await session.call_tool(c.name, c.args, read_timeout_seconds=3 * 3600)
                    text, is_error = tool_text(res)
                except Exception as e:  # noqa: BLE001 - a transport error goes back to the planner
                    text, is_error = f"{type(e).__name__}: {e}", True
                results.append(Result(c.id, c.name, text, is_error))
                if not is_error:
                    spent.charge(c.name, c.args)
            r = results[-1]
            log.write(
                {
                    "step": spent.steps,
                    "kind": "tool",
                    "name": c.name,
                    "args": c.args,
                    "result": r.content,
                    "is_error": r.is_error,
                    "seconds": round(time.time() - t0, 1),
                    "minutes": spent.minutes(),
                }
            )
        if exhausted(budget, spent):
            planner.give(
                results,
                remaining(budget, spent) + " The budget is used up: do not "
                "call any more tools; write your final report now.",
            )
            turn = await asyncio.to_thread(planner.step)
            record(turn)
            report, stop = turn.text or report, "budget"
            break
        planner.give(results, remaining(budget, spent))
    summary = {
        "run_id": run_id,
        "planner": planner.name,
        "model": planner.model,
        "stop": stop,
        "steps": spent.steps,
        "minutes": round(spent.minutes(), 1),
        "images": spent.images,
        "trainings": spent.trainings,
        "usd": round(spent.usd, 4),
        "report": report,
    }
    con = db.connect(db_path)
    try:
        db.insert_agent_run(con, summary)
    finally:
        con.close()
    log.jsonl.with_suffix(".report.md").write_text(report + "\n")
    return summary


async def main_async(args: argparse.Namespace) -> dict:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    planner = LocalPlanner() if args.planner == "local" else ClaudePlanner(effort=args.effort)
    budget = Budget(args.minutes, args.images, args.trainings, args.usd, args.steps)
    task = (
        f"Improve the detector on {args.class_name}. The current best model is the baseline "
        f'(model_id "baseline"). {args.note}'
    ).strip()
    server = StdioServerParameters(
        command=sys.executable, cwd=REPO_ROOT,
        args=["-m", "agentic_synth.mcp_server", "--n-shot", str(args.n_shot),
              "--data-seed", str(args.data_seed)],
    )  # fmt: skip
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await run_agent(planner, task, budget, session, DB_PATH, args.n_shot)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the agent: a planner with the MCP tools.")
    p.add_argument("--planner", choices=["local", "claude"], default="local")
    p.add_argument("--effort", default="high", help="Claude effort: low|medium|high|xhigh|max")
    p.add_argument("--class", dest="class_name", default="fire hydrant")
    p.add_argument("--note", default="", help="extra words for the task")
    p.add_argument("--minutes", type=float, default=240)
    p.add_argument("--images", type=int, default=120)
    p.add_argument("--trainings", type=int, default=3)
    p.add_argument("--usd", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--n-shot", type=int, default=20)
    p.add_argument("--data-seed", type=int, default=0)
    summary = asyncio.run(main_async(p.parse_args(argv)))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
