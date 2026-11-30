"""The data agent with a local model: Qwen3.5-9B (4 bit, MLX, the judge's model) drives the
asd-improve tools, with the same task, prompt, budget and tools as the Claude Code sessions.

- **Images:** the model sees the failure and image sheets (mlx-vlm), as Claude Code did. The
  last IMAGES_KEPT images stay in the prompt; older ones become a one-line note, so the prompt
  stays bounded.
- **Thinking** is on. The history keeps each answer's visible text and tool calls; the chat
  template drops earlier thinking, as Qwen expects.
- **Memory:** the model is loaded for every step and freed afterwards, so the generator and the
  detector training have the memory while their jobs run.
- **Stopping:** the run ends when the model calls submit_final. An answer without a tool call
  gets a reminder to carry on; after MAX_NUDGES of those in a row, or MAX_STEPS steps, or
  MAX_HOURS, the run ends without a submission.

Usage: uv run python -m agentic_synth.improve.qwen_agent --arm q1
       ... --arm q1 --root runs/rounds --rounds 5 --prompt prompts/rounds_agent.md
Writes runs/improve/<arm>/agent.jsonl: every step's thinking, text, tool calls, tokens and time.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import sys
import time
from pathlib import Path

from agentic_synth.agent.planners import parse_qwen
from agentic_synth.config import REPO_ROOT, hub_pin, load_registry
from agentic_synth.improve.jobs import IMPROVE_DIR

PROMPT = REPO_ROOT / "prompts" / "improve_agent.md"
SYSTEM = (
    "You work on your own, through the tools below. Nobody reads your messages or answers "
    "questions before you call submit_final."
)
NUDGE = (
    "No tool was called. Nobody reads messages before submit_final: carry on with the tools, "
    "and when the work is done, call submit_final with your model and your report."
)
CUT = (
    "Your last answer ran out of tokens before it called a tool. Keep your reasoning shorter "
    "and act: call the next tool."
)
IMAGES_KEPT = 3
MAX_TOKENS = 8192
MAX_STEPS = 200
MAX_NUDGES = 6
MAX_HOURS = 6.0
MAX_RESULT_CHARS = 20000
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}  # Qwen's thinking-mode settings


def parse_answer(out: str, tools: list[dict]) -> tuple[str, str, list, bool]:
    """Thinking, visible text, tool calls, and whether the thinking was closed. The model
    sometimes calls a tool before it closes its thinking: such a call counts."""
    from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

    closed = "</think>" in out
    thinking = out.split("</think>")[0] if closed else out.split("<tool_call>")[0]
    text, calls = parse_qwen(out, parse_tool_call, tools)
    return thinking.strip(), text if closed else "", calls, closed


class Qwen:
    """Chat history in the Hugging Face format, with images as files."""

    def __init__(self, tools: list[dict], task: str, repo: str = "") -> None:
        self.repo = repo or load_registry()["vlm"]["judge"]["hf_repo"]
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]
        self.messages: list[dict] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": task},
        ]
        self.images: list[str] = []  # in the order of the {"type": "image"} items

    def prompt(self) -> tuple[list[dict], list[str]]:
        """The messages with only the last IMAGES_KEPT images; the others become a note."""
        keep = set(range(max(0, len(self.images) - IMAGES_KEPT), len(self.images)))
        out, shown, k = [], [], 0
        for m in self.messages:
            if isinstance(m.get("content"), list):
                items = []
                for it in m["content"]:
                    if it.get("type") == "image":
                        if k in keep:
                            items.append({"type": "image"})
                            shown.append(self.images[k])
                        else:
                            items.append({"type": "text", "text": "[image no longer shown]"})
                        k += 1
                    else:
                        items.append(it)
                m = m | {"content": items}
            out.append(m)
        return out, shown

    def step(self) -> dict:
        import mlx.core as mx
        from mlx_vlm import generate, load

        t0 = time.time()
        model, proc = load(self.repo, **hub_pin(self.repo))
        messages, images = self.prompt()
        prompt = proc.apply_chat_template(
            messages,
            tools=self.tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        r = generate(
            model,
            proc,
            prompt,
            image=images or None,
            max_tokens=MAX_TOKENS,
            verbose=False,
            **SAMPLING,
        )
        out = getattr(r, "text", r)
        stats = {
            "prompt_tokens": getattr(r, "prompt_tokens", 0),
            "output_tokens": getattr(r, "generation_tokens", 0),
            "peak_gb": round(getattr(r, "peak_memory", 0) or 0, 1),
            "images": len(images),
        }
        del model, proc
        gc.collect()
        mx.clear_cache()
        thinking, text, calls, closed = parse_answer(out, self.tools)
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.args},
                    }
                    for c in calls
                ],
            }
        )
        cut = stats["output_tokens"] >= MAX_TOKENS or (not closed and not calls)
        return {
            "thinking": thinking,
            "text": text,
            "calls": calls,
            "cut": cut,
            "seconds": round(time.time() - t0, 1),
        } | stats

    def tool_result(self, call_id: str, name: str, text: str, images: list[str]) -> None:
        content: str | list[dict] = text
        if images:
            content = [{"type": "text", "text": text}] + [{"type": "image"} for _ in images]
            self.images += images
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}
        )

    def user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


async def run(arm: str, root: Path, server_args: list[str], prompt: Path = PROMPT) -> dict:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    d = root / arm
    img_dir = d / "qwen_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    log_path = d / "agent.jsonl"
    task = prompt.read_text().replace("{ARM}", arm)
    server = StdioServerParameters(
        command=sys.executable,
        cwd=REPO_ROOT,
        args=["-m", "agentic_synth.improve.server", "--root", str(root), *server_args],
    )
    t_start = time.time()

    def log(row: dict) -> None:
        with log_path.open("a") as f:
            f.write(json.dumps({"t": time.time()} | row, default=str) + "\n")

    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in listed.tools
        ]
        q = Qwen(tools, task)
        steps = nudges = n_img = 0
        stop = "steps"
        while steps < MAX_STEPS:
            if time.time() - t_start > MAX_HOURS * 3600:
                stop = "hours"
                break
            st = await asyncio.to_thread(q.step)
            steps += 1
            calls = st.pop("calls")
            log(
                {
                    "step": steps,
                    "kind": "model",
                    **st,
                    "calls": [{"name": c.name, "args": c.args} for c in calls],
                }
            )
            names = [c.name for c in calls]
            print(
                f"[qwen {arm}] step {steps}: {st['seconds']} s, {st['prompt_tokens']} in, "
                f"{st['output_tokens']} out, calls {names}",
                flush=True,
            )
            if not calls:
                nudges += 1
                if nudges > MAX_NUDGES:
                    stop = "no tool calls"
                    break
                q.user(CUT if st["cut"] else NUDGE)
                continue
            nudges = 0
            for c in calls:
                t0 = time.time()
                images: list[str] = []
                if c.name == "_invalid":
                    text, err = f"Malformed tool call, not run: {c.args.get('raw', '')}", True
                else:
                    try:
                        res = await session.call_tool(c.name, c.args, read_timeout_seconds=3600)
                        parts = []
                        for item in res.content or []:
                            if getattr(item, "type", "") == "image":
                                n_img += 1
                                p = img_dir / f"{n_img:03d}_{c.name}.png"
                                p.write_bytes(base64.b64decode(item.data))
                                images.append(str(p))
                            elif getattr(item, "text", None):
                                parts.append(item.text)
                        text, err = "\n".join(parts), bool(getattr(res, "is_error", False))
                    except Exception as e:  # noqa: BLE001 - a transport error goes back to the model
                        text, err = f"{type(e).__name__}: {e}", True
                if len(text) > MAX_RESULT_CHARS:
                    text = text[:MAX_RESULT_CHARS] + " ...[cut]"
                q.tool_result(c.id, c.name, ("Error: " if err else "") + text, images)
                log(
                    {
                        "step": steps,
                        "kind": "tool",
                        "name": c.name,
                        "args": c.args,
                        "error": err,
                        "result": text[:4000],
                        "images": images,
                        "seconds": round(time.time() - t0, 1),
                    }
                )
            if (d / "final.json").exists():
                stop = "submitted"
                break
    summary = {
        "arm": arm,
        "model": q.repo,
        "stop": stop,
        "steps": steps,
        "hours": round((time.time() - t_start) / 3600, 2),
    }
    log({"kind": "end"} | summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", required=True)
    p.add_argument("--root", type=Path, default=IMPROVE_DIR)
    p.add_argument("--budget-images", default="150")
    p.add_argument("--budget-trainings", default="4")
    p.add_argument("--iters", default="", help="optimizer steps per training (smoke tests)")
    p.add_argument("--rounds", default="", help="round-based run: the number of rounds")
    p.add_argument("--round-images", default="30")
    p.add_argument("--prompt", type=Path, default=PROMPT)
    args = p.parse_args(argv)
    server_args = ["--budget-images", args.budget_images,
                   "--budget-trainings", args.budget_trainings, "--arms", args.arm]  # fmt: skip
    if args.iters:
        server_args += ["--iters", args.iters]
    if args.rounds:
        server_args += ["--rounds", args.rounds, "--round-images", args.round_images]
    summary = asyncio.run(run(args.arm, args.root, server_args, args.prompt))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
