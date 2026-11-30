"""Planners for the agent loop: Claude through the Anthropic API, or Qwen3.5 locally with mlx_lm.

Both keep their own conversation and expose the same three calls (start, step, give), so the
loop, its budgets and its logging are the same for either; the README compares the two. The
loop is written by hand rather than with the SDK's tool runner for that reason: one loop drives
both planners, and the tools run in another process, behind MCP.
"""

from __future__ import annotations

import gc
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from agentic_synth.config import hub_pin, load_registry

CLAUDE_MODEL = "claude-opus-5-5"
# $ per million tokens: input, output, cache read, cache write (5-minute TTL)
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20, 5.0)}


@dataclass
class Call:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Turn:
    text: str
    calls: list[Call]
    stop: str  # end_turn | tool_use | max_tokens | refusal
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float = 0.0
    model: str = ""


@dataclass
class Result:
    call_id: str
    name: str
    content: str
    is_error: bool = False


class Planner(Protocol):
    name: str
    model: str

    def start(self, system: str, task: str, tools: list[dict]) -> None:
        """tools: [{name, description, input_schema}] as the MCP server lists them."""
        ...

    def step(self) -> Turn: ...

    def give(self, results: list[Result], note: str = "") -> None:
        """Tool results for the last turn's calls, and a note from the loop (the budget)."""
        ...


def cost(model: str, inp: int, out: int, read: int, write: int) -> float:
    p = PRICES.get(model, PRICES[CLAUDE_MODEL])
    return (inp * p[0] + out * p[1] + read * p[2] + write * p[3]) / 1e6


@dataclass
class ClaudePlanner:
    """Claude Opus 5.5 with adaptive thinking (always on for this model) at high effort.

    The whole response content goes back into the history unchanged, as the model's thinking
    blocks must. A policy decline is retried on another model by the server (fallbacks
    "default"); if the chain still declines, the turn stops with "refusal" and so does the loop.
    """

    model: str = CLAUDE_MODEL
    effort: str = "high"
    max_tokens: int = 16000
    client: Any = None
    name: str = "claude"
    messages: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.client is None:
            try:
                import anthropic
            except ImportError as e:  # in neither the agent extra nor uv.lock (pyproject.toml)
                raise ImportError(
                    "the Claude planner needs the anthropic package, which this "
                    "project does not install: uv pip install anthropic"
                ) from e
            self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile

    def start(self, system: str, task: str, tools: list[dict]) -> None:
        self.system = system
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in tools
        ]
        self.messages = [{"role": "user", "content": task}]

    def step(self) -> Turn:
        r = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # the history is a growing, stable prefix
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        self.messages.append({"role": "assistant", "content": r.content})
        u = r.usage
        read = getattr(u, "cache_read_input_tokens", 0) or 0
        write = getattr(u, "cache_creation_input_tokens", 0) or 0
        return Turn(
            text="\n".join(b.text for b in r.content if b.type == "text").strip(),
            calls=[Call(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"],
            stop=r.stop_reason,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=read,
            cache_write_tokens=write,
            model=r.model,
            usd=cost(r.model, u.input_tokens, u.output_tokens, read, write),
        )

    def give(self, results: list[Result], note: str = "") -> None:
        content: list[dict] = [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content}
            | ({"is_error": True} if r.is_error else {})
            for r in results
        ]
        if note:
            content.append({"type": "text", "text": note})
        self.messages.append({"role": "user", "content": content})


_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)


def parse_qwen(out: str, parser, tools: list[dict]) -> tuple[str, list[Call]]:
    """Visible text and tool calls of a Qwen3.5 answer (<tool_call><function=...> blocks)."""
    body = out.split("</think>")[-1]
    text = _TOOL_CALL.sub("", body).strip()
    calls = []
    for block in _TOOL_CALL.findall(body):
        cid = f"call_{uuid.uuid4().hex[:8]}"
        try:
            c = parser(block.strip(), tools)
        except ValueError:  # cut off or malformed: hand it back as an error to fix
            calls.append(Call(cid, "_invalid", {"raw": block.strip()[:500]}))
            continue
        # the model sometimes writes an empty string as two quotes
        args = {k: "" if v in ("''", '""') else v for k, v in c["arguments"].items()}
        calls.append(Call(cid, c["name"], args))
    return text, calls


@dataclass
class LocalPlanner:
    """Qwen3.5-9B (4 bit, the judge's model) with mlx_lm, text only, thinking on.

    The model is loaded for every step and freed afterwards (about 4 s), so the generators and
    the judge in the MCP server have the memory while the tools run.
    """

    repo: str = ""
    max_tokens: int = 6000
    think: bool = True
    name: str = "local"
    messages: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.repo = self.repo or load_registry()["vlm"]["judge"]["hf_repo"]
        self.model = self.repo

    def start(self, system: str, task: str, tools: list[dict]) -> None:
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
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]

    def generate(self) -> tuple[str, int, int, Any]:
        import mlx.core as mx
        from mlx_lm import generate, load

        model, tok = load(self.repo, **hub_pin(self.repo))
        prompt = tok.apply_chat_template(
            self.messages,
            tools=self.tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.think,
        )
        out = generate(model, tok, prompt, max_tokens=self.max_tokens, verbose=False)
        n_in, n_out, parser = len(tok.encode(prompt)), len(tok.encode(out)), tok.tool_parser
        del model, tok
        gc.collect()
        mx.clear_cache()
        return out, n_in, n_out, parser

    def step(self) -> Turn:
        out, n_in, n_out, parser = self.generate()
        text, calls = parse_qwen(out, parser, self.tools)
        stop = "tool_use" if calls else ("max_tokens" if n_out >= self.max_tokens else "end_turn")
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
        return Turn(text, calls, stop, n_in, n_out, model=self.repo)

    def give(self, results: list[Result], note: str = "") -> None:
        for r in results:
            self.messages.append(
                {"role": "tool", "tool_call_id": r.call_id, "name": r.name, "content": r.content}
            )
        if note:
            self.messages.append({"role": "user", "content": note})
