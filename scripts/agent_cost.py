"""What each agent run cost in time and tokens, from evidence/ -> reports/agent_cost.md.

Reads evidence/runs/*/*/manifest.json (written by scripts/export_evidence.py), so it runs on a
clone. Claude Code's numbers are the session's own totals; Qwen's come from the agent loop's log.

Usage: uv run python scripts/agent_cost.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from agentic_synth.config import run_registry

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "evidence" / "runs"
OUT = REPO / "reports" / "agent_cost.md"

RUNS = run_registry().runs  # Experiment B's data-agent runs (configs/runs.toml)
CLAUDE = [
    "agent/claude_planner",
    "agent/claude_planner_v3",
    "tune/agent",
    *(r.path for r in RUNS if r.agent == "claude"),
]
QWEN = [r.path for r in RUNS if r.agent == "qwen"]
WORKFLOW = [r.path for r in RUNS if r.agent == "workflow"]


def load(run: str) -> dict:
    return json.loads((EVIDENCE / run / "manifest.json").read_text())


def hours(a: str, b: str) -> float:
    f = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(b, f) - datetime.strptime(a, f)).total_seconds() / 3600


def k(n: int) -> str:
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.1f} k"


def main() -> None:
    lines = [
        "# Agent runs: time and tokens",
        "",
        "Written by `scripts/agent_cost.py` from `evidence/runs/*/*/manifest.json`.",
        "",
        "## Claude Code (Opus 5.5), one desktop app session per run",
        "",
        "The token numbers are each session's own totals record. `$ at API prices` is Claude",
        "Code's estimate for the same tokens at API prices: the runs used a Claude subscription,",
        "so nothing was billed. Output tokens include the thinking tokens.",
        "",
        "| run | what | hours working | hours open | model calls | output tokens (thinking)"
        " | cache read | cache write | model minutes | $ at API prices |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    total = 0.0
    for run in CLAUDE:
        m = load(run)
        s = m["session"]
        if "working_hours" in m:
            work, open_ = f"{m['working_hours']:.1f}", f"{m['hours']:.1f}"
        else:  # experiment A: no MCP call log here, so the session's first to last message
            work = open_ = f"{hours(s['first_message_utc'], s['last_message_utc']):.1f}"
        total += s["usd_at_api_prices"]
        lines.append(
            f"| `{run}` | {m['experiment']} | {work} | {open_} | {s['api_calls']}"
            f" | {s['output_tokens']:,} ({s['thinking_tokens']:,}) | {k(s['cache_read_tokens'])}"
            f" | {k(s['cache_write_tokens'])} | {s['api_minutes']:.1f}"
            f" | {s['usd_at_api_prices']:.2f} |"
        )
    lines += [
        "",
        f"All seven: ${total:.2f} at API prices.",
        "",
        "- **Hours working:** from the moment the run's task opened to its last tool call. The",
        "  queue opens one run at a time, because the runs share the Mac's GPU. Until then the",
        '  session waits in `get_task`, which answers "not open yet". **Hours open** include that',
        "  wait.",
        "- **Most of the working time is the agent waiting for its tools,** mostly for trainings",
        "  of about 18 minutes each. The model itself ran for 4 to 8 minutes per session.",
        "",
        "## Qwen3.5-9B 4-bit, this repo's agent loop on the same Mac",
        "",
        "| run | what | hours | model steps | prompt tokens | output tokens | model hours"
        " | peak memory | stop |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in QWEN:
        m = load(run)
        p = m["planner"]
        lines.append(
            f"| `{run}` | {m['experiment']} | {m['working_hours']:.1f} | {p['steps']}"
            f" | {p['prompt_tokens']:,} | {p['output_tokens']:,} | {p['model_hours']:.2f}"
            f" | {p['peak_memory_gb']:.1f} GB | {p['stop']} |"
        )
    lines += [
        "",
        "Each step loads the model and reads the whole conversation so far as its prompt",
        "(`src/agentic_synth/improve/qwen_agent.py`), so the prompt tokens add up over the steps;",
        "nothing is cached between steps. The model is unloaded between steps to leave the memory",
        "to the trainings.",
        "",
        "## Workflow mode: fixed code calls the tools, Qwen3.5-9B writes the image sets",
        "",
        "| run | what | hours | rounds | planner answers | sent back by the plan check"
        " | model hours |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in WORKFLOW:
        m = load(run)
        p = m["planner"]
        lines.append(
            f"| `{run}` | {m['experiment']} | {m['working_hours']:.1f} | {p['rounds_planned']}"
            f" | {p['answers']} | {p['answers_sent_back']} | {p['model_hours']:.2f} |"
        )
    lines += [
        "",
        "The planner runs once per round in its own process (`src/agentic_synth/improve/",
        "workflow.py`): it loads the model, reads that round's prompt and the failure sheets, and",
        "answers with the round's image sets. An answer that generate_images would refuse goes",
        "back with the reason. Model hours: the time between a round's last show_failures call",
        "and its first generate_images call, from `calls.jsonl`; it includes loading the model.",
        "",
    ]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
