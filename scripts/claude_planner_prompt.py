"""The task for Claude Code as the planner: the agent loop's system prompt and task, for a Claude
Code session that has the MCP server of configs/claude_planner.mcp.json (budget in the server).

Usage: uv run python scripts/claude_planner_prompt.py > prompts/claude_planner.md
"""

from agentic_synth.agent.budget import Budget
from agentic_synth.agent.loop import SYSTEM

BUDGET = Budget(minutes=210, images=120, trainings=3)
TASK = "Improve the detector on fire hydrant, stop sign and parking meter."

budget_text = (f"{BUDGET.minutes:.0f} minutes, {BUDGET.images} generated images, "
               f"{BUDGET.trainings} training runs")  # fmt: skip
system = SYSTEM.format(n_shot=20, budget=budget_text).replace(
    "After every turn you get the budget that is left; a tool call that does not fit is refused.",
    "budget_status tells you what is left; the server refuses a tool call that does not fit.",
)
print(f"""{system}

Work only through the agentic-synth MCP tools: do not read or change files, and do not run \
commands. The current best model is the baseline (model_id "baseline").

Task: {TASK}""")
