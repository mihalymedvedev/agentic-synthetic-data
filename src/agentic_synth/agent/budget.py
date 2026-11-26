"""The experiment budget: wall-clock minutes, generated images, training runs, planner dollars and
planner turns. Used by the agent loop (agent/loop.py) and, for planners outside it such as Claude
Code, by the MCP server itself (mcp_server.py --budget-*), so every planner gets the same rules:
a tool call that does not fit is refused with the reason, before it runs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

# rough cost of a tool call in seconds, to refuse a call that cannot finish in the time left
EST_S = {"generate_images": 30.0, "pseudo_label": 3.0, "judge_images": 8.0}  # per image
EST_FIXED_S = {"train_detector": 45 * 60.0, "evaluate": 120.0, "analyze_failures": 60.0}


@dataclass
class Budget:
    minutes: float = 240.0
    images: int = 120
    trainings: int = 3
    usd: float = 5.0
    steps: int = 40

    def text(self) -> str:
        return (f"{self.minutes:.0f} minutes, {self.images} generated images, "
                f"{self.trainings} training runs, ${self.usd:.2f} of planner tokens, "
                f"{self.steps} planner turns")  # fmt: skip


@dataclass
class Spent:
    started: float = field(default_factory=time.time)
    images: int = 0
    trainings: int = 0
    usd: float = 0.0
    steps: int = 0

    def minutes(self) -> float:
        return (time.time() - self.started) / 60

    def charge(self, name: str, args: dict) -> None:
        """Count a tool call that ran without an error."""
        if name == "generate_images":
            self.images += int(args.get("n", 0) or 0)
        elif name == "train_detector":
            self.trainings += 1


def refuse(b: Budget, s: Spent, name: str, args: dict) -> str | None:
    """Why a tool call does not fit the budget, or None."""
    left_s = (b.minutes - s.minutes()) * 60
    n = int(args.get("n", 0) or 0)
    if name == "generate_images" and n > b.images - s.images:
        return f"only {b.images - s.images} generated images are left in the budget"
    if name == "train_detector" and s.trainings >= b.trainings:
        return "no training runs are left in the budget"
    need = EST_FIXED_S.get(name, EST_S.get(name, 0.0) * max(n, 1))
    if name in ("pseudo_label", "judge_images"):
        need = 0.0  # cheap next to generation, and the images are already paid for
    if need > left_s:
        return f"it takes about {need / 60:.0f} min and only {max(left_s, 0) / 60:.0f} min are left"
    return None


def remaining(b: Budget, s: Spent, planner: bool = True) -> str:
    text = (f"Budget left: {max(b.minutes - s.minutes(), 0):.0f} min, "
            f"{b.images - s.images} images, {b.trainings - s.trainings} training runs")  # fmt: skip
    if planner:
        text += f", ${max(b.usd - s.usd, 0):.2f} of planner tokens, {b.steps - s.steps} turns"
    return text + "."


def exhausted(b: Budget, s: Spent) -> bool:
    """Hard stops. Used-up images or trainings are not one: labelling and judging what was
    generated still pay off, and calls that do not fit are refused anyway."""
    return s.minutes() >= b.minutes - 2 or s.usd >= b.usd or s.steps >= b.steps - 1
