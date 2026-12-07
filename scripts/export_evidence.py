"""Copy the agent runs' logs into evidence/, with local paths made relative.

The experiments write under runs/, which is not in git: it holds images, weights and the
database. This script copies the small text files that show what each agent did, and what came
of it, into evidence/runs/ in the same layout, so that a clone can check the reports against
them (evidence/README.md):

  calls.jsonl         every tool call the MCP server received: arguments, result, time
  agent.jsonl         the local Qwen planner's turns: its thinking, text and token counts
  final.json          what the agent submitted
  report.md           the agent's own report (in workflow mode, the code's note)
  <job>/spec.json, result.json, kept.txt
                      each generation and training job, as the worker saw it
  workflow/           a workflow-mode run's own record (improve/workflow.py): its rounds, and
                      for each round the prompt's text, the planner's answers and the plan
  blind/naming_r<k>.json
                      a blind run's look step, round k: what Qwen3.5-9B called each false-alarm
                      photo, next to the kind Open Images gives the photo
  final/, reference/, roundtest/, random/
                      the trainings outside the agent and their scores (spec.json, result.json)
  bears/*.json        the hand-made arms of experiment B (controls)
  reinfer/curves.json false alarms and misses at every threshold, per model (reinfer_test.py)
  val_metrics/summary.json  P, R, mAP50, mAP50-95 and the confusion matrix (val_metrics.py)
  agent/              experiment A's local planner logs and both planners' reports
  rounds_invalid/     a run that was discarded and is in no report (DISCARDED): its tool calls
                      and its jobs
  manifest.json       per agent run: who ran it, how, for how long, and its token totals

Not copied: images, labels, predictions, worker logs, weights, the DuckDB file, the image sheets
the agents were shown (they show dataset photos), and the Claude Code session transcripts. For a
Claude Code run, manifest.json carries the session's totals instead (tokens, durations, tool
names), read from the transcript's metadata, never from its text.

Every copied file has this repo's absolute path replaced by a relative one. The script fails if
an output still holds a home-directory path, a path through this repo's folder, the user name
or an e-mail address, or if evidence/ grows past 9 MB. It is meant to run on the machine that
ran the experiments.

Usage: uv run python scripts/export_evidence.py [--sessions DIR]
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from agentic_synth.config import AgentRun, run_registry

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
OUT = REPO / "evidence" / "runs"
MAX_BYTES = 11_000_000  # 3 MB before the 15 later runs (5 MB), 9.6 MB with the six of 2026-12-02


MODE_TEXT = {
    "free": "data agent, free",
    "rounds": "data agent, in rounds",
    "workflow": "workflow mode, in rounds",
    "open": "workflow mode, open loop of one round",
}


def experiment(r: AgentRun) -> str:
    """A data-agent run's line in its manifest: "B data agent, in rounds, image check v2"; for
    the later workflow runs with ", blind discovery" and ", stop rule v2" where they apply."""
    text = f"B {MODE_TEXT[r.mode]}" + (f", image check v{r.check}" if r.check > 1 else "")
    return (
        text + (", blind discovery" if r.blind else "") + (", stop rule v2" if r.stop == 2 else "")
    )


# run -> (what it is, who ran it): the data agent's runs (configs/runs.toml), the free ones
# first, then the later workflow runs (reports/blind.md: listed = false, then the blind ones),
# and the training supervisor
REGISTRY = run_registry()
DATA_AGENT_RUNS = [
    *sorted(REGISTRY.runs, key=lambda r: r.folder),
    *REGISTRY.unlisted,
    *REGISTRY.blind,
]
AGENT_RUNS = {r.path: (experiment(r), r.agent) for r in DATA_AGENT_RUNS}
AGENT_RUNS["tune/agent"] = ("B training supervisor", "claude")
# Experiment A's Claude Code planners logged their tool calls to the local DuckDB file only;
# their evidence here is the report they wrote and the session totals.
A_CLAUDE_RUNS = {
    "agent/claude_planner": ("A planning agent", "claude_planner_report.md"),
    "agent/claude_planner_v3": ("A planning agent, v3", "claude_planner_v3_report.md"),
}
# Claude Code session of each run (desktop app, one session per run).
SESSIONS = {
    "improve/a1": "9de20825-4f0a-4a94-8fd6-773857026b06",
    "improve/a2": "22d7aa7c-92dd-4d80-82d6-e8aa0c20387d",
    "rounds/c1": "45fcf871-5c8e-4f95-a2e6-6b189349bda7",
    "rounds/c2": "8b3122b7-2787-44b4-b1f9-5137d1bb81bc",
    "tune/agent": "c7e31a2a-2ff6-4b11-9c5d-47e01c13234d",
    "agent/claude_planner": "2995b6b5-7633-47c1-8bce-61ec858ec99d",
    "agent/claude_planner_v3": "9faa274d-dde9-49f1-9240-a6ce326465d0",
}
# A run that is in no report, published so that it can be read: Qwen's first try at its run 1
# in rounds, on 2026-11-17. The harness had started the server with a relative jobs folder,
# which doubled the path in every training's data file (improve/jobs.py: Arm resolves it now).
# All four of its trainings failed on that, and it submitted nothing. The run was started
# again as rounds/q1.
DISCARDED = {
    "rounds_invalid/q1_relative_root": (
        "B data agent, in rounds: Qwen3.5-9B's first try at run 1, discarded",
        "The harness started the server with a relative jobs folder, which doubled the path "
        "in each training's data file: all four trainings failed, and nothing was submitted. "
        "Started again, with the folder fixed, as rounds/q1. In no report.",
    ),
}
RUN_FILES = ("calls.jsonl", "agent.jsonl", "final.json", "report.md")
JOB_FILES = ("spec.json", "result.json", "kept.txt")
# not the image sheets (dataset photos) or the list of their paths. namer.jsonl: the planner's
# answers where the plan check asked it about a caption's animal; attempt*/: a round's earlier
# start that gave no plan (b1's round 1), with a note
WORKFLOW_FILES = ("rounds.json", "submitted.txt", "r*/prompt.txt", "r*/planner_raw_*.txt",
                  "r*/plan.json", "r*/jobs.json", "r*/namer.jsonl",
                  "r*/attempt*/*.txt")  # fmt: skip
BLIND_FILES = ("naming_r*.json",)  # not shown.jsonl: the same photos and kinds, per tool call
SCORED = ("final", "reference", "roundtest", "random")
MODEL = "claude-opus-5-5"


def sanitize(text: str) -> tuple[str, int]:
    """This repo's absolute path -> relative; the home directory -> ~. Returns (text, count).
    A text that was cut off in the middle of the repo's path, as the tail of a traceback is,
    starts with the rest of the path: that goes too."""
    n = 0
    for old, new in ((f"{REPO}/", ""), (str(REPO), "."), (str(Path.home()), "~")):
        n += text.count(old)
        text = text.replace(old, new)
    parent = str(REPO.parent)
    for k in range(1, len(parent)):  # the longest rest first
        text, cut = re.subn(r'(?<=["\s])' + re.escape(f"{parent[k:]}/{REPO.name}/"), "", text)
        n += cut
    return text, n


def copy(src: Path, files: dict) -> None:
    rel = src.relative_to(RUNS)
    text, n = sanitize(src.read_text())
    dst = OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    files[str(rel)] = {"bytes": len(text.encode()), "paths_made_relative": n}


def utc(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def calls_summary(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    t0, t1 = min(r["t"] for r in rows), max(r["t"] for r in rows)
    tools = Counter(r["tool"] for r in rows)
    # The queue opens one run at a time; until then get_task answers "not open yet". The run's
    # working time starts when get_task first returned the task.
    opened = next(
        (
            r["t"] + r["seconds"]
            for r in sorted(rows, key=lambda r: r["t"])
            if r["tool"] == "get_task" and not r.get("error") and r["result"].startswith("# Task")
        ),
        t0,
    )
    return {
        "started_utc": utc(t0),
        "task_opened_utc": utc(opened),
        "ended_utc": utc(t1),
        "hours": round((t1 - t0) / 3600, 2),
        "working_hours": round((t1 - opened) / 3600, 2),
        "tool_calls": len(rows),
        "tool_errors": sum(1 for r in rows if r.get("error")),
        "tools": dict(tools.most_common()),
        "_end": t1,
    }


def planner_summary(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = [r for r in rows if r.get("kind") == "model"]
    end = next((r for r in rows if r.get("kind") == "end"), {})
    return {
        "model": end.get("model"),
        "steps": len(steps),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in steps),
        "output_tokens": sum(r.get("output_tokens", 0) for r in steps),
        "model_hours": round(sum(r.get("seconds", 0) for r in steps) / 3600, 2),
        "peak_memory_gb": max((r.get("peak_gb", 0) for r in steps), default=0),
        "stop": end.get("stop"),
    }


def workflow_summary(d: Path) -> dict:
    """A workflow-mode run's planner: its answers per round, and its time. The planner runs
    between a round's last show_failures call and its first generate_images call."""
    rows = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
    rows.sort(key=lambda r: r["t"])
    gaps = [
        b["t"] - (a["t"] + a["seconds"])
        for a, b in zip(rows, rows[1:], strict=False)
        if a["tool"] == "show_failures" and b["tool"] == "generate_images"
    ]
    plans = list((d / "workflow").glob("r*/plan.json"))
    answers = list((d / "workflow").glob("r*/planner_raw_*.txt"))
    out = {
        "model": "Qwen3.5-9B 4-bit (mlx-vlm), thinking on",
        "rounds_planned": len(plans),
        "answers": len(answers),
        "answers_sent_back": len(answers) - len(plans),
        "model_hours": round(sum(gaps) / 3600, 2),
    }
    # The later runs only: the loop's starts, where a run was started again (each start calls
    # get_task once; the run's hours above include the time between two starts), and the
    # photos a blind run's look step named, which is in the model's hours too.
    starts = sum(1 for r in rows if r["tool"] == "get_task")
    if starts > 1:
        out["starts"] = starts
        if not list((d / "workflow").glob("r*/attempt*")):  # the earlier answers not kept apart
            out["answers_note"] = (
                "the answers on file: in the round that was started again, the later start's "
                "answers replaced the earlier start's of the same number"
            )
    named = sorted((d / "blind").glob("naming_r*.json"))
    if named:
        out["photos_named"] = sum(len(json.loads(f.read_text())) for f in named)
    return out


def session_summary(path: Path, until: float | None) -> dict:
    """Totals of one Claude Code session, from metadata only: usage numbers, timestamps, tool
    names, entry point and permission mode. Message text is never read."""
    cost, usage, tools, entry, modes, later = None, {}, Counter(), Counter(), Counter(), 0
    times: list[float] = []
    for line in path.read_text().splitlines():
        o = json.loads(line)
        kind = o.get("type")
        if kind == "cost-state":
            cost = o
        if "permissionMode" in o:
            modes[o["permissionMode"]] += 1
        if kind != "assistant":
            continue
        ts = datetime.fromisoformat(o["timestamp"].replace("Z", "+00:00")).timestamp()
        if until is not None and ts > until + 1800:
            later += 1
            continue
        entry[o.get("entrypoint")] += 1
        times.append(ts)
        m = o.get("message", {})
        if m.get("id") and "usage" in m:
            usage[m["id"]] = m["usage"]
        for c in m.get("content") or []:
            if isinstance(c, dict) and c.get("type") == "tool_use":
                tools[c.get("name")] += 1
    mu = (cost or {}).get("modelUsage", {}).get(MODEL, {})
    dedup = {
        k: sum(u.get(k, 0) or 0 for u in usage.values())
        for k in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    }
    return {
        "app": "Claude Code desktop app",
        "entrypoint": dict(entry),
        "permission_mode": dict(modes),
        "model": MODEL,
        "first_message_utc": utc(min(times)) if times else None,
        "last_message_utc": utc(max(times)) if times else None,
        "api_calls": len(usage),
        "totals_from": "the session's cost-state record (Claude Code's own totals)",
        "input_tokens": mu.get("inputTokens"),
        "output_tokens": mu.get("outputTokens"),
        "thinking_tokens": mu.get("thinkingTokens"),
        "cache_read_tokens": mu.get("cacheReadInputTokens"),
        "cache_write_tokens": mu.get("cacheCreationInputTokens"),
        "api_minutes": round((cost or {}).get("totalAPIDuration", 0) / 60000, 1),
        "tool_minutes": round((cost or {}).get("totalToolDuration", 0) / 60000, 1),
        "usd_at_api_prices": round((cost or {}).get("totalCostUSD", 0), 2),
        "check_sum_by_message_id": dedup,
        "later_messages_excluded": later,
        "tools": dict(tools.most_common()),
    }


def check(out: Path) -> list[str]:
    user, repo = re.escape(getpass.getuser()), re.escape(REPO.name)
    bad = re.compile(
        rf"/Users/|/home/|/private/|{user}|/{repo}/|[\w.+-]+@[\w-]+\.[a-z]{{2,}}", re.I
    )
    problems, total = [], 0
    for f in sorted(out.rglob("*")):
        if not f.is_file():
            continue
        text = f.read_text(errors="replace")
        total += len(text.encode())
        for m in bad.finditer(text):
            problems.append(f"{f.relative_to(out)}: {m.group(0)[:40]}")
    if total > MAX_BYTES:
        problems.append(f"evidence/runs is {total} bytes, over {MAX_BYTES}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    default = Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(REPO))
    ap.add_argument("--sessions", type=Path, default=default, help="Claude Code session folder")
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    manifests: dict[str, dict] = {}

    for run, (what, agent) in AGENT_RUNS.items():
        d, files = RUNS / run, {}
        for name in RUN_FILES:
            if (d / name).exists():
                copy(d / name, files)
        jobs = (p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"[gtr]\d\d", p.name))
        for job in sorted(jobs):
            for name in JOB_FILES:
                if (job / name).exists():
                    copy(job / name, files)
        if agent == "workflow":
            for pattern in WORKFLOW_FILES:
                for f in sorted((d / "workflow").glob(pattern)):
                    copy(f, files)
            for pattern in BLIND_FILES:
                for f in sorted((d / "blind").glob(pattern)):
                    copy(f, files)
        man = {"run": run, "experiment": what, **calls_summary(d / "calls.jsonl")}
        end = man.pop("_end")
        if agent == "qwen":
            man["agent"] = "Qwen3.5-9B 4-bit, agent loop improve/qwen_agent.py, same Mac"
            man["planner"] = planner_summary(d / "agent.jsonl")
        elif agent == "workflow":
            man["agent"] = (
                "workflow mode: improve/workflow.py calls the tools, Qwen3.5-9B "
                "4-bit writes each round's image sets, same Mac"
            )
            man["planner"] = workflow_summary(d)
        else:
            man["agent"] = "Claude Code (Opus 5.5), one desktop app session"
            s = args.sessions / f"{SESSIONS[run]}.jsonl"
            man["session"] = session_summary(s, end) if s.exists() else "transcript not found"
        man["files"] = files
        manifests[run] = man

    for run, (what, why) in DISCARDED.items():
        d, files = RUNS / run, {}
        copy(d / "calls.jsonl", files)
        jobs = (p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"[gt]\d\d", p.name))
        for job in sorted(jobs):
            for name in ("spec.json", "result.json"):
                if (job / name).exists():
                    copy(job / name, files)
        man = {"run": run, "experiment": what, "discarded": why}
        man |= calls_summary(d / "calls.jsonl")
        del man["_end"]
        man["agent"] = "Qwen3.5-9B 4-bit, agent loop improve/qwen_agent.py, same Mac"
        man["planner"] = planner_summary(d / "agent.jsonl")
        man["files"] = files
        manifests[run] = man

    for exp in ("improve", "rounds", "tune"):
        for sub in SCORED:
            base = RUNS / exp / sub
            if not base.is_dir():
                continue
            files: dict = {}
            if (base / "final.json").exists():
                copy(base / "final.json", files)
            for job in sorted(p for p in base.iterdir() if p.is_dir()):
                for name in ("spec.json", "result.json"):
                    if (job / name).exists():
                        copy(job / name, files)

    files = {}
    if (RUNS / "val_metrics" / "summary.json").exists():  # scripts/val_metrics.py
        copy(RUNS / "val_metrics" / "summary.json", files)
    curves = RUNS / "reinfer" / "curves.json"  # scripts/reinfer_test.py, compacted
    if curves.exists():
        compact = {
            name: {k: v for k, v in rec.items() if k != "curve"}
            | {
                key: [round(p[key], 3 if key == "t" else 2) for p in rec["curve"]]
                for key in ("t", "fa", "missed")
            }
            for name, rec in json.loads(curves.read_text()).items()
        }
        dst = OUT / "reinfer" / "curves.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        text, n = sanitize(json.dumps(compact, separators=(",", ":")))
        dst.write_text(text)
        files["reinfer/curves.json"] = {"bytes": len(text.encode()), "paths_made_relative": n}
    for f in sorted((RUNS / "bears").glob("*.json")):
        copy(f, files)
    for f in sorted((RUNS / "agent").glob("agent-*.jsonl")) + sorted((RUNS / "agent").glob("*.md")):
        copy(f, files)
    for run, (what, report) in A_CLAUDE_RUNS.items():
        s = args.sessions / f"{SESSIONS[run]}.jsonl"
        manifests[run] = {
            "run": run,
            "experiment": what,
            "agent": "Claude Code (Opus 5.5), one desktop app session",
            "report": f"agent/{report}",
            "tool_calls_logged_in": "the local DuckDB file (agent_steps), not exported",
            "session": session_summary(s, None) if s.exists() else "transcript not found",
        }

    for run, man in manifests.items():
        p = OUT / run / "manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        text, _ = sanitize(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        p.write_text(text)

    problems = check(OUT)
    n = sum(1 for f in OUT.rglob("*") if f.is_file())
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"evidence/runs: {n} files, {size / 1e6:.2f} MB, {len(manifests)} manifests")
    if problems:
        print("\n".join(problems[:40]), file=sys.stderr)
        sys.exit(f"{len(problems)} problems: nothing in evidence/ is safe to publish yet")


if __name__ == "__main__":
    main()
