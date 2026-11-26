# Agent runs: time and tokens

Written by `scripts/agent_cost.py` from `evidence/runs/*/*/manifest.json`.

## Claude Code (Opus 5.5), one desktop app session per run

The token numbers are each session's own totals record. `$ at API prices` is Claude
Code's estimate for the same tokens at API prices: the runs used a Claude subscription,
so nothing was billed. Output tokens include the thinking tokens.

| run | what | hours working | hours open | model calls | output tokens (thinking) | cache read | cache write | model minutes | $ at API prices |
|---|---|---|---|---|---|---|---|---|---|
| `agent/claude_planner` | A planning agent | 2.6 | 2.6 | 33 | 46,884 (28,434) | 4.03 M | 135.5 k | 7.6 | 2.83 |
| `agent/claude_planner_v3` | A planning agent, v3 | 2.6 | 2.6 | 48 | 40,405 (23,423) | 5.58 M | 122.1 k | 7.3 | 2.90 |
| `tune/agent` | B training supervisor | 2.2 | 2.7 | 30 | 17,649 (10,923) | 2.57 M | 56.3 k | 4.2 | 1.32 |
| `improve/a1` | B data agent, free | 2.2 | 2.5 | 38 | 35,519 (23,619) | 3.93 M | 90.7 k | 6.7 | 2.22 |
| `improve/a2` | B data agent, free | 2.2 | 5.3 | 48 | 34,194 (21,187) | 4.88 M | 82.7 k | 6.8 | 2.32 |
| `rounds/c1` | B data agent, in rounds | 1.9 | 6.0 | 66 | 28,848 (14,394) | 6.89 M | 101.9 k | 6.4 | 2.77 |
| `rounds/c2` | B data agent, in rounds | 1.0 | 7.6 | 47 | 19,667 (8,804) | 4.28 M | 63.0 k | 4.7 | 1.76 |

All seven: $16.12 at API prices.

- **Hours working:** from the moment the run's task opened to its last tool call. The
  queue opens one run at a time, because the runs share the Mac's GPU. Until then the
  session waits in `get_task`, which answers "not open yet". **Hours open** include that
  wait.
- **Most of the working time is the agent waiting for its tools,** mostly for trainings
  of about 18 minutes each. The model itself ran for 4 to 8 minutes per session.

## Qwen3.5-9B 4-bit, this repo's agent loop on the same Mac

| run | what | hours | model steps | prompt tokens | output tokens | model hours | peak memory | stop |
|---|---|---|---|---|---|---|---|---|
| `improve/q1` | B data agent, free | 1.1 | 19 | 133,548 | 14,156 | 0.23 | 8.4 GB | submitted |
| `improve/q2` | B data agent, free | 2.1 | 38 | 322,552 | 20,315 | 0.41 | 8.9 GB | submitted |
| `rounds/q1` | B data agent, in rounds | 1.3 | 27 | 189,198 | 9,488 | 0.22 | 8.4 GB | submitted |
| `rounds/q2` | B data agent, in rounds | 1.6 | 29 | 220,442 | 12,484 | 0.27 | 8.9 GB | submitted |
| `rounds/q3` | B data agent, in rounds, image check v2 | 1.0 | 25 | 199,035 | 5,221 | 0.19 | 8.6 GB | submitted |
| `rounds/q4` | B data agent, in rounds, image check v2 | 1.2 | 23 | 192,860 | 16,352 | 0.25 | 8.7 GB | submitted |
| `rounds/q5` | B data agent, in rounds, image check v2 | 0.7 | 17 | 126,002 | 13,224 | 0.19 | 8.4 GB | submitted |

Each step loads the model and reads the whole conversation so far as its prompt
(`src/agentic_synth/improve/qwen_agent.py`), so the prompt tokens add up over the steps;
nothing is cached between steps. The model is unloaded between steps to leave the memory
to the trainings.

## Workflow mode: fixed code calls the tools, Qwen3.5-9B writes the image sets

| run | what | hours | rounds | planner answers | sent back by the plan check | model hours |
|---|---|---|---|---|---|---|
| `rounds/w1` | B workflow mode, in rounds, image check v2 | 1.8 | 3 | 5 | 2 | 0.37 |
| `rounds/w2` | B workflow mode, in rounds, image check v2 | 1.1 | 2 | 2 | 0 | 0.13 |
| `rounds/w3` | B workflow mode, in rounds, image check v2 | 2.3 | 4 | 5 | 1 | 0.35 |
| `rounds/w4` | B workflow mode, in rounds, image check v2 | 1.2 | 2 | 3 | 1 | 0.21 |

The planner runs once per round in its own process (`src/agentic_synth/improve/
workflow.py`): it loads the model, reads that round's prompt and the failure sheets, and
answers with the round's image sets. An answer that generate_images would refuse goes
back with the reason. Model hours: the time between a round's last show_failures call
and its first generate_images call, from `calls.jsonl`; it includes loading the model.
