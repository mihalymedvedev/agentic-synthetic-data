# Setup and runs

Every experiment's commands. Experiment A is the rare-COCO-class detector
([experiment_a.md](experiment_a.md)); Experiment B is the README's bear and panda detector
([experiment_b.md](experiment_b.md)). The agents' runs have short names, which the commands
use. In free mode, a1 and a2 are Opus 5.5's runs 1 and 2, and free q1 and q2 are Qwen3.5-9B's.
In rounds, c1 and c2 are Opus 5.5's runs, and rounds q1 and q2 are Qwen's.

```bash
brew install uv
make setup          # uv sync --all-extras, Python 3.12
make check          # ruff + pytest (171 tests, no models needed)
make save-models    # quantize both generators to 8-bit once (FLUX 3 Klein: `hf auth login`)

# Data steps, for both experiments: the COCO photos, the base detector (77 COCO classes) that
# every training starts from, and the bear and panda photos from Open Images
uv run asd-build-data && uv run asd-train-base && uv run asd-build-bears

# Experiment A: the real-only baselines, a planning agent, the ablations
uv run asd-baseline --seeds 0 1 2
uv run asd-agent --planner local --class "fire hydrant, stop sign and parking meter"
uv run python scripts/train_synth.py runs/gen/<run> --n 20 --seed 0 [--share 0.3] [--unjudged]
                                             [--lr0 0.0008 --close-mosaic-steps 500]
uv run python scripts/ablation_report.py     # reports/ablations.md + charts
uv run python scripts/test_eval.py <model> [--split test2]   # D_test (or D_test2)
uv run python scripts/day8_report.py   # D_test2, run 4's targeting test, old-class replay

# Experiment B, first steps: the start set S, the look-alikes and the control, their trainings
uv run python scripts/bears_run.py all       # the start set S and the first trainings
uv run python scripts/bears_run.py gen2 && uv run python scripts/bears_run.py label2
uv run python scripts/bears_run.py train --seed 1 --arms real50_neg real50_pos
# ^ once per data seed (--seed 0, 1, 2) and training set
uv run python scripts/bears_run.py lookalike && uv run python scripts/bears_run.py report2
uv run python scripts/bears_run.py figures   # the example sheet and the trade-off chart

# Experiment B: the agents that generate images
zsh scripts/improve_queue.sh    # free mode: the start models, then a1 and a2, one at a time
# each run (a1, then a2): a fresh session of an MCP client started in the repo root (the runs
# used Claude Code), with configs/improve_agent.mcp.json and the prompt in
# prompts/improve_agent.md ({ARM} = a1 or a2); the queue retrains the run's sets on data seeds
# 1-2, scores D_test and writes reports/improve.md
zsh scripts/improve_qwen_queue.sh   # the same task with the local Qwen3.5-9B agent: free q1, q2
zsh scripts/seedcheck_queue.sh      # a1's and a2's sets again at training seed 0, then the report
uv run python scripts/build_val.py  # D_val: 380 more Open Images photos, for the rounds
zsh scripts/rounds_queue.sh   # in rounds: Opus 5.5 c1, c2 (configs/rounds_agent.mcp.json,
# prompts/rounds_agent.md), then Qwen's rounds q1, q2 -> reports/rounds.md
uv run python scripts/improve_run.py seed0 q2   # free q2's sets again on data seeds 0-2: the
# README's row, since rounds q2 later saved its models over free q2's
# ^ the rounds runs also trained over the model free q1 submitted (start1). Both free runs' own
# D_test scores are the stored results in runs/improve/final/q1_d* and q2_d*: keep those folders.
# `improve_run.py report` reads stored results only, no model. Without those folders,
# `improve_run.py final q1` or `final q2` would score the later models under the free runs'
# names, so it refuses to
# in rounds again, with the image check v2: workflow mode w1 (fixed code calls the tools, Qwen3.5-9B
# writes each round's image sets), Qwen's agent q3, workflow mode w2; each one scored on D_test.
# w1 and q3 had no generation seeds of their own, so both ran on the default (seed base 900,
# SEED_BASE in improve/server.py) and share them
zsh scripts/workflow_queue.sh w1
touch runs/rounds/ready_q3 && uv run python -m agentic_synth.improve.qwen_agent --arm q3 \
  --root runs/rounds --rounds 5 --round-images 30 --prompt prompts/rounds_agent.md
uv run python scripts/rounds_run.py final q3
zsh scripts/workflow_queue.sh w2
zsh scripts/rounds_v2_queue.sh   # four more, the same way: Qwen's agent q4, workflow w3, agent q5,
# workflow w4 (q4 and w3 share their generation seeds, and so do q5 and w4)
uv run python scripts/rounds_run.py report   # -> reports/rounds.md

# Experiment B: the training supervisor
zsh scripts/tune_queue.sh   # reference trainings of the default recipe, then waits for the agent
# the agent: an MCP client started in the repo root (the run used Claude Code), with
# configs/tune_agent.mcp.json and prompts/tune_agent.md; the queue then runs the random search,
# the retrains and the report
zsh scripts/transfer_queue.sh   # the agent's recipe on Experiment A -> reports/recipe_transfer.md

# The README's tables, the evidence, the image check
uv run python scripts/reinfer_test.py      # the README table's models on D_test again, keeping
# every box down to confidence 0.01, so that they can be compared at equal recall
uv run python scripts/val_metrics.py       # their precision, recall, mAP and confusion matrices
uv run python scripts/export_evidence.py   # the agents' logs, without local paths -> evidence/
uv run python scripts/matched_recall.py    # -> reports/matched_recall.md
uv run python scripts/val_report.py        # -> reports/val_metrics.md
uv run python scripts/agent_cost.py        # -> reports/agent_cost.md
uv run python scripts/check_eval.py score  # image check v1 against v2: OWLv2 and Qwen3.5 scores
zsh scripts/check_queue.sh                 # sets with the look-alikes v2 keeps -> reports/check.md

# Edge export, demo, figures
make edge           # ONNX FP32 / INT8 export, accuracy and latency -> reports/edge.md
make demo IMAGES=~/Pictures   # the INT8 detector from make edge on your photos -> runs/demo/demo.jpg
make replay         # figures drawn from the agents' logs -> reports/figures/loop/, tune_replay.gif
```

## With your own agent

After the data steps and Experiment B's first steps above, `zsh scripts/improve_queue.sh`
prepares the start model, then opens two runs, a1 and a2, one after the other: each waits for an
agent's submission. Connect an MCP client from the repo root to
[configs/improve_agent.mcp.json](../configs/improve_agent.mcp.json), for example
`claude --mcp-config configs/improve_agent.mcp.json`, and give it
[prompts/improve_agent.md](../prompts/improve_agent.md) with `{ARM}` replaced by the open run's
name.

## The machine

Every experiment in this repo ran on one laptop: generation, the image checks, the judge,
training and the local agent. Only Opus 5.5 ran elsewhere, on Anthropic's servers.

| part | this laptop |
|---|---|
| computer | MacBook Pro with Apple M3 Max |
| CPU | 14 cores: 10 performance, 4 efficiency |
| GPU | 30 cores, Metal 4 |
| memory | 36 GB, shared by the CPU and the GPU |
| disk | 1 TB SSD |
| system | macOS 27.0.1 |

Software: Python 3.12; PyTorch 2.15 with its MPS backend, for training (Ultralytics 8.4) and
OWLv2 (Transformers 5.22); MLX 0.32 for generation (mflux 0.24) and for Qwen (mlx-vlm 0.7,
mlx-lm 0.32). [uv.lock](../uv.lock) pins every version.

What the steps use on it:
- **Generation, 8-bit:** Z-Image-Turbo 17 / 41 s per image at 512 / 768 px, with a peak of
  15.8 / 18.4 GB of memory; FLUX 3 Klein 31 / 54 s and 9.0 / 9.8 GB
  ([reports/gen_speed.md](../reports/gen_speed.md)). One model is loaded at a time.
- **The local agent:** Qwen3.5-9B, 4-bit, peaks at 8.4–8.9 GB
  ([reports/agent_cost.md](../reports/agent_cost.md)).
- **Training:** a training took about 18 minutes in the Claude Code runs (the same report).
  The queue opens one agent run at a time, because the runs share the GPU.
