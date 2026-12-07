# Setup and runs

Every experiment's commands. Experiment A is the rare-COCO-class detector
([experiment_a.md](experiment_a.md)); Experiment B is the README's bear and panda detector
([experiment_b.md](experiment_b.md)). The agents' runs have short names, which the commands
use. In free mode, a1 and a2 are Opus 5.5's runs 1 and 2, and free q1 and q2 are Qwen3.5-9B's.
In rounds, c1 and c2 are Opus 5.5's runs, and rounds q1 and q2 are Qwen's.
[configs/runs.toml](../configs/runs.toml) lists every run, with its mode, model, image check
and generation seeds; a new run needs its entry there before the server starts for it.
[ARCHITECTURE.md](../ARCHITECTURE.md) has the module map, the files a run leaves, and the steps
for adding a run.

```bash
brew install uv
make setup          # uv sync --all-extras, Python 3.12
make check          # ruff + pytest (270 tests, no models needed)
make verify         # eight reports rebuilt from evidence/, no models needed; fails if one changes
make save-models    # quantize both generators to 8-bit once (FLUX 3 Klein: `hf auth login`)

# Data steps, for both experiments: the COCO photos, the base detector (77 COCO classes) that
# every training starts from, and the bear and panda photos from Open Images. The last one
# needs Open Images' box annotations in data/oi/csv first: "The photo sets" below
uv run python scripts/oi_subset.py <download folder>/oidv6-train-annotations-bbox.csv
uv run asd-build-data && uv run asd-train-base && uv run asd-build-bears

# Experiment A: the real-only baselines, a planning agent, the ablations
uv run asd-baseline --seeds 0 1 2
uv run asd-agent --planner local --class "fire hydrant, stop sign and parking meter"
uv run python scripts/train_synth.py runs/gen/<run> --n 20 --seed 0 [--share 0.3] [--unjudged]
                                             [--lr0 0.0008 --close-mosaic-steps 500]
uv run python scripts/ablation_report.py     # reports/ablations.md + charts
uv run python scripts/test_eval.py <model> [--split test2]   # D_test (or D_test2)
uv run python scripts/archive/day8_report.py   # D_test2, run 4's targeting test, old-class replay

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
uv run python scripts/build_val.py  # D_val: 380 more Open Images photos, for the rounds (the
# published list, data/yolo_bears/ids/val.txt)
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
# w1 and q3 had no generation seeds of their own, so both ran on the default of the time, seed
# base 900, and share them (every run's seed base is in configs/runs.toml)
zsh scripts/workflow_queue.sh w1
touch runs/rounds/ready_q3 && uv run python -m agentic_synth.improve.qwen_agent --arm q3 \
  --root runs/rounds --rounds 5 --round-images 30 --prompt prompts/rounds_agent.md
uv run python scripts/rounds_run.py final q3
zsh scripts/workflow_queue.sh w2
zsh scripts/rounds_v2_queue.sh   # four more, the same way: Qwen's agent q4, workflow w3, agent q5,
# workflow w4 (q4 and w3 share their generation seeds, and so do q5 and w4)
uv run python scripts/rounds_run.py report   # -> reports/rounds.md
# workflow mode again, 15 runs: blind discovery (no tool says what is in the false-alarm photos;
# blind = true in configs/runs.toml), then stop rule v2 (stop = 2), blind or not. One queue at a
# time; each run is scored on D_test as above
zsh scripts/blind_queue.sh b1 b2 b3 b4 b5
zsh scripts/stop2_queue.sh b6 b7 w5 w6 b8 w7 b9 w8 b10 w9
# six more: the open loop (o1-o3, mode "open": one round, planned before any false alarm) and
# blind runs with the server's photo tool and image check v3 (b11-b13, check = 3), each scored;
# a blind run's kinds go into its naming log after the run (scripts/blind_kinds.py)
zsh scripts/next_queue.sh o1 b11 o2 b12 o3 b13
uv run python scripts/blind_report.py   # -> reports/blind.md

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
uv run python scripts/uncertainty_report.py  # intervals next to the verdicts -> reports/uncertainty.md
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

## The photo sets

Experiment B's photos are Open Images V7 photos. The repo does not hold them: the builders
download each one from Open Images' server by its id. What the repo holds is what decides
which photos and which labels:
- **The sets, as lists of image ids:** [data/yolo_bears/ids/](../data/yolo_bears/ids/), one
  file per set and one image per line, `<Open Images split>/<image id>`: `test.txt` (D_test,
  581), `dev.txt` (D_dev, 194), `val.txt` (D_val, 380), and for each data seed the real
  training photos, `real_n50_s0.txt` to `real_n50_s2.txt` (92 to 96 with a bear or panda; each
  `real_n10_*` is a part of its `real_n50_*`) and `neg_s0.txt` to `neg_s2.txt` (200 look-alike
  photos, a random sample of the pool: mostly dogs and cats, where `test.txt`, `dev.txt` and
  `val.txt` have about as many of each look-alike kind,
  [experiment_b.md](experiment_b.md#the-premise-a-skewed-training-set)). The start set S and
  the agents' image sets are generated, not downloaded.
- **The builders read these lists.** `asd-build-bears` and `scripts/build_val.py` first drew
  the sets at random, and a draw depends on every image being there: an image that can no
  longer be downloaded changes its pool's shuffle and each shuffle after it, as a rule
  D_test's too. Built from the lists, such an image only leaves the sets it is in, the builder
  says so, and the manifest lists it. `--draw` draws the sets anew and writes the lists again.
  With only some of the lists there, `asd-build-bears` stops. `build_val.py` draws D_val from
  what the published lists leave, and stops if D_val shares an image with another set.
- **The label fixes and the counts:**
  [label_fixes.json](../data/yolo_bears/label_fixes.json), the 49 boxes and 39 photos the
  label check removed, and the two manifests. They count each set's photos and boxes and,
  by look-alike kind, its photos without a bear or panda and the pool the training sets'
  were sampled from. With every photo there, a build writes both manifests again byte for
  byte.
- **The annotations** are three CSV files of Open Images V7's boxes, from its
  [download page](https://storage.googleapis.com/openimages/web/download_v7.html), to be put
  into `data/oi/csv/`:

  | file | size | used | SHA-256 of the file used here |
  |---|---|---|---|
  | `validation-annotations-bbox.csv` | 25 MB | whole | `d8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2` |
  | `test-annotations-bbox.csv` | 77 MB | whole | `fe22e579b9453875601576859d14ef3304058165de139c66b725e599202bd7b1` |
  | `oidv6-train-annotations-bbox.csv` | about 2 GB | the rows of 11 classes, as `train-annotations-bbox-subset.csv`: 60,528 rows, 9 MB | `df602530557de4b95b761cae06f88ed4fa5cb45574d1a855f0876f2a98f3ead5` (the subset) |

  [scripts/oi_subset.py](../scripts/oi_subset.py) cuts the subset out of the train file and
  says whether it is the file used here. The 11 classes are bear, brown bear, polar bear and
  panda, and the seven look-alike kinds.

Experiment A's photos are COCO 2017's; `asd-build-data` downloads them and draws its sets from
COCO's own annotation file, with fixed seeds.

## The models

[configs/models.toml](../configs/models.toml) names each model's Hugging Face repo and the
commit every run here used. OWLv2 and Qwen3.5-9B are loaded at that commit. The two generators
are loaded by mflux, which pins the same commits itself in the version that
[uv.lock](../uv.lock) holds. The detector's starting weights, Ultralytics' `yolo26n-cls.pt`,
have no pin: Ultralytics downloads them by name.

## How long the steps take

On [the machine](#the-machine) below, rounded. A step's time is mostly its trainings and its
generated images.

| step | time | from |
|---|---|---|
| one training of 1000 steps with its scoring, Experiment B | 17.5 min (16.6 to 18.6) | the 79 trainings in [evidence/](../evidence/README.md) |
| one training of 1000 steps, Experiment A, which trains 80 classes | 23 min | the run database |
| one generated image with the image check, as the agents asked for them: Z-Image-Turbo / FLUX 3 Klein | 22 s / 30 s | 1119 and 240 images in evidence/: all their jobs' time by all their images |
| one generated image alone, at 512 / 768 px: Z-Image-Turbo | 17 s / 41 s | [reports/gen_speed.md](../reports/gen_speed.md) |
| the same: FLUX 3 Klein | 31 s / 54 s | reports/gen_speed.md |
| `asd-train-base`: the base detector, 30 epochs on 10,000 COCO photos | 3.7 h | its log |
| `asd-baseline --seeds 0 1 2`: 9 trainings | 3.5 h of training | the run database |
| `bears_run.py all`: the start set S, 400 images, and the first trainings | 4.5 h, 3.0 h of it generation | the queue's log |
| `bears_run.py gen2`: the look-alikes and the control, 290 images | 1.7 h | its log |
| an agent's run in free mode: Opus 5.5 / Qwen3.5-9B | 2.2 h / 1.1 to 2.1 h | [reports/agent_cost.md](../reports/agent_cost.md) |
| an agent's run in rounds: Opus 5.5 / Qwen3.5-9B / workflow mode | 1.0 to 1.9 h / 0.7 to 1.6 h / 1.1 to 2.3 h | reports/agent_cost.md |
| scoring a submitted run: D_test, and its image sets trained again on two data seeds | 0.6 h | the queue's log |
| the training supervisor: the reference trainings / the agent / the random search / the retrains | 0.6 h / 2.2 h / 2.2 h / 1.1 h | the queue's log, reports/agent_cost.md |
| `make check`, `make verify` | seconds | |

The run database holds 214 trainings, 74 hours of training in all. It and the logs named here
are in `runs/` on the machine (`asd.duckdb`, `night.log`, `train_base.log`, `b2_gen.log`), not
in the repo.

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
- **The local agent:** Qwen3.5-9B, 4-bit, peaks at 8.4 to 8.9 GB
  ([reports/agent_cost.md](../reports/agent_cost.md)).
- **Training:** a training took about 18 minutes in the Claude Code runs (the same report).
  The queue opens one agent run at a time, because the runs share the GPU.

Other machines:
- **The lock is for Apple Silicon only.** Elsewhere the model-free part installs without it,
  `uv venv && uv pip install -e . --group dev`, and runs from that environment:
  `.venv/bin/ruff check .`, `.venv/bin/pytest -q`. The Makefile's `uv run` needs the lock. CI's
  Linux job does this, at the lock's versions ([ci.yml](../.github/workflows/ci.yml)). That
  job, and the `make verify` step of the macOS job, are new in this version: they have not
  run on CI yet.
- **The device of the PyTorch models,** YOLO26n and OWLv2, is one setting,
  [config.DEVICE](../src/agentic_synth/config.py): `mps` on a Mac, elsewhere `cuda` if PyTorch
  finds one, else `cpu`. `ASD_DEVICE=cpu` or `ASD_DEVICE=cuda:1` overrides it. It is worked
  out when a model is about to run, so the reports and the servers' start import no PyTorch.
  No training or scoring was run off the Mac, so nothing here says what CUDA or the CPU give.
- **Generation and Qwen3.5-9B need MLX,** so Apple Silicon: their extras install nothing on
  other platforms.
