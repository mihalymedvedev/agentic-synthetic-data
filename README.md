# agentic-synthetic-data

**A specialized object detector is trained for its target classes, then fooled by look-alikes.**
The example measured here is a detector for bears and giant pandas. It puts a box on almost a
third of the photos that show neither: red pandas, raccoons and skunks, and now and then a cow
or a teddy bear. This repo hands the problem to an agent: it looks at the detector's mistakes,
generates the training images that are missing, and retrains. Then the repo measures whether it
really helped, against controls, on photos the agent never sees.

<p align="center"><img src="reports/figures/agent_flow.svg" width="100%" alt="The agent finds the start model's mistakes, generates images, checks them and retrains, in a loop: false alarms fall from 32% to 20%"></p>

The figure's 32% and 20% are false alarms on the test set at equal recall
([Result](#result)): 32% for the start model, 20% for the detector trained with the images of
Opus 5.5's first run added. That run's image check was the first version, OWLv2 alone; the
figure draws the check as it is now, with a vision-language model as a second opinion.

The repo is the agent's environment and evaluation harness: an MCP (Model Context Protocol)
server with the tools, the budget, an automatic check that each generated image shows the
animal it should, a fixed training recipe and the scoring. No MCP tool reaches the test set,
and every tool call is logged ([evidence/](evidence/README.md)). Any MCP client with a model
behind it can be the agent: Claude Code (Anthropic's agent app), another client, or this
repo's own agent loop with a local vision-language model. With the local model, everything
runs on [one Mac](docs/reproduce.md#the-machine): the agent, image generation, the image check
and training.

## The example: look-alike animals

The start model learns from real photos and 396 generated bears and pandas. The agent's task:
generate training images that make it box fewer look-alike animals, without losing accuracy on
bears and pandas. It works in free mode, with 150 images and 4 trainings to use in any order, or
in rounds of at most 30 images and one training, deciding after each round whether to stop.
- **Opus 5.5**, Anthropic's hosted model, through Claude Code: twice in each mode.
- **Qwen3.5-9B**, 4-bit, on the same Mac through this repo's agent loop, with no API: twice in
  each mode. Later, with a newer image check (‡), three more times in rounds, and four times in
  workflow mode, where fixed code runs the rounds and the model only writes each round's image
  sets.
- **Two references need no agent:** the control adds 136 more generated bears and pandas to the
  start model's training images, the other 136 generated look-alikes chosen by hand, with no
  box: the seven kinds of look-alike that the test set's photos without a bear or panda were
  drawn from.

## Result

On D_test, which no agent sees: 242 photos with 291 bears and pandas, and 339 photos with
neither. By construction, the 339 are photos of seven look-alike classes of Open Images:
teddy bear, red panda, raccoon, skunk, cattle, dog and cat. Only 13 show another animal, one
that Open Images had labelled a bear or panda. The 136 look-alikes chosen by hand are the same
seven kinds. Every number is the mean over three data seeds, at training seed 0.

| detector | runs | met the success rule | false alarms at equal recall | mAP50-95 |
|---|---|---|---|---|
| the start model: real photos + 396 generated bears and pandas | – | – | 32% | 52.2 |
| the control: + 136 more generated bears and pandas | – | – | 30% | 56.0 |
| + 136 generated look-alikes chosen by hand | – | – | 20% | 56.1 |
| + Opus 5.5's images | 4 | 4 | 17–20% | 55.6–60.1 |
| + Qwen3.5-9B's images, as the agent | 4 | 2 | 18–24%; two runs kept the start model | 55.5–57.4 |
| + Qwen3.5-9B's images, as the agent ‡ | 3 | 1 | 21–29% | 53.6–56.4 |
| + Qwen3.5-9B's images, in workflow mode ‡ | 4 | 4 | 18–22% | 55.0–56.4 |

- **Look-alike animals are the main error.** The 136 look-alikes chosen by hand cut false alarms
  from 30% to 20%; the control's 136 more bears and pandas barely move them.
- **Opus 5.5's images met the success rule in all four runs.**
- **Qwen3.5-9B, fully local, was less reliable as the agent:** three of its seven runs met the
  rule, and two kept the start model. With the same image check (‡), one of its three agent
  runs met it, and all four workflow-mode runs did, one only just: mAP50-95 0.98 below the
  control's, where the rule allows 1 ([details](docs/experiment_b.md#in-rounds-workflow-mode)).
  Three runs against four do not rule out chance. That one run passed by 0.02 points, where
  the training seed alone moves mAP50-95 by 0.6 on average and up to 1.6. At equal recall the
  two groups overlap: the agent's run 4 has fewer false alarms (20.6%) than workflow runs 3
  and 4 (21.3% and 22.3%) ([reports/matched_recall.md](reports/matched_recall.md)).

How to read the table:
- **False alarms at equal recall:** the share of the 339 photos without a bear or panda that get
  a box, with each detector's threshold set to find as many bears and pandas as the control
  finds at 0.25: 79% of them. At a fixed threshold, a detector can show fewer false alarms just
  by boxing less ([reports/matched_recall.md](reports/matched_recall.md)).
- **Success rule,** fixed before the runs: fewer false alarms than the control at the default
  threshold, 0.25, not at equal recall, on average and on at least 2 of the 3 data seeds, with
  mAP50-95 at most 1 point lower ([reports/improve.md](reports/improve.md),
  [reports/rounds.md](reports/rounds.md)). Opus 5.5's two free runs submitted models trained at
  training seed 1, and the report's verdicts are for those models; by the seed-0 numbers in
  this table both meet the rule too. The git history cannot show that the rule came first:
  the repo's first commit was made after 11 of the 15 runs. It has the rule, and it predates
  the last four: Qwen's runs 4 and 5 as the agent, and workflow runs 3 and 4.
- **Noise:** changing only the training seed moves false alarms at equal recall by 2.6 points
  on average, at most 8.3.
- **‡** Image check v2, in Qwen's seven later runs: three as the agent, in rounds, and four in
  workflow mode. The other runs used v1, which dropped good look-alikes
  ([Limitations](#limitations)).

<details>
<summary>Every run: generated images, mAP50, precision, recall, false alarms at 0.25</summary>

| trained on the real photos, plus | generated bears and pandas (boxed) | generated look-alikes (no box) | mAP50-95 | mAP50 | P | R | false alarms at 0.25 | false alarms at equal recall |
|---|---|---|---|---|---|---|---|---|
| nothing generated | 0 | 0 | 47.9 | 71.6 | 74.3 | 67.5 | 23% | 29% |
| the start set: 396 generated bears and pandas | 396 | 0 | 52.2 | 71.8 | 69.6 | 71.7 | 31% | 32% |
| the start set + 136 more bears and pandas (**control**) | 532 | 0 | 56.0 | 74.6 | 73.5 | 68.3 | 31% | 30% |
| the start set + 136 look-alikes chosen by hand | 396 | 136 | 56.1 | 76.9 | 77.6 | 71.9 | 20% | 20% |
| the start set + Opus 5.5's images, run 1 | 466 | 28 | 57.9 | 77.7 | 75.3 | 75.6 | 22% | 20% |
| the start set + Opus 5.5's images, run 2 | 492 | 18 | **60.1** | 79.0 | 76.5 | 75.1 | 27% | 19% |
| the start set + Opus 5.5's images, in rounds, run 1 | 440 | 32 | 59.2 | **79.4** | 75.9 | 75.0 | 22% | **17%** |
| the start set + Opus 5.5's images, in rounds, run 2 | 396 | 19 | 55.6 | 75.6 | 74.5 | 73.1 | 22% | 20% |
| the start set + Qwen3.5-9B's images, run 2 † | 516 | 28 | 57.4 | 76.3 | 78.1 | 71.1 | 20% | 18% |
| the start set + Qwen3.5-9B's images, in rounds, run 2 | 396 | 14 | 55.5 | 75.2 | 74.2 | 72.6 | 27% | 24% |
| the start set + Qwen3.5-9B's images, in rounds, run 3 ‡ | 411 | 10 | 54.4 | 74.4 | 71.7 | 72.1 | 25% | 24% |
| the start set + Qwen3.5-9B's images, in rounds, run 4 ‡ | 396 | 30 | 56.4 | 77.2 | 75.2 | 72.1 | 22% | 21% |
| the start set + Qwen3.5-9B's images, in rounds, run 5 ‡ | 426 | 0 | 53.6 | 73.6 | 72.0 | 72.3 | 29% | 29% |
| the start set + Qwen3.5-9B's images, workflow mode, run 1 ‡ | 416 | 39 | 56.4 | 77.3 | 77.2 | 71.3 | 19% | 18% |
| the start set + Qwen3.5-9B's images, workflow mode, run 2 ‡ | 406 | 20 | 56.3 | 76.7 | 74.9 | 72.0 | 20% | 20% |
| the start set + Qwen3.5-9B's images, workflow mode, run 3 ‡ | 421 | 30 | 55.0 | 75.2 | 72.4 | 73.4 | 22% | 21% |
| the start set + Qwen3.5-9B's images, workflow mode, run 4 ‡ | 416 | 40 | 55.8 | 75.8 | 78.0 | 71.0 | 23% | 22% |

- **mAP50-95, mAP50, P (precision), R (recall):** Ultralytics' validation, × 100. P and R are
  taken at the confidence that maximises F1 ([reports/val_metrics.md](reports/val_metrics.md)),
  so R differs from the 79% recall of the false alarms at equal recall.
- **False alarms at 0.25:** at the default threshold. There a detector can show fewer false
  alarms just by boxing less, and then it also finds fewer bears and pandas.
- **Left out:** Qwen's two runs that kept the start model: in one the image check dropped all
  its images, in the other the start model scored best on D_val, the rounds' validation set.
- **†** A later run, Qwen in rounds, saved its models under the same file names and overwrote
  this run's. The row is this run's image sets trained again with the same recipe and seeds.
  On data seeds 1 and 2 the retrain matched the original to the last digit. On data seed 0 the
  original was the agent's own pick, the best on D_dev of three trainings with the same inputs:
  23% false alarms at 0.25, against the retrain's 15%. Over the three data seeds, the original
  models averaged mAP50-95 58.0, mAP50 76.5 and 23% false alarms at 0.25
  ([stored results](evidence/runs/improve/final/)).

</details>

Every run as a chart, and each one in detail:
[docs/experiment_b.md](docs/experiment_b.md#an-agent-generates-the-training-images).

## How it works

**Agent mode.** No code picks the agent's next step: the server only answers tool calls. The
agent decides what to generate (every caption, a box or none, how many images), which image sets
each training uses, when to train and stop, and which model to submit. The repo draws each
image, checks it, trains with the fixed recipe, scores and logs every tool call.

<p align="center"><img src="reports/figures/how_it_works.svg" width="100%" alt="One run: the agent calls the MCP server's tools in turn. Find the mistakes (YOLO26n on D_dev), generate images (Z-Image-Turbo or FLUX 3 Klein), check them (OWLv2 and Qwen3.5-9B), retrain (YOLO26n), repeat while the budget lasts, then submit; outside the agent, the images are trained again and scored on D_test."></p>

**Workflow mode.** Fixed code calls the same tools in the same order every round, and
Qwen3.5-9B only writes each round's image sets. The server's stop rule, or round 5, ends the
run, and a rule fixed before the runs picks the model to submit.

<p align="center"><img src="reports/figures/how_workflow.svg" width="100%" alt="Workflow mode: fixed code calls the same tools in the same order every round. Qwen3.5-9B only writes each round's image sets; the code generates, checks and trains, stops by the server's rule and submits by a fixed rule; after the run the image sets are scored on D_test."></p>

Every detector is a YOLO26n fine-tuned from the same base detector, which this repo trained on
77 COCO classes, so it already knows COCO's "bear", though not "panda". That is why a little
data is enough to show what the agent's choices do: one fixed recipe of 1000 steps, real Open
Images photos (92–96 with a bear or panda and 200 without, each showing a look-alike; on data
seed 2, 202 without) and the generated images, at most 150 per run. Three more photo sets
share no photo with these or with each other:

| set | photos | with a bear or panda | who sees it |
|---|---|---|---|
| D_dev, the dev set | 194 | 90 | the agent: numbers, and image sheets of the mistakes |
| D_val, the validation set | 380 | 180 | the agent, in rounds: numbers only, to decide when to stop |
| D_test, the test set | 581 | 242 | no agent: no MCP tool reaches it. It scores every run: the [Result](#result) |

Two mistakes from Opus 5.5's first run:

<table>
<tr><th>the start model's mistake</th><th>an image the agent asked for</th><th>after its first training</th></tr>
<tr>
<td width="33%"><img src="reports/figures/loop/1_raccoon.jpg" width="240" alt="A raccoon photo in a red box"><br>A raccoon, boxed as a <b>bear</b> at 0.83.</td>
<td width="33%"><img src="reports/figures/loop/2_raccoon.jpg" width="240" alt="A generated raccoon in a trash can"><br><i>“A raccoon sitting inside a metal trash can in a city alley”</i></td>
<td width="33%"><img src="reports/figures/loop/4_raccoon.jpg" width="240" alt="The raccoon photo with no box"><br>No box.</td>
</tr>
<tr>
<td width="33%"><img src="reports/figures/loop/1_skunk.jpg" width="240" alt="A skunk photo in an orange box"><br>A skunk, boxed as a <b>panda</b> at 0.68.</td>
<td width="33%"><img src="reports/figures/loop/2_skunk.jpg" width="240" alt="A generated skunk among wildflowers"><br><i>“A skunk with its bushy tail raised among wildflowers”</i></td>
<td width="33%"><img src="reports/figures/loop/4_skunk.jpg" width="240" alt="The skunk photo with no box"><br>No box.</td>
</tr>
</table>

Every step of that run, the image check and how each agent was run:
[docs/how_it_works.md](docs/how_it_works.md).

## Limitations

- **One example task:** the agent was measured on bears and giant pandas only, and the code is
  written for them, from the photo sets ([data/bears.py](src/agentic_synth/data/bears.py)) and the
  look-alike kinds ([tools/prompts.py](src/agentic_synth/tools/prompts.py)) to the image check
  ([improve/check.py](src/agentic_synth/improve/check.py)) and the agent's task
  ([improve/server.py](src/agentic_synth/improve/server.py)).
- **Few runs:** two to five per agent and mode, each on one data seed; their image sets were
  then trained again on three.
- **Agent setup:** the tools named each false alarm's species, and only the task kept the Opus
  5.5 runs to the MCP tools. Claude Code's own shell and file tools stayed available to them,
  and those can read files on the Mac, the test photos among them. Each session's manifest in
  [evidence/](evidence/README.md) lists the tools it called: the MCP tools, and once Claude
  Code's tool for loading their definitions. Whether an agent finds the look-alikes without
  the names is the [next experiment](docs/experiment_b.md#next).
- **The first eight runs' image check (v1) dropped good look-alikes:** 111 of the 208 the Opus
  5.5 runs generated. Trained again with the look-alikes v2 keeps, the free Opus 5.5 runs gain
  3.1 and 2.7 points of mAP50-95 ([reports/check.md](reports/check.md)).
- **D_test is not untouched:** its labels were checked before the runs, by Qwen3.5-9B, with
  Claude, a coding assistant, reviewing its disagreements with Open Images. 42 of the 49 boxes
  that check removed are on D_test photos, and 19 of the 39 photos it dropped were D_test's.
  The same D_test scored every run, and the image check v2 and workflow mode were designed
  after the earlier runs' D_test results. No agent saw it. D_val's labels were never checked,
  and any two data seeds share 12–14 of their 292–296 real training photos.
- **Noise:** comparisons use one training seed, D_dev is small (53 bears and 53 pandas), and
  training on Apple's GPU does not repeat exactly.

The rest, and each in detail: [docs/experiment_b.md](docs/experiment_b.md#limitations-in-detail).

## Run it

```bash
brew install uv
make setup                    # Python 3.12 and all dependencies
make check                    # ruff + pytest (171 tests, no models needed)
```

Built and run on [an Apple M3 Max with 36 GB](docs/reproduce.md#the-machine): the lock file
targets Apple Silicon, training uses PyTorch's MPS backend, and generation and the local Qwen
model use MLX. CI runs ruff and the tests on a macOS runner. Every experiment's commands, and
how to connect your own agent, are in [docs/reproduce.md](docs/reproduce.md).

## Also in this repo

- **Experiment A** ([details](docs/experiment_a.md)): generated images for a COCO detector of
  three rare classes, fire hydrant, stop sign and parking meter, helped most when real photos
  were few: on data seed 0, +4.7 mAP50-95 at 20 real photos per class, +0.2 at 100. Planning
  agents that aimed images at the dev set's weakest groups did no better on the test sets than
  as many generated images drawn at random.
- **A training supervisor**
  ([details](docs/experiment_b.md#training-supervisor-an-agent-tunes-the-detector)): Opus 5.5
  tuned the detector's training recipe, with 8000 training steps and a false-alarm limit. Its
  recipe reached 58.6 mAP50-95 on D_test, +2.6 over the default recipe, +2.3 at the same
  training seed ([reports/tune.md](reports/tune.md)). A random search with the same budget
  found no recipe within the limit.
- **Edge export** ([details](docs/edge.md)): that detector as INT8 ONNX, 3.4 MB, 1.7 points of
  mAP50-95 below the FP32 model, 36 ms on one CPU core.
- **A judge for Experiment A's images:** Qwen3.5-9B, asked about each image. Its first version
  agreed with a person's labels no better than chance; rebuilt, it reaches Cohen's κ 0.45 on
  187 images ([reports/judge_agreement.md](reports/judge_agreement.md)).

## Docs, evidence and code

Every run above left its record in [evidence/](evidence/README.md): every tool call, generation
and training, what it submitted, its own report, and the scores outside the agent. Three reports
are rebuilt from it byte for byte on a fresh clone. [docs/agent_problem.md](docs/agent_problem.md)
shows where an agent's report and its log disagreed.

| what | where |
|---|---|
| one run step by step, and how each agent was run | [docs/how_it_works.md](docs/how_it_works.md) |
| Experiment B in full: the setup, every run, the limitations, the next experiment | [docs/experiment_b.md](docs/experiment_b.md) |
| every command, and the machine | [docs/reproduce.md](docs/reproduce.md) |
| the agent's environment: MCP server, the worker that runs each generation and training, the local Qwen loop, workflow mode | [src/agentic_synth/improve/](src/agentic_synth/improve/) |
| training supervisor: MCP server and the process that runs each training | [src/agentic_synth/tune/](src/agentic_synth/tune/) |
| Experiment A: MCP server, the planning agents' loop, tools | [mcp_server.py](src/agentic_synth/mcp_server.py), [agent/](src/agentic_synth/agent/), [tools/](src/agentic_synth/tools/) |
| data splits, models, detector training and scoring | [data/](src/agentic_synth/data/), [models/](src/agentic_synth/models/), [detector/](src/agentic_synth/detector/) |
| experiment steps and queues | [scripts/](scripts/README.md) |
| reports with the numbers | [reports/](reports/README.md) |
| what the agents did | [evidence/](evidence/README.md) |

## Models and licence

| role | model | licence |
|---|---|---|
| text-to-image | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) via [mflux](https://github.com/filipstrand/mflux) | Apache-2.0 |
| text-to-image with a given box | [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) via mflux | FLUX Kommunity (non-commercial), gated |
| judge, local agent | [Qwen3.5-9B 4-bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) via mlx-vlm / mlx-lm | Apache-2.0 |
| image check, boxes on generated images | [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 |
| detector | Ultralytics YOLO26n on MPS | AGPL-3.0 |

- **No trained detector is distributed** ([model card](weights/README.md)): part of the
  detectors' training data was generated with FLUX 3 Klein, whose licence is non-commercial.
- **Dataset photos:** COCO and Open Images photos are not redistributed. The figures that show
  them credit each photo in [reports/ATTRIBUTION.md](reports/ATTRIBUTION.md).
- **This repo's code** is AGPL-3.0, because the detector training uses Ultralytics. Third-party
  models and datasets: [THIRD_PARTY.md](THIRD_PARTY.md).
