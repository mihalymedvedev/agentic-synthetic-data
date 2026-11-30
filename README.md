# agentic-synthetic-data

**A specialized object detector is trained for its target classes, then fooled by look-alikes.**
In this repo an agent works on that problem. It looks at the detector's false alarms, generates the
training images that are missing, and retrains. One task is measured: a detector for bears and
giant pandas.

[Result](#result) | [Setup](#setup) | [How it works](#how-it-works) | [Limitations](#limitations) | [Run it](#run-it) | [Architecture](ARCHITECTURE.md)

The agents start from a model trained on real photos and 396 generated bears and pandas. At the
default confidence threshold, 0.25, this start model fires on 61% of the test photos of red pandas,
and on 20 to 30% of those of skunks, cattle, raccoons and teddy bears
([by kind](reports/bears_negatives.md)).

Its training set is skewed. The 200 training photos without a bear or panda are a random sample of
Open Images' look-alike photos, which are 55% dogs and 33% cats. A set of 200 has 1 to 3 red pandas,
0 to 2 raccoons and at most one skunk. The test set has 42 to 65 photos of each of the seven
look-alike kinds, so it measures the rare ones. With a balanced training set, or plenty of real
photos of the rare kinds, generated images would have no gap to fill. That case was not run
([in numbers](docs/experiment_b.md#the-premise-a-skewed-training-set)).

False alarms are measured on the test set, which no agent sees.

| trained on | false alarms at equal recall | false alarms at 0.25 | mAP50-95 |
|---|---|---|---|
| start model: real photos + 396 generated bears and pandas | 32% | 31% | 52.2 |
| control, no agent: + 136 more generated bears and pandas | 30% | 31% | 56.0 |
| hand-written list, no agent: + 136 generated look-alikes with no label | 20% | 20% | 56.1 |
| + images from Opus 5.5 as the agent: 4 runs | 17 to 20% | 22 to 27% | 55.6 to 60.1 |
| + images from Qwen3.5-9B as the agent, fully local: 5 of 7 runs, 2 submitted the start model | 18 to 29% | 20 to 29% | 53.6 to 57.4 |
| + images from Qwen3.5-9B in workflow mode, where fixed code runs the loop: 4 runs | 18 to 22% | 19 to 23% | 55.0 to 56.4 |

- False alarms are the image-level false positive rate: the share of the test set's 339 photos
  without a bear or panda that get a detection. One point is 3.4 photos.
- Equal recall is matched recall. Each detector's threshold is set so that it finds as many bears
  and pandas as the control finds at 0.25, which is 79% of them. At a fixed threshold a detector can
  show fewer false alarms just by detecting less. The measure was added after the first eight runs
  had been scored at 0.25, so the table has both.
- Changing only the training seed moves false alarms at equal recall by 2.6 points on average, and
  by up to 8.3.

**What this shows.** Look-alike images, not more bears and pandas, cut the false alarms: 136 of each
give **20%** and **30%**, at the same mAP50-95. Opus 5.5 reached the same level without a
hand-written list, with **17 to 20%** in four runs of 1.0 to 2.2 hours. Its submitted sets had 19 to
114 images, 18 to 32 of them look-alikes.

In those runs the tools named each false alarm's kind. Ten later runs, in workflow mode, were blind:
no tool said what was in the false-alarm photos, and Qwen3.5-9B planned from its own names for them.
They are two sets of five and are reported apart. Runs b1 to b5 used the first stop rule, the only
one fixed before the runs. Three of the five met the success rule. Their false alarms at 0.25 were
27.7% on average (23.5 to 34.3 over the runs), against 31.5% for the control and 20.9% (18.8 to
22.7) for the four workflow runs with the kinds named, and every blind run had more than every named
one. Runs b6 to b10 used stop rule v2, which was chosen after b1 to b5 had been scored on the test
set. Three of those five met the success rule, with 22.4% (19.5 to 25.9). They are a second try, not
a planned test ([blind discovery](#blind-discovery-and-stop-rule-v2)).

**What it does not show.** No run had to find a look-alike of a new kind. The test set's photos
without a bear or panda are the same seven kinds as the dev set's, by construction
([Limitations](#limitations)).

<p align="center"><img src="reports/figures/agent_flow.svg" width="100%" alt="The agent finds the start model's mistakes, generates images, checks them and retrains, in a loop. False alarms: 32% for the start model, measured; about 20% after the loop, an illustrative figure, not one run's result"></p>

The figure shows the procedure, with the image check as it is now (v2). Its 32% is measured. Its
"about 20%" is illustrative, not one run's result. Below are two of the start model's mistakes, and
what Opus 5.5's first run (a1) did about them.

<table>
<tr><th>the start model's mistake</th><th>an image the agent asked for</th><th>after its first training</th></tr>
<tr>
<td width="33%"><img src="reports/figures/loop/1_raccoon.jpg" width="240" alt="A raccoon photo in a red box"><br>A raccoon, detected as a bear at 0.83.</td>
<td width="33%"><img src="reports/figures/loop/2_raccoon.jpg" width="240" alt="A generated raccoon in a trash can"><br><i>"A raccoon sitting inside a metal trash can in a city alley"</i></td>
<td width="33%"><img src="reports/figures/loop/4_raccoon.jpg" width="240" alt="The raccoon photo with no box"><br>No detection.</td>
</tr>
<tr>
<td width="33%"><img src="reports/figures/loop/1_skunk.jpg" width="240" alt="A skunk photo in an orange box"><br>A skunk, detected as a panda at 0.68.</td>
<td width="33%"><img src="reports/figures/loop/2_skunk.jpg" width="240" alt="A generated skunk among wildflowers"><br><i>"A skunk with its bushy tail raised among wildflowers"</i></td>
<td width="33%"><img src="reports/figures/loop/4_skunk.jpg" width="240" alt="The skunk photo with no box"><br>No detection.</td>
</tr>
</table>

## Setup

Every detector is a YOLO26n, fine-tuned for 1000 steps with one fixed recipe from the same base
detector. This repo trained the base detector on 77 COCO classes, so it knows COCO's "bear" but not
"panda". A training set has 92 to 96 real Open Images photos with a bear or panda, and 200 real
photos without one (202 on data seed 2), each showing a look-alike, mostly a dog or a cat. On top
come the start set, 396 generated bears and pandas with their labels, and the agent's generated
images, at most 150 per run.

The start set comes from an earlier study in this repo. Added to the real photos, it raised mAP50-95
from 47.9 to 52.2, and false alarms at 0.25 from 23% to 31%
([details](docs/experiment_b.md#generated-images-and-look-alikes)). The agent's task is to generate
images that bring the false alarms down without losing accuracy on bears and pandas.

Three more photo sets share no photo with the training photos or with each other. They take their
photos without a bear or panda from the seven look-alike kinds in turn, so a rare kind has about as
many photos as a common one.

| set | photos | with a bear or panda | who sees it |
|---|---|---|---|
| D_dev, the dev set | 194 | 90 | the agent: numbers, and image sheets of the mistakes |
| D_val, the validation set | 380 | 180 | the agent, in rounds: numbers only, to decide when to stop |
| D_test, the test set | 581 | 242 | no agent: no MCP tool reaches it. It scores every run |

| term | meaning |
|---|---|
| look-alikes | Hard negatives: images of look-alike animals, trained on with no label (an empty label file). The docs and reports call this "no box". |
| data seed, training seed | The data seed is the draw of real training photos. There are three: 0, 1 and 2. The training seed is the training's own randomness, such as batch order and augmentation. Every number here is the mean over the three data seeds, at training seed 0. |
| success rule | Fixed before the runs. Against the control: fewer false alarms at 0.25, on average and on at least 2 of the 3 data seeds, with mAP50-95 at most 1 point lower ([reports/improve.md](reports/improve.md), [reports/rounds.md](reports/rounds.md)). |
| free mode | The agent has 150 images and 4 trainings, to use in any order. |
| rounds | A run has at most 5 rounds, each of at most 30 images and one training. After a round the agent sees the new model's numbers on D_val and the stop rule's verdict, and decides whether to stop. |
| workflow mode | Fixed code runs the rounds and follows the stop rule. Qwen3.5-9B only writes each round's image sets. In a blind run, no tool says what is in the false-alarm photos. |
| stop rule | A weak round adds less than 1.5 points of mAP50-95 on D_val and cuts false alarms on D_val by less than 3 points. Under the first rule a run should stop at its first weak round, measured against the previous round's model. Under v2 it stops after two weak rounds in a row, each measured against the best D_val model so far. |

The 30 runs, named as in [evidence/](evidence/README.md), where free q1 is `improve/q1` and rounds
q1 is `rounds/q1`:

| runs | the agent | mode | image check | stop rule |
|---|---|---|---|---|
| a1, a2 | Opus 5.5, Anthropic's hosted model, through Claude Code | free | v1 | - |
| c1, c2 | Opus 5.5 | rounds | v1 | first |
| free q1, free q2 | Qwen3.5-9B, 4-bit, on the same Mac through this repo's agent loop, with no API | free | v1 | - |
| rounds q1, rounds q2 | Qwen3.5-9B | rounds | v1 | first |
| q3, q4, q5 | Qwen3.5-9B | rounds | v2 | first |
| w1 to w4 | fixed code, and Qwen3.5-9B writes each round's image sets | workflow | v2 | first |
| w5 to w9 | the same | workflow | v2 | v2 |
| b1 to b5 | the same, blind | workflow | v2 | first |
| b6 to b10 | the same, blind | workflow | v2 | v2 |

Image check v1 is OWLv2 alone. It dropped 111 of the 208 look-alikes that the Opus 5.5 runs
generated, so v2 adds a vision-language model as a second opinion
([reports/check.md](reports/check.md)). The runs with v2 also read a reworded task, which speaks of
"a look-alike animal" where the first eight runs' task named no animal. A comparison of v1 runs with
v2 runs carries that difference too ([details](docs/experiment_b.md#in-rounds-workflow-mode)).

## Result

The table has the first 15 runs, scored on D_test: 242 photos with 291 bears and pandas, and 339
photos with neither. By construction, the 339 are photos of seven look-alike classes of Open Images:
teddy bear, red panda, raccoon, skunk, cattle, dog and cat. Only 13 show another animal, one that
Open Images had labelled a bear or panda. The hand-written list has the same seven kinds.
[docs/experiment_b.md](docs/experiment_b.md#an-agent-generates-the-training-images) has every run as
a chart and in detail.

| detector | runs | met the success rule | false alarms at equal recall | mAP50-95 |
|---|---|---|---|---|
| start model | - | - | 32% | 52.2 |
| control | - | - | 30% | 56.0 |
| hand-written list | - | - | 20% | 56.1 |
| + Opus 5.5's images | a1, a2, c1, c2 | 4 of 4 | 17 to 20% | 55.6 to 60.1 |
| + Qwen3.5-9B's images, as the agent, check v1 | free q1, free q2, rounds q1, rounds q2 | 2 of 4 | 18% and 24%; both q1 runs submitted the start model | 57.4 and 55.5 |
| + Qwen3.5-9B's images, as the agent, check v2 | q3, q4, q5 | 1 of 3 | 21 to 29% | 53.6 to 56.4 |
| + Qwen3.5-9B's images, in workflow mode, check v2 | w1 to w4 | 4 of 4 | 18 to 22% | 55.0 to 56.4 |

- Opus 5.5's images met the success rule in all four runs. Qwen3.5-9B was less reliable as the
  agent: three of its seven runs met the rule, and two submitted the start model.
- With the same image check, v2, one of three agent runs met the rule and all four workflow runs
  did. That does not rule out chance. Run w3 passed by 0.02 points of mAP50-95, where the training
  seed alone moves mAP50-95 by 0.6 on average. At equal recall the two groups overlap: q4 (20.6%) is
  below w3 and w4 (21.3% and 22.3%) ([details](docs/experiment_b.md#in-rounds-workflow-mode)).
- D_test weighs the rare kinds up on purpose. Weighted by the training pool's mix instead, false
  alarms at 0.25 are 13.5% for the control and 8.1% for the hand-written list. The agents' 13 runs
  have 7.8 to 15.3%, and 11 of them are below the control. The estimate is coarse
  ([reports/matched_recall.md](reports/matched_recall.md#at-the-training-pools-mix-of-look-alikes)).

<details>
<summary>Every run: generated images, mAP50, precision, recall, false alarms at 0.25</summary>

| run | trained on the real photos, plus | generated bears and pandas (labelled) | generated look-alikes (no label) | mAP50-95 | mAP50 | P | R | false alarms at 0.25 | false alarms at equal recall |
|---|---|---|---|---|---|---|---|---|---|
| - | nothing generated | 0 | 0 | 47.9 | 71.6 | 74.3 | 67.5 | 23% | 29% |
| - | the start set (start model) | 396 | 0 | 52.2 | 71.8 | 69.6 | 71.7 | 31% | 32% |
| - | the start set + 136 more bears and pandas (control) | 532 | 0 | 56.0 | 74.6 | 73.5 | 68.3 | 31% | 30% |
| - | the start set + the hand-written list's 136 look-alikes | 396 | 136 | 56.1 | 76.9 | 77.6 | 71.9 | 20% | 20% |
| a1 | the start set + Opus 5.5's images, free | 466 | 28 | 57.9 | 77.7 | 75.3 | 75.6 | 22% | 20% |
| a2 | the same | 492 | 18 | 60.1 | 79.0 | 76.5 | 75.1 | 27% | 19% |
| c1 | the start set + Opus 5.5's images, rounds | 440 | 32 | 59.2 | 79.4 | 75.9 | 75.0 | 22% | 17% |
| c2 | the same | 396 | 19 | 55.6 | 75.6 | 74.5 | 73.1 | 22% | 20% |
| free q2 | the start set + Qwen3.5-9B's images, free (retrained) | 516 | 28 | 57.4 | 76.3 | 78.1 | 71.1 | 20% | 18% |
| rounds q2 | the start set + Qwen3.5-9B's images, rounds | 396 | 14 | 55.5 | 75.2 | 74.2 | 72.6 | 27% | 24% |
| q3 | the same, check v2 | 411 | 10 | 54.4 | 74.4 | 71.7 | 72.1 | 25% | 24% |
| q4 | the same, check v2 | 396 | 30 | 56.4 | 77.2 | 75.2 | 72.1 | 22% | 21% |
| q5 | the same, check v2 | 426 | 0 | 53.6 | 73.6 | 72.0 | 72.3 | 29% | 29% |
| w1 | the start set + Qwen3.5-9B's images, workflow mode, check v2 | 416 | 39 | 56.4 | 77.3 | 77.2 | 71.3 | 19% | 18% |
| w2 | the same | 406 | 20 | 56.3 | 76.7 | 74.9 | 72.0 | 20% | 20% |
| w3 | the same | 421 | 30 | 55.0 | 75.2 | 72.4 | 73.4 | 22% | 21% |
| w4 | the same | 416 | 40 | 55.8 | 75.8 | 78.0 | 71.0 | 23% | 22% |

- mAP50-95, mAP50, P (precision) and R (recall) are Ultralytics' validation, x 100. P and R are
  taken at the confidence that maximizes F1, so R is not the 79% of the equal-recall column
  ([reports/val_metrics.md](reports/val_metrics.md)).
- Runs a1 and a2 submitted models trained at training seed 1, and the reports' success verdicts are
  for those. By the seed-0 numbers here, both meet the rule too.
- Free q2 (retrained) is the run's image sets trained again with the same recipe and seeds, because
  a later run overwrote its models ([details](docs/experiment_b.md#qwen35-9b-free-mode)).

</details>

### Blind discovery and stop rule v2

Fifteen more workflow-mode runs came after those 15. In the blind runs, b1 to b10, the code shows
each false-alarm photo to Qwen3.5-9B and asks what the detector's box holds, and the model plans
from its own names. Stop rule v2 was written after b1 to b5 had been scored, because two of them had
ended after one round. All 15 were scored at 0.25 only, where the control has 31.5%, so they do not
compare with the equal-recall column above.

| workflow mode, Qwen3.5-9B plans | runs | met the success rule | run by run | false alarms at 0.25: mean (lowest to highest run) | mAP50-95 |
|---|---|---|---|---|---|
| kinds named, first stop rule | w1 to w4 | 4 of 4 | ✅ ✅ ✅ ✅ | 20.9% (18.8 to 22.7) | 55.0 to 56.4 |
| kinds named, stop rule v2 | w5 to w9 | 5 of 5 | ✅ ✅ ✅ ✅ ✅ | 21.1% (18.6 to 22.5) | 55.5 to 58.2 |
| blind, first stop rule | b1 to b5 | 3 of 5 | ✅ ✅ ❌ ✅ ❌ | 27.7% (23.5 to 34.3) | 53.4 to 56.7 |
| blind, stop rule v2 | b6 to b10 | 3 of 5 | ✅ ❌ ❌ ✅ ✅ | 22.4% (19.5 to 25.9) | 54.7 to 56.7 |

- Under the first stop rule (b1 to b5), three runs cut false alarms by 5.1 to 8.0 points against the
  control. Run b5 cut them by 1.4 points, where the training seed alone moves them by 2.0 on
  average. Run b3 had 2.9 points more: its ten red pandas were asked for as pandas and trained on
  with a panda label. Runs b3 and b5 missed the success rule, b5 on mAP50-95 alone.
- Under stop rule v2 (b6 to b10), chosen after those results, all five runs cut false alarms, by 5.6
  to 12.0 points. Runs b7 and b8 missed the success rule on mAP50-95 alone: they cut false alarms by
  8.6 and 12.0 points, but were 1.4 and 1.3 points of mAP50-95 below the control, where the rule
  allows 1.
- 72% of the model's names are the kind Open Images gives the photo. Most of the others fit what the
  box holds, as judged by eye by Claude, a coding assistant, and not by a person.
- The two stop rules' rows differ in more than the rule: runs with v2 had more rounds and submitted
  more images. And v2 was chosen after the first rule's results, so its rows are not a planned test
  ([docs/experiment_b.md](docs/experiment_b.md#blind-discovery-and-stop-rule-v2),
  [reports/blind.md](reports/blind.md)).

## How it works

The repo is the agent's environment and evaluation harness. An MCP (Model Context Protocol) server
gives the agent its tools and keeps its budget. Any MCP client with a model behind it can be the
agent: Claude Code (Anthropic's agent app), another client, or this repo's own agent loop with a
local vision-language model. With the local model, everything runs on
[one Mac](docs/reproduce.md#the-machine). [docs/how_it_works.md](docs/how_it_works.md) has every
step of one run with its images, the image check, and how each agent was run.

In agent mode, no code picks the agent's next step. The agent decides what to generate (every
caption, a label or none, how many images), which image sets each training uses, when to stop, and
which model to submit. The repo draws each image, checks that it shows the animal it should, trains
with the fixed recipe, scores, and logs every tool call ([evidence/](evidence/README.md)).

<p align="center"><img src="reports/figures/how_it_works.svg" width="100%" alt="One run: the agent calls the MCP server's tools in turn. Find the mistakes (YOLO26n on D_dev), generate images (Z-Image-Turbo or FLUX 3 Klein), check them (OWLv2 and Qwen3.5-9B), retrain (YOLO26n), repeat while the budget lasts, then submit; outside the agent, the images are trained again and scored on D_test."></p>

In workflow mode, fixed code calls the same tools in the same order every round, and Qwen3.5-9B only
writes each round's image sets. The server's stop rule, or round 5, ends the run, and a fixed rule
picks the model to submit. In a blind run the tools give only the number of false alarms and the
photos. The code shows Qwen3.5-9B each photo and hands the planner its names.

<p align="center"><img src="reports/figures/how_workflow.svg" width="100%" alt="Workflow mode: fixed code calls the same tools in the same order every round. Qwen3.5-9B only writes each round's image sets; the code generates, checks and trains, stops by the server's rule and submits by a fixed rule; after the run the image sets are scored on D_test."></p>

## Limitations

- Only one task was measured, and the code is written for it, from the photo sets to the image check
  and the agent's task.
- No run had to find a new kind of look-alike. Outside the ten blind runs the tools named each false
  alarm's kind, and the blind runs are workflow mode only, with no agent running the loop.
- In seven of the ten blind runs, four under the first stop rule and three under v2, the planner
  asked for look-alikes as bears or pandas. In five of them, 32 such images passed the image check
  and were trained on with a bear or panda label in the submitted model
  ([details](docs/experiment_b.md#blind-discovery-and-stop-rule-v2)).
- There are few runs: two to five per agent and mode, each on one data seed. A run's submitted image
  sets were then trained on two more data seeds, three in all, at one training seed.
- A verdict is a yes or no on those three data seeds.
  [reports/uncertainty.md](reports/uncertainty.md) has the intervals the stored results allow. All
  22 runs that met the success rule keep its false-alarm part with a margin of 2.0 points, the
  training seed's noise. Five of them are closer to the rule's mAP50-95 limit than the 0.6 points
  the training seed moves mAP50-95 on average, and so are two runs that missed it. The report has
  no paired interval over the test photos: [evidence/](evidence/README.md) stores each model's
  counts, not its detections per photo.
- Equal recall and stop rule v2 were both added after earlier results were known. The git history
  cannot show that the success rule came first: the repo's first commit has the rule, but it was
  made after 11 of the first 15 runs.
- D_test is not untouched. Its labels were checked before the runs by Qwen3.5-9B, with Claude, a
  coding assistant, reviewing its disagreements with Open Images, and 42 of the 49 labels that check
  removed are on D_test photos. The same D_test scored every run, and image check v2, workflow mode,
  the blind setup and stop rule v2 were designed after earlier D_test results.
- Generated look-alikes were not compared with real photos of the same animals, though the pool the
  training photos were sampled from has unused ones.
- Only the task text kept the Opus 5.5 runs to the MCP tools. Claude Code's own shell and file tools
  stayed available and can read the test photos. Each session's manifest in
  [evidence/](evidence/README.md) lists the tools it called: the MCP tools, and once Claude Code's
  tool for loading their definitions.
- One attempt was discarded and run again as rounds q1. Its tool calls are in
  [evidence/](evidence/runs/rounds_invalid/q1_relative_root/manifest.json), in no report.

[docs/experiment_b.md](docs/experiment_b.md#limitations-in-detail) has more, and each of these in
detail.

## Run it

```bash
brew install uv
make setup                    # Python 3.12 and all dependencies
make check                    # ruff + pytest (270 tests, no models needed)
make verify                   # eight reports rebuilt from evidence/, no models needed
```

`make verify` fails if a byte of [reports/](reports/README.md) comes out different.
[evidence/](evidence/README.md) names the eight reports. CI ([ci.yml](.github/workflows/ci.yml)) has
ruff, the tests and `make verify` on a macOS runner, and ruff and the tests on a Linux one. The
`make verify` step and the Linux job are new in this version and have not run on CI yet.

Everything ran on [an Apple M3 Max with 36 GB](docs/reproduce.md#the-machine). The lock file targets
Apple Silicon, training uses PyTorch's MPS backend, and generation and the local Qwen model use MLX.
No model was run off the Mac. [docs/reproduce.md](docs/reproduce.md) has every experiment's
commands, the photo sets as lists of image ids, how long the steps take, and how to connect your own
agent.

## Also in this repo

| what | result |
|---|---|
| [Experiment A](docs/experiment_a.md): generated images for a COCO detector of three rare classes, fire hydrant, stop sign and parking meter | They helped most when real photos were few: on data seed 0, +4.7 mAP50-95 at 20 real photos per class, +0.2 at 100. Planning agents that aimed images at the dev set's weakest groups did no better on the test sets than as many generated images drawn at random. |
| [A training supervisor](docs/experiment_b.md#training-supervisor-an-agent-tunes-the-detector): Opus 5.5 tuned the detector's training recipe, with 8000 training steps and a false-alarm limit | Its recipe reached 58.6 mAP50-95 on D_test, +2.6 over the default recipe, +2.3 at the same training seed ([reports/tune.md](reports/tune.md)). A random search with the same budget found no recipe within the limit. |
| [Edge export](docs/edge.md): that detector as INT8 ONNX, with the detection head kept in FP32 | 3.4 MB, 1.7 points of mAP50-95 below the FP32 model, 36 ms on one CPU core. |
| A judge for Experiment A's images: Qwen3.5-9B, asked about each image | Its first version agreed with a person's labels no better than chance. Rebuilt, it reaches Cohen's kappa 0.45 on 187 images ([reports/judge_agreement.md](reports/judge_agreement.md)). |

## Docs, evidence and code

| what | where |
|---|---|
| one run step by step, and how each agent was run | [docs/how_it_works.md](docs/how_it_works.md) |
| Experiment B in full: the setup, every run, the limitations, the next experiment | [docs/experiment_b.md](docs/experiment_b.md) |
| every command, the photo sets and models as pinned, the steps' times, and the machine | [docs/reproduce.md](docs/reproduce.md) |
| what the agents did: every tool call, generation and training, what each run submitted, its own report, and the scores outside the agent | [evidence/](evidence/README.md) |
| where an agent's report and its log disagreed | [docs/agent_problem.md](docs/agent_problem.md) |
| reports with the numbers | [reports/](reports/README.md) |
| experiment steps and queues | [scripts/](scripts/README.md) |
| the module map, a run's files, how to add a run, where the stop rule is | [ARCHITECTURE.md](ARCHITECTURE.md) |
| code | [improve/](src/agentic_synth/improve/): the agent's environment (MCP server, the worker that runs each generation and training, the local Qwen loop, workflow mode). [tune/](src/agentic_synth/tune/): the training supervisor. [mcp_server.py](src/agentic_synth/mcp_server.py), [agent/](src/agentic_synth/agent/), [tools/](src/agentic_synth/tools/): Experiment A. [data/](src/agentic_synth/data/), [models/](src/agentic_synth/models/), [detector/](src/agentic_synth/detector/): data splits, models, detector training and scoring |

## Models and licence

| role | model | licence |
|---|---|---|
| text-to-image | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) via [mflux](https://github.com/filipstrand/mflux) | Apache-2.0 |
| text-to-image with a given box | [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) via mflux | FLUX Kommunity License v1.0, gated: non-commercial use; commercial generation of outputs only for users under US$5M of yearly revenue |
| judge, local agent | [Qwen3.5-9B 4-bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) via mlx-vlm / mlx-lm | Apache-2.0 |
| image check, labels for generated images | [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 |
| detector | Ultralytics YOLO26n on MPS | AGPL-3.0 |

- No trained detector is distributed ([model card](weights/README.md)). Part of the detectors'
  training data was generated with FLUX 3 Klein. Its licence allows non-commercial use, and the
  commercial generation of images only to users under a revenue limit. What it allows for a detector
  trained on such images is not settled here.
- COCO and Open Images photos are not redistributed. The bear and panda sets are published as lists
  of Open Images image ids ([data/yolo_bears/ids/](data/yolo_bears/ids/)), and the figures that show
  photos credit each one in [reports/ATTRIBUTION.md](reports/ATTRIBUTION.md).
- This repo's code is AGPL-3.0, because the detector training uses Ultralytics. Third-party models
  and datasets are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
