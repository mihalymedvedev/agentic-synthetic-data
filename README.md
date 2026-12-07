# agentic-synthetic-data

**A specialized object detector is trained for its target classes, then fooled by look-alikes.**
This repo works on that problem with generative active learning. A loop finds the current
detector's false alarms, generates training images of what it fires on, checks them, retrains, and
looks again. Where active learning picks real photos from a pool for a person to label, here a
text-to-image model draws the images and other models check them, so the loop needs no new photo
and no labelling by hand. It is aimed at a skewed training set, where the rare look-alikes have few
real photos, or none. One task is measured, a detector for bears and giant pandas:
[Active bearning](#active-bearning).

**In short**, on the test set's photos of look-alikes, at confidence 0.25:
- **Look-alikes with no box work.** 136 generated look-alike images, chosen by hand, cut false
  alarms to 21.3%, against 32.4% for the control, which gets 136 more generated bears and pandas
  instead. mAP50-95 stayed the same (56.2 and 56.0). No photo was collected or labelled for them.
- **The loop finds them blind.** With Qwen3.5-9B naming the false alarms from the photos itself, in
  a fixed workflow on one Mac, five runs averaged 23.7%, and five earlier ones, under a first stop
  rule that ends a run sooner, 27.1%. Three later runs, with the blindness enforced by the server
  and a stricter image check, averaged 20.5%. With the kinds named from Open Images' labels, five
  runs averaged 21.0%.
- **Without the loop, the same model does not find them.** Planning all 150 images at once from
  the task alone, before any false alarm, Qwen3.5-9B asked for no red panda, raccoon or skunk.
  Three such open-loop runs averaged 29.8%, within the noise of the control's 31.0% (the mean of
  its models at three training seeds), and none met the success rule.
- **Who runs the loop matters.** With the kinds named, Opus 5.5 as the agent met the success rule
  (fewer false alarms than the control, with mAP50-95 at most 1 point lower) in 4 of 4 runs,
  Qwen3.5-9B as the agent in 3 of 7, and Qwen3.5-9B in workflow mode in 9 of 9.
- **At the natural mix it is smaller.** The test set weighs the rare kinds up on purpose. At the
  training pool's mix the control has 15.2% false alarms, the 136 chosen by hand 8.2%, and the 13
  earlier runs that submitted images, with the kinds named, 8.8 to 17.5%.
- **Caveats:** one task, 3 to 5 runs per group, one test set that also informed later design
  choices, and no real-photo baseline yet ([TODO](TODO.md)).

[Active bearning](#active-bearning) | [Setup](#setup) | [Result](#result) | [How it works](#how-it-works) | [Limitations](#limitations) | [Run it](#run-it) | [Architecture](ARCHITECTURE.md)

<p align="center"><img src="reports/figures/agent_flow.svg" width="100%" alt="The agent finds the start model's mistakes, generates images, checks them and retrains, in a loop. False alarms: 32% for the start model, measured; about 20% after the loop, an illustrative figure, not one run's result"></p>

The figure shows the loop as it is now, with image check v2: OWLv2, with a vision-language model as
a second opinion. Its 32% is measured: the start model's false alarms at equal recall (31% at
confidence 0.25; both are defined under [Result](#result)). Its "about 20%" is illustrative, not one
run's result.

## Active bearning

The task: a YOLO26n detector for bears and giant pandas. Its look-alikes are seven kinds of animal
or toy, trained on with no box: red pandas, raccoons, skunks, cattle, teddy bears, dogs and cats.

<table>
<tr>
<td width="25%"><img src="reports/figures/bearning/bear_1.jpg" width="200" alt="A generated brown bear in a snowy forest, in a yellow box"><br><b>bear</b></td>
<td width="25%"><img src="reports/figures/bearning/bear_2.jpg" width="200" alt="A generated black bear by a pool, in a yellow box"><br><b>bear</b></td>
<td width="25%"><img src="reports/figures/bearning/panda_1.jpg" width="200" alt="A generated giant panda eating bamboo, in a yellow box"><br><b>giant panda</b></td>
<td width="25%"><img src="reports/figures/bearning/panda_2.jpg" width="200" alt="A generated giant panda in the snow, in a yellow box"><br><b>giant panda</b></td>
</tr>
<tr>
<td width="25%"><img src="reports/figures/bearning/red_panda.jpg" width="200" alt="A generated red panda on a rock"><br><b>red panda</b><br>1 to 3 of 200<br>false alarms: <b>61%</b></td>
<td width="25%"><img src="reports/figures/bearning/raccoon.jpg" width="200" alt="A generated raccoon on rocky ground"><br><b>raccoon</b><br>0 to 2 of 200<br>false alarms: <b>25%</b></td>
<td width="25%"><img src="reports/figures/bearning/skunk.jpg" width="200" alt="A generated skunk in the grass"><br><b>skunk</b><br>0 or 1 of 200<br>false alarms: <b>30%</b></td>
<td width="25%"><img src="reports/figures/bearning/dog.jpg" width="200" alt="A generated black and white dog among rocks"><br><b>dog</b><br>106 to 115 of 200<br>false alarms: <b>14%</b></td>
</tr>
</table>

All eight images are generated. Top: bears and giant pandas, drawn by FLUX 3 Klein at a given box
and boxed by OWLv2 (yellow). Bottom: look-alikes, drawn by Z-Image-Turbo and trained on with no box.
Under each look-alike: how many of a training set's 200 photos without a bear or panda show it, in
the three draws of real training photos (data seeds 0, 1 and 2), and the start model's false
alarms on the test photos of that kind at confidence 0.25 ([by kind](reports/bears_negatives.md)).

**A skewed training set.** A training set's 200 photos without a bear or panda are a random sample
of a pool of 37,320 Open Images train photos of the seven kinds, so they follow its mix: 168 to 177
dogs and cats, and 3 or 4 red pandas, raccoons and skunks in all. The whole pool has 11 photos of
skunks. The start model fires on the rarest kinds far more often than on dogs and cats: on 61% of
the test photos of red pandas and 25 to 30% of those of raccoons and skunks, against 14% of dogs and
7% of cats. Cattle, 14 to 26 of the 200, get 27%, and teddy bears, 3 to 5, get 20%. That does not
show rarity is the cause: a red panda also looks the most like a giant panda.

Generated images can fill that gap with no new photo collected or labelled. A look-alike needs no
box, so the caption it was drawn from is its label, and the image check confirms the animal is in
it. The test set takes its photos from the seven kinds in turn, so the rare kinds weigh about as
much as the common ones: 42 to 46 photos of each, and 65 of red pandas ([Result](#result) says
why). No agent sees it. With a balanced training set, or enough real photos of
the rare kinds, generated images would have no gap to fill. That case was not run
([in numbers](docs/experiment_b.md#the-premise-a-skewed-training-set)).

**The loop, blind.** In the blind runs no tool says what the detector fires on. Fixed code (workflow
mode) shows Qwen3.5-9B, a vision-language model running 4-bit on the same Mac, each false-alarm photo
of the dev set with the detector's box drawn in, and asks what the box holds. The model plans each
round's images from its own names. A round generates at most 30 images, checks them and trains
once. A run has at most 5 rounds and ends by a stop rule on the validation set. Nothing tells the
model that the training set is skewed: it sees only the detector's mistakes.

The reference is the same loop with the kinds named: the tools give each false-alarm photo's kind
from Open Images' labels, which are mostly but not always right. Both ran under two stop rules. The
first ends a run at its first weak round, one that adds less than 1.5 points of mAP50-95 on the
validation set and cuts its false alarms by less than 3 points. Two of the first five blind runs
ended after one round, so stop rule v2, which ends a run only after two weak rounds in a row, was
written then. It was fixed before the runs that use it, which have generation seeds no earlier run
had ([blind discovery](#blind-discovery-and-stop-rule-v2)).

**Reading the table.** The runs are named as in [evidence/](evidence/README.md): b1 to b13 are the
blind runs, w1 to w9 the same workflow with the kinds named, and o1 to o3 the open loop, which plans
once, before any false alarm ([all 36 runs](#setup)). All of them used image check v2, but b11 to
b13 v3; the v2 in the stop rule column is the stop rule's second version. A run takes
place on data seed 0, one draw of the real training photos. Its submitted images are trained again
with the real photos of data seeds 1 and 2, and on data seed 0 at another training seed, so that no
score comes from the model the run picked on the dev and validation sets. Every number is the mean
over the three data seeds. The control gets 136 more generated bears and pandas in place of
look-alikes, and it and the 136 chosen by hand are trained at the same seeds. A run meets the success
rule, fixed before the runs, if against the control it has fewer false alarms at 0.25, on average
and on at least 2 of the 3 data seeds, with mAP50-95 at most 1 point lower. For b11 to b13 and o1 to
o3 a stricter rule was fixed before their results: more than 2.0 points fewer false alarms than the
mean of the control's models at three training seeds. Each of the six has the same verdict under
both. Scored on the test set, at confidence 0.25, the mean of the runs (lowest to highest run):

| added to the start model's training set | who names the false alarms | stop rule | runs | met the success rule | false alarms at 0.25 | mAP50-95 |
|---|---|---|---|---|---|---|
| control: 136 more generated bears and pandas | - | - | - | - | 32.4% | 56.0 |
| open loop: Qwen3.5-9B's images, planned once: o1 to o3 | no one: no false alarm is shown | - | 3 | 0 | 29.8% (28.6 to 30.9) | 52.7 (51.2 to 54.6) |
| Qwen3.5-9B's images, blind: b1 to b5 | Qwen3.5-9B, from the photos | first | 5 | 3 | 27.1% (20.6 to 35.0) | 55.3 (53.3 to 57.1) |
| reference: Qwen3.5-9B's images, kinds named: w1 to w4 | the tools, from Open Images' labels | first | 4 | 4 | 21.0% (18.3 to 24.1) | 55.7 (55.2 to 56.4) |
| **Qwen3.5-9B's images, blind: b6 to b10** | **Qwen3.5-9B, from the photos** | v2 | 5 | **5** | **23.7%** (20.2 to 26.4) | 56.4 (55.3 to 57.8) |
| **the same, photos from the server, image check v3: b11 to b13** | **Qwen3.5-9B, from the photos** | v2 | 3 | **3** | **20.5%** (18.7 to 23.2) | 56.4 (55.7 to 57.5) |
| reference: Qwen3.5-9B's images, kinds named: w5 to w9 | the tools, from Open Images' labels | v2 | 5 | 5 | 21.0% (18.1 to 22.6) | 57.0 (55.2 to 58.5) |
| reference: 136 look-alikes chosen by hand, about 20 of each kind | a person, from the test set's list of kinds | - | - | - | 21.3% | 56.2 |

**What this shows.** Under the first stop rule, fixed before any run, the blind runs fell short:
**27.1%** against **21.0%** with the kinds named. Under stop rule v2, which lets a run go on through
one weak round, they came closer: **23.7%** against **21.0%**, from the control's **32.4%**, and
all five met the success rule. That is the weaker evidence: v2 was chosen after the first results,
and its runs also ran longer and submitted more images. If blind made no difference, the runs'
false alarms would be ordered at least as one-sidedly about 1 time in 18 under the first rule and
1 time in 21 under v2 (rank-sum test, one-sided). Every blind run with v2 cut false alarms, by 6.0
to 12.2 points. Two of them, b7 and b8, meet the success rule only with the models they did not
pick: the models they submitted on data seed 0 had 3.1 and 1.8 points less mAP50-95 and missed the
rule's limit. Neither of their submitted models was trained on a look-alike asked for as a bear or
panda. Five other blind runs' submitted models were, with 32 such images in all
([Limitations](#limitations)).

**Is it the loop?** Six runs on 2 December each changed one thing against b6 to b10, with a
stricter rule fixed before their results. In the open loop (o1 to o3) Qwen3.5-9B planned all 150
images once, from the task text alone, and saw no false alarm. Each plan put 100 images into bears
and pandas, and the rest into dogs and rocks, wolves, or a list of nearly 60 animals. None asked for
a red panda, a raccoon or a skunk, the kinds the start model fires on most, and the three runs
ended at **29.8%**, within the noise of the control's models. If the loop made no difference, all
three would have more false alarms than all five of b6 to b10 about 1 time in 56 (rank-sum test,
one-sided). In b11 to b13 the server, not the workflow's code, keeps the photos' kinds from the
planner, and image check v3 refuses a bear or panda set whose captions name another animal and
asks the vision-language model whether the image shows the set's animal. All three met both rules,
at **20.5%**. Three runs with two changes do not say which change, if either, did it
([details](docs/experiment_b.md#blindness-by-the-server-check-v3-and-the-open-loop)).

**What it does not show.**
- No run was tested on a new kind of look-alike. Apart from 2 dev photos and 13 test photos of
  other animals (wolverines, otters, seals and the like), the dev and test sets hold the same seven
  kinds, by construction. The blind runs gave those two dev photos names of their own, wolverine
  and Tasmanian devil, and four of them asked for wolverines.
- The generated look-alikes were not compared with real photos of the same kinds, though the pool
  has a few hundred red pandas and raccoons.
- Stop rule v2 was written after b1 to b5 had been scored on the test set, and the same test set
  scored the runs before and after it.
- The open loop was tried with Qwen3.5-9B only. A model that knows more about animals might plan
  the look-alikes without seeing the mistakes.

**One round, by an agent.** Before the blind runs, 15 runs had the tools name each false alarm's
kind, with Opus 5.5 or Qwen3.5-9B as the agent, or in workflow mode ([Result](#result)). Below are two
of the start model's mistakes, and what Opus 5.5's first run (a1) did about them.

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

Every detector in these runs is a YOLO26n, fine-tuned for 1000 steps with one fixed recipe from the
same base detector. This repo trained the base detector on 77 COCO classes, so it knows COCO's "bear" but not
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
many photos as a common one. D_val has only 10 skunks, all the pool had left, and D_test has more
red pandas than the others ([Result](#result)).

| set | photos | with a bear or panda | who sees it |
|---|---|---|---|
| D_dev, the dev set | 194 | 90 | the agent: numbers, and image sheets of the mistakes |
| D_val, the validation set | 380 | 180 | the agent, in rounds: numbers only, to decide when to stop |
| D_test, the test set | 581 | 242 | no agent: no MCP tool reaches it. It scores every run |

| term | meaning |
|---|---|
| look-alikes | Hard negatives: images of look-alike animals or toys, trained on with no label (an empty label file). The docs and reports call this "no box". |
| data seed, training seed | The data seed is the draw of real training photos. There are three: 0, 1 and 2. The training seed is the training's own randomness, such as batch order and augmentation. Every number here is the mean over the three data seeds, at training seed 0 on data seeds 1 and 2, and at training seed 1 on data seed 0, where a run's own training seed would repeat the model it picked (a1 and a2, whose models are of training seed 1, the other way round). |
| success rule | Fixed before the runs. Against the control: fewer false alarms at 0.25, on average and on at least 2 of the 3 data seeds, with mAP50-95 at most 1 point lower ([reports/improve.md](reports/improve.md), [reports/rounds.md](reports/rounds.md)). The rule with a minimum effect, fixed before the results of b11 to b13 and o1 to o3: against the mean of the control's models at training seeds 0, 1 and 2, more than 2.0 points fewer, on average and on at least 2 of the 3 data seeds ([reports/blind.md](reports/blind.md)). |
| free mode | The agent has 150 images and 4 trainings, to use in any order. |
| rounds | A run has at most 5 rounds, each of at most 30 images and one training. After a round the agent sees the new model's numbers on D_val and the stop rule's verdict, and decides whether to stop. |
| workflow mode | Fixed code runs the rounds and follows the stop rule. Qwen3.5-9B only writes each round's image sets. In a blind run, no tool says what is in the false-alarm photos. The open loop is workflow mode with one round of 150 images, planned before any false alarm. |
| stop rule | A weak round adds less than 1.5 points of mAP50-95 on D_val and cuts false alarms on D_val by less than 3 points. Under the first rule a run should stop at its first weak round, measured against the previous round's model. Under v2 it stops after two weak rounds in a row, each measured against the best D_val model so far. |

The 36 runs, named as in [evidence/](evidence/README.md), where free q1 is `improve/q1` and rounds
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
| b11 to b13 | the same, blind, with the photos from the server | workflow | v3 | v2 |
| o1 to o3 | the same, open loop: one round, planned before any false alarm | workflow, one round | v2 | - |

Image check v1 is OWLv2 alone. It dropped 111 of the 208 look-alikes that the Opus 5.5 runs
generated, so v2 adds a vision-language model as a second opinion
([reports/check.md](reports/check.md)). The runs with v2 also read a reworded task, which speaks of
"a look-alike animal" where the first eight runs' task named no animal. A comparison of v1 runs with
v2 runs carries that difference too ([details](docs/experiment_b.md#in-rounds-workflow-mode)).
Image check v3 also checks the bear and panda sets: their captions for other animals, and their
images with the vision-language model
([details](docs/experiment_b.md#blindness-by-the-server-check-v3-and-the-open-loop)).

## Result

The blind runs are in [Active bearning](#active-bearning) and, in detail,
[below](#blind-discovery-and-stop-rule-v2). The first 15 runs had the tools name each false alarm's
kind. They compare who runs the loop: Opus 5.5 or Qwen3.5-9B as the agent, or fixed code with
Qwen3.5-9B writing the image sets (workflow mode).

The table has those 15 runs, scored on D_test: 242 photos with 291 bears and pandas, and 339
photos with neither. 300 of the 339 were taken in turn from seven look-alike classes of Open
Images: teddy bear, red panda, raccoon, skunk, cattle, dog and cat. The other 39 are photos that
Open Images had also labelled bear or panda, kept after a label check removed that box: 22 red
pandas, 3 raccoons, 1 skunk, and 13 photos of another animal. The 136 look-alikes chosen by hand have
the same seven kinds. [docs/experiment_b.md](docs/experiment_b.md#an-agent-generates-the-training-images) has every
run as a chart and in detail.

| detector | runs | met the success rule | false alarms at equal recall | mAP50-95 |
|---|---|---|---|---|
| start model | - | - | 32% | 52.2 |
| control | - | - | 31% | 56.0 |
| 136 look-alikes chosen by hand | - | - | 22% | 56.2 |
| + Opus 5.5's images | a1, a2, c1, c2 | 4 of 4 | 19 to 25% | 55.6 to 60.1 |
| + Qwen3.5-9B's images, as the agent, check v1 | free q1, free q2, rounds q1, rounds q2 | 2 of 4 | 25% and 27%; both q1 runs submitted the start model | 57.0 and 55.1 |
| + Qwen3.5-9B's images, as the agent, check v2 | q3, q4, q5 | 1 of 3 | 25 to 32% | 53.2 to 56.1 |
| + Qwen3.5-9B's images, in workflow mode, check v2 | w1 to w4 | 4 of 4 | 21 to 25% | 55.2 to 56.4 |

- False alarms are the image-level false positive rate: the share of the test set's 339 photos
  without a bear or panda that get a detection. One point is 3.4 photos.
- Equal recall is matched recall. Each detector's threshold is set so that it finds as many bears
  and pandas as the control, at the same training seed, finds at 0.25: 78 to 83% of them. At a fixed threshold a detector can
  show fewer false alarms just by detecting less. The measure was added after the first eight runs
  had been scored at 0.25, and the 21 later runs, w5 to w9, the blind ones and the open loop, have
  only 0.25 (the table in [Active bearning](#active-bearning)).
- Changing only the training seed moves false alarms at equal recall by 2.6 points on average, and
  by up to 8.3.
- Look-alike images, not more bears and pandas, cut the false alarms: 136 of each give **22%** and
  **31%**, at the same mAP50-95. Opus 5.5 reached about the same level with no images chosen by
  hand, with **19 to 25%** in four runs of 1.0 to 2.2 hours, though its tools named each false alarm's
  kind. Its submitted sets had 19 to 114 images, 18 to 32
  of them look-alikes.
- Opus 5.5's images met the success rule in all four runs. Qwen3.5-9B was less reliable as the
  agent: three of its seven runs met the rule, and two submitted the start model.
- With the same image check, v2, one of three agent runs met the rule and all four workflow runs
  did. That does not rule out chance. Run w2 passed with 0.19 points of mAP50-95 to spare, where
  the training seed alone moves mAP50-95 by 0.6 on average. At equal recall the two groups overlap:
  q3, q4 and q5 have 28.0, 24.6 and 31.6%, the workflow runs 20.8 to 24.7%
  ([details](docs/experiment_b.md#in-rounds-workflow-mode)).
- D_test weighs the rare kinds up on purpose. Weighted by the training pool's mix instead, false
  alarms at 0.25 are 15.2% for the control and 8.2% for the 136 chosen by hand. The 13 of the first
  15 runs that submitted image sets of their own have 8.8 to 17.5%, and 12 of them are below the
  control. The estimate is coarse
  ([reports/matched_recall.md](reports/matched_recall.md#at-the-training-pools-mix-of-look-alikes)).

<details>
<summary>The 13 of the first 15 runs that submitted image sets of their own: generated images, mAP50, precision, recall, false alarms at 0.25</summary>

| run | trained on the real photos, plus | generated bears and pandas (labelled) | generated look-alikes (no label) | mAP50-95 | mAP50 | P | R | false alarms at 0.25 | false alarms at equal recall |
|---|---|---|---|---|---|---|---|---|---|
| - | nothing generated | 0 | 0 | 47.9 | 71.6 | 74.3 | 67.5 | 23% | 29% |
| - | the start set (start model) | 396 | 0 | 52.2 | 71.8 | 69.6 | 71.7 | 31% | 32% |
| - | the start set + 136 more bears and pandas (control) | 532 | 0 | 56.0 | 74.7 | 72.7 | 70.6 | 32% | 31% |
| - | the start set + the 136 look-alikes chosen by hand | 396 | 136 | 56.2 | 76.8 | 76.3 | 72.7 | 21% | 22% |
| a1 | the start set + Opus 5.5's images, free | 466 | 28 | 57.9 | 77.7 | 75.3 | 75.6 | 22% | 20% |
| a2 | the same | 492 | 18 | 60.1 | 79.0 | 76.5 | 75.1 | 27% | 19% |
| c1 | the start set + Opus 5.5's images, rounds | 440 | 32 | 58.9 | 79.6 | 75.6 | 76.4 | 22% | 20% |
| c2 | the same | 396 | 19 | 55.6 | 75.5 | 76.5 | 70.8 | 21% | 25% |
| free q2 | the start set + Qwen3.5-9B's images, free (retrained) | 516 | 28 | 57.0 | 75.7 | 76.9 | 72.8 | 23% | 25% |
| rounds q2 | the start set + Qwen3.5-9B's images, rounds | 396 | 14 | 55.1 | 75.4 | 75.3 | 71.6 | 28% | 27% |
| q3 | the same, check v2 | 411 | 10 | 53.5 | 73.6 | 74.2 | 69.5 | 24% | 28% |
| q4 | the same, check v2 | 396 | 30 | 56.1 | 76.7 | 73.3 | 74.8 | 22% | 25% |
| q5 | the same, check v2 | 426 | 0 | 53.2 | 73.4 | 73.3 | 71.0 | 29% | 32% |
| w1 | the start set + Qwen3.5-9B's images, workflow mode, check v2 | 416 | 39 | 55.6 | 76.3 | 77.2 | 71.2 | 18% | 21% |
| w2 | the same | 406 | 20 | 55.2 | 75.9 | 73.7 | 72.0 | 20% | 23% |
| w3 | the same | 421 | 30 | 55.6 | 76.3 | 74.8 | 71.2 | 24% | 25% |
| w4 | the same | 416 | 40 | 56.4 | 76.8 | 77.7 | 73.1 | 22% | 22% |

- mAP50-95, mAP50, P (precision) and R (recall) are Ultralytics' validation, x 100. P and R are
  taken at the confidence that maximizes F1, so R is not the 79% of the equal-recall column
  ([reports/val_metrics.md](reports/val_metrics.md)).
- Runs a1 and a2 submitted models trained at training seed 1. The reports' success verdicts use
  those on data seeds 1 and 2, and on data seed 0 the image sets trained again at seed 0. The rows
  here are at seed 0 on all three data seeds, and by them both meet the rule too.
- Free q2 (retrained) is the run's image sets trained again with the same recipe and seeds, because
  a later run overwrote its models ([details](docs/experiment_b.md#qwen35-9b-free-mode)).

</details>

### Blind discovery and stop rule v2

Fifteen more workflow-mode runs came after those 15. In the blind runs, b1 to b10, the code shows
each false-alarm photo to Qwen3.5-9B and asks what the detector's box holds, and the model plans
from its own names. Stop rule v2 was written after b1 to b5 had been scored, because two of them had
ended after one round. It was then fixed, and ten new runs with fresh generation seeds tested it:
b6 to b10 blind, and w5 to w9 with the kinds named. Six more came on 2 December: three blind runs
with the photos from the server and image check v3, and three open-loop runs. All 21 were scored at
0.25 only, where the control has 32.4%, so they do not compare with the equal-recall column above.

| workflow mode, Qwen3.5-9B plans | runs | met the success rule | run by run | false alarms at 0.25: mean (lowest to highest run) | mAP50-95 |
|---|---|---|---|---|---|
| kinds named, first stop rule | w1 to w4 | 4 of 4 | ✅ ✅ ✅ ✅ | 21.0% (18.3 to 24.1) | 55.2 to 56.4 |
| kinds named, stop rule v2 | w5 to w9 | 5 of 5 | ✅ ✅ ✅ ✅ ✅ | 21.0% (18.1 to 22.6) | 55.2 to 58.5 |
| blind, first stop rule | b1 to b5 | 3 of 5 | ✅ ✅ ❌ ✅ ❌ | 27.1% (20.6 to 35.0) | 53.3 to 57.1 |
| blind, stop rule v2 | b6 to b10 | 5 of 5 | ✅ ✅ ✅ ✅ ✅ | 23.7% (20.2 to 26.4) | 55.3 to 57.8 |
| blind, photos from the server, image check v3, stop rule v2 | b11 to b13 | 3 of 3 | ✅ ✅ ✅ | 20.5% (18.7 to 23.2) | 55.7 to 57.5 |
| open loop: one round, planned before any false alarm | o1 to o3 | 0 of 3 | ❌ ❌ ❌ | 29.8% (28.6 to 30.9) | 51.2 to 54.6 |

- Under the first stop rule (b1 to b5), three runs cut false alarms by 5.7 to 11.7 points against
  the control. Run b5 cut them by 2.3 points, about the 2.0 that the training seed alone moves them
  on average. Run b3 had 2.7 points more. It submitted no look-alikes, and its ten red pandas were
  asked for as pandas and trained on with a panda label; which of the two cost it was not tested.
  Runs b3 and b5 missed the success rule, b5 on mAP50-95 alone.
- Under stop rule v2 (b6 to b10), fixed before these runs, all five cut false alarms, by 6.0
  to 12.2 points, and all five met the success rule. Runs b7 and b8 met it by 0.65 and 0.27 points
  of mAP50-95. Scored with the models they submitted on data seed 0, which had 3.1 and 1.8 points
  less mAP50-95 there than their sets trained again, they were 1.4 and 1.3 points below the control,
  where the rule allows 1.
- Of the model's names for photos of the seven kinds, 72% (453 of 625) are the kind Open Images
  gives the photo. Most of the others fit what the box holds, as judged by eye by Claude, a coding
  assistant, and not by a person.
- The two stop rules' rows differ in more than the rule: runs with v2 had more rounds and submitted
  more images, so the two rules are not compared like with like. v2 was chosen after the first
  rule's results on D_test, and fixed before the runs that use it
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
picks the model to submit. In a blind run the tools give the number of false alarms and the photos,
each with what the detector took it for, but never what the photo shows. The code shows Qwen3.5-9B
each photo and hands the planner its names.

<p align="center"><img src="reports/figures/how_workflow.svg" width="100%" alt="Workflow mode: fixed code calls the same tools in the same order every round. Qwen3.5-9B only writes each round's image sets; the code generates, checks and trains, stops by the server's rule and submits by a fixed rule; after the run the image sets are scored on D_test."></p>

## Limitations

- Only one task was measured, and the code is written for it, from the photo sets to the image check
  and the agent's task.
- No run was tested on a new kind of look-alike: the dev and test sets hold the same seven kinds,
  apart from 15 photos of other animals. Outside the 13 blind runs and the open loop the tools named
  each false alarm's kind, and the blind runs are workflow mode only, with no agent running the loop.
- In seven of the first ten blind runs, four under the first stop rule and three under v2, the planner
  asked for look-alikes as bears or pandas. In five of them, 32 such images passed the image check
  and were trained on with a bear or panda label in the submitted model
  ([details](docs/experiment_b.md#blind-discovery-and-stop-rule-v2)). Image check v3, in b11 to
  b13, refuses such captions; none reached their submitted models.
- In 25 image sets of the 13 blind runs the planner copied the look step's answer, such as "A
  raccoon is in the red bounding box", into a caption, and for some the generator drew the animal in
  a red box. The look step's question has asked for no box since 2 December, after those runs
  ([details](docs/experiment_b.md#blindness-by-the-server-check-v3-and-the-open-loop)).
- There are few runs: two to five per group (agent or mode, image check, stop rule), each on one
  data seed. A run's submitted image
  sets were then trained on two more data seeds, three in all, at one training seed.
- A verdict is a yes or no on those three data seeds, against one model of the control on each.
  The control's false alarms alone have a standard deviation of 2.2 points from one training seed
  to another. [reports/uncertainty.md](reports/uncertainty.md) has the intervals the stored results
  allow. All 27 runs that met the success rule keep its false-alarm part with a margin of 2.0
  points, the training seed's noise. Nine of them are closer to the rule's mAP50-95 limit than the
  0.6 points the training seed moves mAP50-95 on average, and so are two runs that missed it. The report has
  no paired interval over the test photos: [evidence/](evidence/README.md) stores each model's
  counts, not its detections per photo.
- Equal recall and stop rule v2 were both chosen after earlier results were known. Stop rule v2 was
  then fixed before the runs that use it, which had fresh generation seeds. The git history
  cannot show that the success rule came first: the repo's first commit has the rule, but it was
  made after 11 of the first 15 runs.
- D_test is not untouched. Its labels were checked before the runs by Qwen3.5-9B, with Claude, a
  coding assistant, reviewing its disagreements with Open Images, and 42 of the 49 labels that check
  removed are on D_test photos. The same D_test scored every run, and image check v2, workflow mode,
  the blind setup and stop rule v2 were designed after earlier D_test results. So were check v3 and
  the open loop, whose rule was fixed before their own results.
- Generated look-alikes were not compared with real photos of the same animals, though the pool the
  training photos were sampled from has unused ones.
- Only the task text kept the Opus 5.5 runs to the MCP tools. Claude Code's own shell and file tools
  stayed available and can read the test photos. Each session's manifest in
  [evidence/](evidence/README.md) lists the tools it called: the MCP tools, and once Claude Code's
  tool for loading their definitions.
- One attempt was discarded and run again as rounds q1. Its tool calls are in
  [evidence/](evidence/runs/rounds_invalid/q1_relative_root/manifest.json), in no report.

[docs/experiment_b.md](docs/experiment_b.md#limitations-in-detail) has more, and most of these in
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

Everything except Opus 5.5 ran on [an Apple M3 Max with 36 GB](docs/reproduce.md#the-machine).
The lock file targets Apple Silicon, training uses PyTorch's MPS backend, and generation and the
local Qwen model use MLX. Opus 5.5 ran on Anthropic's servers, through Claude Code. No generation,
training or scoring was run off the Mac. [docs/reproduce.md](docs/reproduce.md) has every experiment's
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
| what Experiment B's agents and the training supervisor did: every tool call, generation and training, what each run submitted, its own report, and the scores outside the agent | [evidence/](evidence/README.md) |
| where an agent's report and its log disagreed | [docs/agent_problem.md](docs/agent_problem.md) |
| reports with the numbers | [reports/](reports/README.md) |
| what is still open: code changes, baselines, statistics | [TODO.md](TODO.md) |
| experiment steps and queues | [scripts/](scripts/README.md) |
| the module map, a run's files, how to add a run, where the stop rule is | [ARCHITECTURE.md](ARCHITECTURE.md) |
| code | [improve/](src/agentic_synth/improve/): the agent's environment (MCP server, the worker that runs each generation and training, the local Qwen loop, workflow mode). [tune/](src/agentic_synth/tune/): the training supervisor. [mcp_server.py](src/agentic_synth/mcp_server.py), [agent/](src/agentic_synth/agent/), [tools/](src/agentic_synth/tools/): Experiment A; Experiment B reuses its image generation and parts of its agent code. [data/](src/agentic_synth/data/), [models/](src/agentic_synth/models/), [detector/](src/agentic_synth/detector/): data splits, models, detector training and scoring |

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
- The COCO and Open Images datasets are not redistributed. The bear and panda sets are published as
  lists of Open Images image ids ([data/yolo_bears/ids/](data/yolo_bears/ids/)). Three Open Images
  photos (CC BY 2.0) appear, cropped, in figures, and
  [reports/ATTRIBUTION.md](reports/ATTRIBUTION.md) credits each one.
- This repo's code is AGPL-3.0, because the detector training uses Ultralytics. Third-party models
  and datasets are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
