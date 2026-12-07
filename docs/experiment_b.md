# Experiment B: bear and panda, and the agents

This page has the details behind the README's example: a detector for bears and giant pandas
that also boxes look-alike animals. Three studies use the same data:
- [Generated images and look-alikes](#generated-images-and-look-alikes): generated bears and
  pandas, and look-alikes chosen by hand, with no agent. This study made the agents' start
  model, the control and the 136 look-alikes chosen by hand.
- [An agent generates the training images](#an-agent-generates-the-training-images): the
  agents' runs, in free mode and in rounds, and workflow mode, where fixed code runs the rounds
  and the local model only plans the images. The last 15 runs are workflow mode again: with
  no tool naming the look-alikes
  ([blind discovery](#blind-discovery-and-stop-rule-v2)), and with a second stop rule.
- [Training supervisor](#training-supervisor-an-agent-tunes-the-detector): an agent tunes the
  training recipe instead of the data.

[Experiment A](experiment_a.md), an earlier one, used three rare COCO classes.

## The setup

- **Detector:** YOLO26n, a small YOLO model. Every training starts from the same base detector:
  a YOLO26n trained on 77 of COCO's 80 classes, all but Experiment A's three. Bear is one of
  them and giant panda is not: the base detector calls 45% of the test set's pandas a bear.
- **Fixed recipe:** 1000 training steps with Ultralytics' default settings. Every training here
  uses it, except where the training supervisor changes it.
- **Photos:** from Open Images V7, in sets that share no photo.
  - Real training photos: N per class with a bear or panda (N = 10 or 50), less the few that
    the label check (below) removed as toys, costumes, statues or unclear: 92 to 96 photos at
    N = 50. Plus 200 photos of look-alike animals with neither, a random sample of Open
    Images' look-alike photos, mostly dogs and cats
    ([below](#the-premise-a-skewed-training-set)); on a data seed, every training set gets
    the same 200. On data seed 2, two more of the N = 50 photos have neither, 202 in all:
    the label check removed their only box and the photos stayed.
  - D_dev, the dev set: 194 photos, 90 with a bear or panda and 104 without. The agents see it.
  - D_val, the validation set: 380 photos, for the runs in rounds ([below](#in-rounds)).
  - D_test, the test set: 242 photos with 291 bears and pandas, and 339 photos without a bear
    or panda. No agent sees it.
- **Look-alike animals:** teddy bears, red pandas, raccoons, skunks, cattle, dogs and cats. 13
  of D_test's 339 photos are different: Open Images labelled an animal in them bear or panda,
  and a check of the labels rejected that (wolverines, otters, seals and the like).
- **The label check:** Qwen3.5-9B, a vision-language model, answered on all 801 bear and panda
  boxes of D_test, D_dev and the N = 50 training photos. It disagreed with Open Images on 94.
  Those 94, and a random 48 of the 707 agreements, were then looked at on review sheets by
  Claude, a coding assistant, which followed Qwen's answer in 93 of the 94. The check's record,
  [label_fixes.json](../data/yolo_bears/label_fixes.json), names no review by a person. It
  removed 49 boxes and dropped 39 photos.
- **Data seed:** which real training photos a detector gets: three draws, seeds 0, 1 and 2.
  **Training seed:** the training's own randomness, such as batch order and augmentation.
- **AP:** mAP50-95 x 100, the mean of bear's and panda's AP.
- **False alarms and misses** are counted at the detector's default confidence threshold of
  0.25: a detection is a box at confidence 0.25 or more, and it finds a bear or panda if it
  overlaps its box at IoU 0.5 or more. **False alarms:** the share of D_test's 339 photos
  without a bear or panda that get a detection, that the detector fires on. **Missed:** the
  share of D_test's 291 bears and pandas that no detection finds. The
  [chart below](#an-agent-generates-the-training-images) and the README compare false alarms at
  equal recall instead; the tables here are at 0.25.

The photo sets at a glance, for the agents' runs below:

| set | images | with a bear or panda (boxes) | without one | who sees it | used for |
|---|---|---|---|---|---|
| real training photos | 292 to 296 | 92 to 96 (103 to 121) | 200 (202 on data seed 2) | the training only | every detector |
| the start set, generated | 396 | 396, drawn by FLUX 3 Klein at a given box, then boxed by OWLv2, an open-vocabulary detector | - | the training only | the start model and every detector after it |
| the agent's image sets, generated | at most 150 per run | the agent's choice | the agent's choice | the agent, as image sheets: grids of small images | its trainings |
| D_dev, the dev set | 194 | 90 (106) | 104 | the agent: numbers and image sheets | finding the mistakes |
| D_val, the validation set | 380 | 180 (218) | 200 | the agent, in rounds: numbers only | deciding when to stop, in rounds |
| D_test, the test set | 581 | 242 (291) | 339 | no agent: no MCP tool reaches it | scoring every run: the [README's Result](../README.md#result) |

### The premise: a skewed training set

The experiment starts from a training set that is skewed, and asks whether generated images
can straighten it out. The photos without a bear or panda are split in two ways
([data/bears.py](../src/agentic_synth/data/bears.py)):
- **The training photos follow Open Images' frequencies.** A training set's 200 are a random
  sample of the look-alike pool: the 37,320 Open Images train photos that show one of the
  seven kinds and no bear or panda, and that D_test and D_dev did not take. The pool is 55.0%
  dogs, 32.9% cats and 7.8% cattle. The other four kinds are 4.3% of it together: teddy bears
  2.6%, red pandas 0.83%, raccoons 0.82% and skunks 0.03%, 11 photos. So a training set has
  168 to 177 dogs and cats, and 3 or 4 red pandas, raccoons and skunks in all.
- **D_test, D_dev and D_val are balanced on purpose.** Their photos were taken from the seven
  kinds in turn, so a rare kind has about as many as a common one, and the sets measure the
  rare kinds as much as the common ones. D_test has more red pandas than that gives: 43 were
  taken in turn, and 22 more are photos that Open Images had also labelled bear or panda. The
  label check removed that box and the photo stayed, a red panda with no box. The same holds
  for 3 of D_test's raccoons and 1 of its skunks, and the 13 photos of no kind came that way
  too.

| look-alike kind | photos in the pool | share of the pool | in a training set, on data seeds 0, 1, 2 | D_dev | D_val | D_test | the start model fires on, of D_test's |
|---|---|---|---|---|---|---|---|
| dog | 20,529 | 55.0% | 115, 106, 107 | 14 | 31 | 43 | 14% |
| cat | 12,273 | 32.9% | 62, 69, 61 | 14 | 31 | 42 | 7% |
| cattle | 2,915 | 7.8% | 14, 18, 26 | 14 | 32 | 43 | 27% |
| teddy bear | 978 | 2.6% | 5, 3, 3 | 15 | 32 | 43 | 20% |
| red panda | 308 | 0.83% | 1, 2, 3 | 17 | 32 | 65 | 61% |
| raccoon | 306 | 0.82% | 2, 2, 0 | 14 | 32 | 46 | 25% |
| skunk | 11 | 0.03% | 1, 0, 0 | 14 | 10 | 44 | 30% |
| none of the seven | - | - | 0, 0, 2 | 2 | - | 13 | 79% |
| all | 37,320 | 100% | 200, 200, 202 | 104 | 200 | 339 | 31% |

The counts are the builds': [manifest.json](../data/yolo_bears/manifest.json)
(`pool_neg_by_kind`, `negatives_by_kind`) and
[val_manifest.json](../data/yolo_bears/val_manifest.json). The last column is at confidence
0.25, the mean of three data seeds ([reports/bears_negatives.md](../reports/bears_negatives.md)).
D_val has 10 skunks because the pool had no more.

- **What the agent is for.** The start model fires most on red pandas, which its training set
  has 1 to 3 photos of, and least on cats and dogs, which it has 168 to 177 of. The agent's job
  is to find such gaps on D_dev and fill them with generated images.
- **Where the method has nothing to do.** With a training set that has the kinds as D_test
  has them, or with plenty of real photos of the rare kinds in it, there would be no gap for
  generated images to fill. Neither was run here. The pool still has real photos that no set
  uses: 270 red pandas, 270 raccoons and 935 teddy bears, and no skunks. No detector was
  trained with them, so these results say what generated look-alikes do for a skewed training
  set, and do not compare them with real photos of the same animals.
- **At the pool's mix, the gain is smaller and less certain.** D_test's balance is a choice:
  it counts each kind about equally, where photos mixed as the pool is would be 88% dogs and
  cats. [reports/matched_recall.md](../reports/matched_recall.md#at-the-training-pools-mix-of-look-alikes)
  weights each kind's false alarms at 0.25 on D_test by the kind's share of the pool.
  - By that estimate the start model has 13.4% false alarms (9.6 to 16.3 over the three data
    seeds) and the control 15.2% (11.2 to 18.6). The 136 look-alikes chosen by hand have 8.2%
    (7.6 to 8.5): about 45% fewer than the control, and fewer on every data seed.
  - The 13 runs with image sets of their own have 8.8 to 17.5%. 12 are below the
    control's mean, and 2 are below the control on every data seed: Opus 5.5's free run 1
    (8.8%) and workflow run 1 (9.0%).
  - The estimate is coarse. D_test's 43 dog and 42 cat photos carry 88% of its weight: one
    dog photo is 1.3 points of it. The training seed alone moves it by 2.8 points on average
    and by up to 4.5. It is at the fixed threshold 0.25, not at equal recall, because the
    false alarms by kind were stored at 0.25 only.
  - Most of what the look-alikes gain on D_test is on the rare kinds, such as red pandas
    (from 65% for the control to 35% with the 136 chosen by hand), which the pool's mix
    hardly counts.

## Generated images and look-alikes

Before any agent, this study tested what generated images do here, with sets chosen by hand.
Reports: [reports/bears.md](../reports/bears.md) (the start set against real photos alone) and
[reports/bears_negatives.md](../reports/bears_negatives.md) (the look-alikes and the control).
- **S, the start set:** 396 bears and pandas drawn by FLUX 3 Klein, a text-to-image model, at a
  given box (the box is written into the caption), then boxed by OWLv2, an open-vocabulary
  detector: it boxes what a text query names. 4 of 400 images had no matching OWLv2 box and
  were dropped.
- **The 136 look-alikes chosen by hand:** seven kinds of look-alike, with no box: red panda,
  raccoon, skunk, cow, teddy bear (a toy), dog and cat. They are the seven Open Images classes
  that D_test's photos without a bear or panda were drawn from
  ([data/bears.py](../src/agentic_synth/data/bears.py)), so this set matches the test set's
  look-alikes by construction. Z-Image-Turbo, a fast text-to-image model, drew them from
  captions alone, in the same eight settings as the generated bears and pandas (a zoo
  enclosure, a forest clearing, a snowy slope, ...). OWLv2 checked each one: an image was
  dropped if OWLv2 called anything in it a bear or giant panda, or did not find the image's own
  animal. For red pandas only a bear counted, since OWLv2 scores red pandas higher as giant
  pandas. 4 of 140 were dropped, and the kept ones were also looked at on contact sheets.
- **The control:** 136 more bears and pandas, drawn by Z-Image-Turbo in the same settings and
  boxed by OWLv2, so that both get the same number of images.

| training set | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| 10 real photos per class | 23.1 (22.8 to 23.5) | 6% | 64% |
| + S | 43.5 (41.1 to 47.2) | 20% | 35% |
| + S + the 136 look-alikes | 44.7 (42.4 to 49.0) | **10%** | 40% |
| + S + the control's 136 bears and pandas | 44.8 (42.5 to 46.7) | 18% | 34% |
| 50 real photos per class | 47.9 (45.5 to 50.1) | 23% | 23% |
| + S: the agents' start set | 52.2 (50.9 to 54.6) | 31% | 22% |
| + S + the 136 look-alikes | **56.1** (54.7 to 56.9) | **20%** | 21% |
| + S + the control's 136 bears and pandas | 56.0 (55.2 to 57.1) | 31% | 21% |
| S only (1 data seed) | 30.0 | 9% | 61% |

D_test. Mean (range) over three data seeds, one training each; S alone has one data seed. Every
row is at training seed 0. The agents' sections below score data seed 0 at training seed 1, a
model no run picked, and the control and the 136 look-alikes at that training seed too: there
they have 32% and 21% false alarms, at AP 56.0 and 56.2.

![Generated training images. Top: the start set S, drawn by FLUX 3 Klein at a given box, with OWLv2's boxes in yellow. Bottom: look-alikes with no box, drawn by Z-Image-Turbo: red panda, raccoon, skunk, teddy bear toy, cow, dog, cat](../reports/figures/bears_examples.jpg)

![AP against false alarms, at 10 and 50 real photos per class: S raises both; the look-alikes cut false alarms at the same AP; the control does not](../reports/bears_tradeoff.png)

In the chart, up is better AP and left is fewer false alarms.
- S moves each detector up and to the right.
- After that, the look-alikes (blue) and the same number of extra bears and pandas (orange)
  raise AP by about as much. Only the look-alikes move the detector left.

- **S.** Paired by data seed (each data seed's change, then the mean), it adds +20.4 points of
  AP at N = 10 (range +18.3 to +23.7) and +4.3 at N = 50 (+3.1 to +5.3). Pandas called a bear
  fall from 45% (the base detector) to 3% or less. But the detector also fires on more photos
  without a bear or panda: +14 points at N = 10, +8 at N = 50.
- **The look-alikes against the control.** AP is the same (-0.1 at N = 10, +0.0 at N = 50).
  False alarms fall by 8 points at N = 10 and by 11 at N = 50 (paired range -12.7 to -8.8).
  - At N = 50 the detector misses no more bears and pandas (-0.8 points).
  - At N = 10 it misses 5.5 points more: with so few real photos, the look-alikes make the
    detector more cautious.
- **Net, at N = 50.** S plus the look-alikes beats real photos alone by +8.2 points of AP (+4.6
  to +11.4). It also has fewer false alarms than real photos alone (20% against 23%), where S
  alone had raised them to 31%.
- **Red pandas are the hardest look-alike.** The detector trained on 50 real photos per class
  and S fires on 61% of D_test's red pandas. With the 136 look-alikes that is 33%; with the
  control, 64%. The 13 photos whose label was rejected stay at 79%, since no look-alikes of
  those animals were generated.
- **The 136 extra images raise AP by +3.8 at N = 50 either way**, whether they are look-alikes
  or more bears and pandas. S was not saturated. A likely reason is that Z-Image-Turbo's images,
  drawn from a caption alone, add variety that S's images, drawn at a given box, lack; this was
  not tested.
- **Caveats.** False alarms are measured at one confidence threshold, 0.25. The detector trained
  on 10 real photos per class alone has few false alarms mostly because it rarely fires at all
  (64% missed). The look-alikes and the control each come from one generation seed.

## An agent generates the training images

Can an agent work out by itself what a detector gets wrong, and generate images that fix it on
a test set it never sees? The agent starts from the start model: the detector trained on 50 real
photos per class and S (AP 52.2 above). It works through an MCP (Model Context Protocol) server,
`asd-improve`, which any MCP client can drive. Two agents ran the task: Opus 5.5 in Claude Code
(Anthropic's agent app), and Qwen3.5-9B on the same Mac as everything else. Each ran it twice
in free mode, with the whole budget to use in any order, and twice in rounds
([below](#in-rounds)). Later, with the image check v2, Qwen3.5-9B ran in rounds three more
times, and four times in workflow mode, where fixed code runs the rounds and the model only
writes each round's image sets ([below](#in-rounds-workflow-mode)). Fifteen more workflow-mode
runs came next: ten in which no tool names the look-alikes, and ten with a second stop rule,
five of them both ([below](#blind-discovery-and-stop-rule-v2)). Six came last: three more blind
runs with a stricter image check, and three open-loop runs that plan once, before any false
alarm ([below](#blindness-by-the-server-check-v3-and-the-open-loop)).

The chart shows the first 15 runs' false alarms on D_test at equal recall: the share of photos
without a bear or panda that still get a box, with each detector's threshold set so that it
finds as many bears and pandas as the control, at the same training seed, finds at 0.25: 78 to
83% of them. Data seed 0 is scored with a model the run did not pick (Scoring, below). "(retrained)" is
Qwen's free run 2, whose image sets were trained again ([below](#qwen35-9b-free-mode)).
"(check v2)" marks the seven runs with the image check's second version
([below](#in-rounds-workflow-mode)). The 21 later runs were scored at 0.25 only and are not in
the chart.

```mermaid
%%{init: {"xyChart": {"height": 810, "yAxis": {"showLabel": false, "showTick": false, "showAxisLine": false}}, "themeVariables": {"xyChart": {"plotColorPalette": "#868e96, #d55e00, #009e73, #0072b2"}}}}%%
xychart-beta horizontal
    title "False alarms on D_test, at equal recall"
    x-axis ["start model: 32%", "control, 136 more bears and pandas: 31%", "Qwen, run 1 (start model): 32%", "Qwen, run 2 (retrained): 25%", "Qwen in rounds, run 1 (start model): 32%", "Qwen in rounds, run 2: 27%", "Qwen in rounds, run 3 (check v2): 28%", "Qwen in rounds, run 4 (check v2): 25%", "Qwen in rounds, run 5 (check v2): 32%", "Qwen in workflow mode, run 1 (check v2): 21%", "Qwen in workflow mode, run 2 (check v2): 23%", "Qwen in workflow mode, run 3 (check v2): 25%", "Qwen in workflow mode, run 4 (check v2): 22%", "Opus 5.5, run 1: 20%", "Opus 5.5, run 2: 19%", "Opus 5.5 in rounds, run 1: 20%", "Opus 5.5 in rounds, run 2: 25%", "136 look-alikes chosen by hand: 22%"]
    y-axis "share of photos without a bear or panda that get a box" 0 --> 35
    bar [31.7, 31.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 22.2]
    bar [0, 0, 31.7, 24.7, 31.7, 27.4, 28.0, 24.6, 31.6, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    bar [0, 0, 0, 0, 0, 0, 0, 0, 0, 20.8, 23.3, 24.7, 21.9, 0, 0, 0, 0, 0]
    bar [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.3, 19.5, 19.8, 25.0, 0]
```

### The task and the tools

Each run is a fresh session of the agent with the task prompt
([prompts/improve_agent.md](../prompts/improve_agent.md)). The runs went one after the other,
and none saw another's work.
- **Tools:**
  - `get_task` gives the task: the goal, the two metrics (AP and false alarms) and the budget.
  - `evaluate` gives a model's numbers on D_dev, with the false alarms counted for each
    look-alike kind, and `show_failures` **image sheets** (grids of small images) of its worst
    false alarms, misses or bear-panda mix-ups, with the boxes drawn in and each animal's
    species.
  - `generate_images` makes a set of bears or pandas with boxes, or of any other subject with no
    box, from the agent's captions, one per image. Every image is checked before it can be
    trained on (below), and `show_images` shows a set's kept or dropped images.
  - `train` trains the detector on the real photos, the start set and the image sets the agent
    names, with the fixed recipe, and gives the new model's numbers on D_dev. In free mode the
    agent also picks the training seed.
  - `wait` waits for a generation or training to finish, `status` lists the sets, models and
    budget so far, and `submit_final` submits one model with a written report.
- **The image check, v1:** a bear or panda image is kept if OWLv2 finds the animal at 0.3 or
  more; its boxes become the labels. For an image with no box, OWLv2 labels each box bear,
  giant panda or the one subject the agent gave the whole set, whichever scores highest. The
  image is dropped if a box is labelled bear or giant panda at 0.3 or more (if the set's
  subject is "red panda", only bear counts), and kept only if a box is labelled the subject at
  0.2 or more
  ([reports/check.md](../reports/check.md)). The code now has v2, described below.
- **Budget:** 150 generated images and 4 trainings. The agent sees D_dev only. Each Opus 5.5
  session took about 2.2 hours.
- **What the task said:** the goal, the two metrics and the tools. It also gave the lesson from
  Experiment A: image sets aimed narrowly at the groups of objects the detector missed most on
  its dev set, such as small or blurry ones, did not carry over to the test sets.
  - For the first eight runs it named no failure type and no animal. Of images with no box it
    said: "any other subject (an animal, an object, a scene)".
  - For the seven later runs (check v2) it did. With the image check v2 that paragraph was reworded
    to "any other subject (a look-alike animal, an object)", with the example "raccoon" for
    "A raccoon on a log", and `generate_images` got one more argument, `animals`
    ([below](#in-rounds-workflow-mode)).
- **What the agents were told not to do:** read files or run commands. Only the task said so:
  Claude Code did not block its own tools. The Opus 5.5 transcripts show only the `asd-improve`
  tools, plus one call each to Claude Code's tool for loading their definitions (`ToolSearch`).
- **Scoring:** outside the agent's tools. The image sets behind the submitted model were trained
  again on data seeds 1 and 2, and on data seed 0 at another training seed, and the three models
  were scored on D_test. The run picked its submitted model on D_dev (and D_val, in rounds), so
  on data seed 0 the model it submitted is not scored: a training at its own seeds can repeat it
  to the last digit. The control and the look-alikes chosen by hand are scored at the same
  training seeds: 1 on data seed 0, 0 on seeds 1 and 2 (`configs/runs.toml`: `seed0`).
- **Success, fixed before the runs:** fewer false alarms than the control, on average and on at
  least 2 of 3 data seeds, with mean AP at most 1 point below the control's. The false alarms
  are the ones at confidence 0.25, not at equal recall. The git history cannot show that the
  rule came first: the repo's first commit was made after 11 of the 15 runs. It has the rule,
  and it predates the last four runs, q4, w3, q5 and w4
  ([below](#in-rounds-workflow-mode)).

```mermaid
flowchart TD
    nTask["get_task<br/>goal, metrics, budget: 150 images, 4 trainings"]
    nTask --> nFail["evaluate, show_failures<br/>D_dev numbers and image sheets"]
    nFail --> nGen["generate_images<br/>a caption per image: bears and pandas with boxes, or any animal with no box"]
    nGen --> nCheck["image check (OWLv2), show_images<br/>kept and dropped images"]
    nCheck -- "budget left" --> nGen
    nCheck --> nTrain["train<br/>real photos + start set + chosen sets, fixed recipe"]
    nTrain -- "the new model's failures" --> nFail
    nTrain -- "budget spent" --> nSub["submit_final<br/>one model and a written report"]
    nSub --> nOut["Outside the agent: its sets trained again on data seeds 0, 1 and 2, scored on D_test"]
```

### Opus 5.5, free mode

Two runs, run 1 and run 2. The [step-by-step figure](how_it_works.md#one-run-step-by-step)
follows run 1, with images from its logs.

| training set (D_test, mean of 3 data seeds) | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| the start model: 50 real photos per class + S | 52.2 (50.9 to 54.6) | 31% | 22% |
| + the control's 136 bears and pandas | 56.0 (55.2 to 57.1) | 31% | 21% |
| + the 136 look-alikes chosen by hand | 56.1 (54.7 to 56.9) | **20%** | 21% |
| + run 1's 98 images | 57.9 (57.3 to 58.9) | 22% | 20% |
| + run 2's 114 images | **60.1** (59.8 to 60.4) | 27% | **18%** |

Every row is trained at training seed 0. Both runs submitted models trained at training seed 1:
run 1 58.2 (56.7 to 58.9), run 2 59.6 (59.4 to 59.8). The table shows their image sets trained
again at seed 0, so that they differ from the control only in the data. The success verdicts
listed in [reports/improve.md](../reports/improve.md) use the submitted seed-1 models on data
seeds 1 and 2, and on data seed 0 the image sets at seed 0, a model the run did not pick: false
alarms -8.3 and -5.6 points against the control, AP +2.4 and +3.9. Its training-seed check has
the seed-0 numbers, which the text below uses: by them both runs meet the rule too.

Report: [reports/improve.md](../reports/improve.md), with each run's own report
([run 1](../reports/improve_a1_report.md), [run 2](../reports/improve_a2_report.md)).

- **Both runs found the look-alike problem.**
  - Each looked at the false-alarm sheet early: run 1 at its fifth call, run 2 first, straight
    after the numbers.
  - Each named the same animals: red pandas, raccoons, skunks, lemurs, a wolverine.
  - Each spent its first set on such animals with no box (run 1: 60 images, run 2: 54).
- **Both also fixed misses.**
  - Both saw that most misses were large, close-up bears and pandas. 83% of D_dev's boxes are
    large, at least 15% of the photo's area, but two thirds of S's boxes, drawn at given
    boxes, are small or medium.
  - Both generated close-ups, polar bears lying or swimming, and pandas half hidden in bamboo.
    Over 90% of their boxes are large.
- **Both pass the success rule, by different routes.**
  - Run 1 kept 28 look-alikes after the check. It cut false alarms by 9.4 points against the
    control (lower on all 3 data seeds), nearly as far as the 136 look-alikes chosen by hand,
    with +1.9 AP.
  - Run 2 kept 18 look-alikes and 96 bears and pandas. It cut false alarms by 4.7 points (lower
    on all 3 data seeds). It gained the most AP, +4.1 over the control and +7.9 over the start
    model, with the narrowest range over the data seeds.
  - Run 2's 60.1 is above the training supervisor's recipe
    ([below](#training-supervisor-an-agent-tunes-the-detector)) on the 136 look-alikes chosen by
    hand (58.6). The two were not combined.
- **The runs checked their own evidence.**
  - Both spent trainings on a second training seed before trusting a gain. The task gave two
    start models, at training seeds 0 and 1, which differ by about 2.5 AP on D_dev.
  - Run 1 trained once without its look-alikes: D_dev false alarms rose to 31.7%, against 15.4%
    with them, at the same training seed.
  - Run 2 flagged its own submitted model as the best of four D_dev results, and so likely
    optimistic.
- **The image check blocked the hardest look-alikes.** v1 dropped 7 of 8 generated red pandas
  for run 1 and 17 of 18 for run 2, because OWLv2 sees a giant panda in a red panda. This is a
  flaw in the tool, not in the agents:
  - v1 lets a red panda through only when the set's subject is "red panda", and both runs asked
    for a generic subject ("animal", "look-alike animal");
  - both runs diagnosed it in their reports and proposed comparing OWLv2's scores instead;
  - check v2, in the code now, does that for each image, with a local vision-language model as
    a second opinion. Each image without a box comes with the animal its caption shows, and the
    caption must name it. It is dropped if OWLv2 does not find that animal (at 0.2), or if OWLv2
    scores a box as a bear or giant panda at 0.3 or more and above the animal, and Qwen3.5-9B
    also answers yes to "Is there a bear or a giant panda in this picture?". v2 keeps 206 of the
    208 look-alikes the four Opus 5.5 runs generated ([reports/check.md](../reports/check.md));
  - red pandas still fire on D_test: 42% (run 1) and 48% (run 2), against 64% for the control
    and 33% for the 136 look-alikes chosen by hand;
  - trained again with the look-alikes v2 keeps, 7 and 17 red pandas among them, the two runs'
    sets fire on 33% and 15% of the red pandas, and gain 3.1 and 2.7 points of AP
    ([reports/check.md](../reports/check.md#retrained-with-the-look-alikes-v2-keeps)).
- **Why it worked here and not in Experiment A.**
  - Here the failure is systematic and has a name.
  - The tool shows the failure images, not only numbers.
  - The agent can generate the thing the detector confuses, with no box.
  - In Experiment A the agents aimed at the dev set's weakest groups of objects, from text
    descriptions, and the gains did not carry over to the test sets.
- **Caveats.**
  - Two runs, one session each.
  - Each run picked its model on D_dev.
  - Both runs submitted models trained at training seed 1, and the control is at seed 0. The
    start model alone gains 1.8 AP at training seed 1 (+0.2 to +4.1 per data seed; Qwen's free
    run 1, below, submitted exactly that model). Trained again at seed 0, both runs' image sets
    kept their gains (the table above).
  - False alarms are measured at one confidence threshold, 0.25.
  - Some of the generated look-alikes (raccoons, skunks) are animals that D_test shows, as in
    the set chosen by hand.

### Qwen3.5-9B, free mode

Qwen3.5-9B, quantized to 4 bits, ran on the same Mac with Apple's MLX; Experiment A's image
judge is the same model. It drove the same MCP server through this repo's own client,
[qwen_agent.py](../src/agentic_synth/improve/qwen_agent.py), with the same prompt, tools and
budget. It saw the image sheets too; the last three images stay in its context. The model is
loaded for each step, one answer with its tool calls, and freed while generation and training
run. Two runs, run 1 and run 2, one after the other: 1.1 and 2.1 hours, 19 and 38 steps.

| D_test, mean of 3 data seeds | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| + the control's 136 bears and pandas | 56.0 (55.3 to 57.1) | 32% | 20% |
| run 1: none of its 150 images passed the check | 54.1 (51.9 to 55.4) * | 30% | 21% |
| + run 2's 148 images: 60 bears, 60 pandas, 28 red pandas | 57.0 (55.5 to 58.6) | 23% | 21% |

\* Run 1 submitted the start model, trained at training seed 1. At seed 0 the start model
gives 52.2.

On data seed 0, run 2's row is its sets trained again at training seed 1, a model the run did
not pick, and the control's is at training seed 1 too.

The Qwen runs in rounds later saved their models under the same file names and overwrote these.
Run 2's image sets were then trained again with the same recipe and seeds. On data seeds 1 and
2 the retrain repeated the original to the last digit; on data seed 0 it has 15% false alarms,
the original model 23%. The README's Result has the retrains on data seeds 1 and 2 and the sets
at training seed 1 on data seed 0: AP 57.0, 23% false alarms at 0.25 and 25% at equal recall,
with each detector's threshold set to find as many bears and pandas as the control does at
0.25. Over the three data seeds, the original models averaged AP 58.0, mAP50
76.5 and 23% false alarms at 0.25 ([stored results](../evidence/runs/improve/final/)).

- **Run 2 passed the success rule:** 9.0 points fewer false alarms than the control (lower on
  all 3 data seeds), AP +1.0. With its original model on data seed 0 too, against the control at
  training seed 0, it passes as well: 8.8 points fewer, AP +2.0. Run 1 did not pass.
- **Both runs found the red pandas.** Each opened the false-alarm sheet on its third call and
  named red pandas as the main problem. Run 2 asked for "red panda" by name, with captions such
  as "a red panda in a tree", and the check kept 28 of 30. Red-panda false alarms on D_test fell
  to 30% with its original models, all at training seed 0: control 64%, the look-alikes chosen by hand 33%, Opus 5.5's runs 42% and 48%.
- **Run 2's bears and pandas were generic.** It looked at the large and medium misses, then
  asked for 60 bears and 60 pandas with the tool's built-in captions. Misses stayed near the
  control's level (22% against 21%); Opus 5.5's close-ups brought them down to 20% and 18%.
- **Run 1 misread the generate tool, and did not check.** The tool says each caption is the
  whole text one image is drawn from, and must show the subject. Run 1 passed scene fragments
  ("in the snow", "in a tree"), so the generator drew empty scenes and the check dropped all
  150 images. It never
  looked at the dropped images, made the same mistake three times, and wrote in its report that
  OWLv2 cannot detect pandas. It submitted the start model with all 4 trainings unused.
- **Run 2 misdescribed its repeats.** With the images spent, it trained the same sets twice more
  "with a different seed", but never passed the seed, so all three ran at seed 0. Its report
  says its third training used seed 1. It submitted the best of the three on D_dev.
- **Same inputs, four results.** Those three trainings had the same data, seed and steps, and
  gave D_dev AP 59.4, 60.9 and 59.7; the same training, run again later for the retrain, gave
  62.1. Training on PyTorch's MPS backend, Apple's GPU, is not guaranteed to repeat, even with
  Ultralytics' deterministic flag: PyTorch warns that one operation in the backward pass has no
  deterministic version. Some repeats did match to the last digit: run 2's sets on data seeds 1
  and 2, and Opus 5.5 run 2's final sets at training seed 0. The same repeat for Opus 5.5's run
  1 did not.
- **What this shows.** A 9B model running locally can follow the loop: read failure images,
  generate, train, submit. Its tool calls were well formed, except two final reports that ran
  past the token limit and were retried. What it lacks is checking its own results: the Opus 5.5
  runs looked at their dropped images, and Opus 5.5's run 1 trained once without its look-alikes
  to see what they did; Qwen took tool results at face value. One run of two worked.

Report: [reports/improve.md](../reports/improve.md), with each run's own report
([run 1](../reports/improve_q1_report.md), [run 2](../reports/improve_q2_report.md)).

### In rounds

Does the agent do better when it works in rounds, checks each round on a set it never sees
photos of, and stops when a round no longer helps? Two more Opus 5.5 runs ran the same task in
rounds, then two Qwen3.5-9B runs on the same Mac. The setup was fixed before the runs; the
git history cannot show that, since the repo's first commit came after all four.
- **A round:** look at D_dev's failures (numbers and image sheets), generate at most 30 images,
  then train. By default a training uses the real photos, the start set and every image kept so
  far; the agent may name other sets. The training seed is fixed at 0, so rounds differ only in
  their data.
- **D_val, the validation set:** after each round the agent sees the new model's AP and false
  alarms on D_val, 380 more Open Images photos: 90 with a bear, 90 with a panda and 200 with a
  look-alike animal. It shares no photo with the other sets. The agent sees D_val's numbers,
  never its photos ([build_val.py](../scripts/build_val.py)).
- **Stop rule:** a round that adds less than 1.5 AP on D_val and cuts its false alarms by less
  than 3 points should be the last. The server says after each round whether the rule is met;
  the decision is the agent's.
- **Budget:** at most 5 rounds, 150 images in all, as in free mode.
- **Scoring and success:** as in free mode. The submitted image sets were trained again on data
  seeds 1 and 2, and at training seed 1 on data seed 0, and scored on D_test, against the
  control at the same training seeds.

| run, round | generated images in the training | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|
| start model | 0 | 52.3 | 22.5% | |
| Opus 5.5 run 1, round 1 | 27 | 53.9 | 14.5% | not met |
| Opus 5.5 run 1, round 2 | 55 | 55.9 | 14.0% | not met |
| Opus 5.5 run 1, round 3 (submitted) | 76 | 57.7 | **8.5%** | not met |
| Opus 5.5 run 1, round 4 | 106 | **58.1** | 10.5% | met |
| Opus 5.5 run 2, round 1 (submitted) | 19 | 55.3 | **13.0%** | not met |
| Opus 5.5 run 2, round 2 | 49 | 54.9 | 15.0% | met |
| Qwen run 1, round 1 | 30 | 53.0 | 19.5% | not met |
| Qwen run 1, round 2 | 30 | 52.1 | 23.0% | met |
| Qwen run 2, round 1 | 30 | 50.9 | 19.5% | not met |
| Qwen run 2, round 2 (submitted) | 14 | 54.5 | 16.5% | not met |
| Qwen run 2, round 3 | 30 | 52.6 | 20.0% | met |

Qwen's run 1 submitted the start model trained at training seed 1 (D_val 54.1, 20.5%), which
the task lists next to the seed-0 start model to show the training noise.

| D_test, mean of 3 data seeds | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| + the control's 136 bears and pandas | 56.0 (55.3 to 57.1) | 32% | 20% |
| + the 136 look-alikes chosen by hand | 56.2 (54.7 to 57.4) | **21%** | 20% |
| + Opus 5.5 run 1's 76 images | **58.9** (58.6 to 59.4) | 22% | **18%** |
| + Opus 5.5 run 2's 19 images | 55.6 (54.2 to 58.0) | 21% | 20% |
| Qwen run 1: the start model, training seed 1 | 53.9 (51.8 to 55.1) | 31% | 21% |
| + Qwen run 2's 14 red pandas | 55.1 (53.1 to 56.6) | 28% | 20% |

- **Both Opus 5.5 runs passed the success rule.** Run 1 cut false alarms by 10.4 points
  against the control and run 2 by 10.9, lower on all 3 data seeds for both. Run 1 gained 2.9
  AP; run 2 was 0.4 below the control, within the rule's 1-point margin.
- **Both Opus 5.5 runs followed the stop rule.** Run 1's fourth round added 0.4 AP on D_val and
  raised its false alarms by 2 points; run 2's second round lost 0.4 AP and also raised them by
  2. Each stopped there, and submitted the round with the fewest D_val false alarms rather than
  the last one.
- **Qwen passed once.** Run 2 cut false alarms by 4.2 points against the control, lower on all
  3 data seeds, at 0.95 AP below it: a success by the rule, with 0.05 to spare. Run 1 did not
  (false alarms -1.1, AP -2.1).
- **Qwen followed the stop rule too,** after 2 and 3 rounds, and run 2 submitted its best D_val
  round. Run 1 submitted the start model at training seed 1, because it had the highest D_val AP
  of all its models; on D_test its result is the training seed alone (53.9, against 52.2 at
  seed 0). Qwen's first free run submitted the same model; its own trainings of it gave 54.1,
  since training on MPS does not repeat exactly.
- **Qwen's rounds did not build on each other.** Both runs named only the newest round's sets at
  every training, so each round replaced the previous round's images instead of adding to them
  (run 1 once named its previous model as an image set). Run 2's submitted model has a single
  set: 14 red pandas.
- **19 images did most of the work.** Opus 5.5's run 2 submitted the model of its first round: 6
  red pandas, 7 raccoons, 5 skunks and a wolf, all with no box. It cut false alarms nearly as
  far as the 136 look-alikes chosen by hand (21.4% against 21.3%), with no added bears or pandas.
- **Red pandas by name.** Both Opus 5.5 runs asked for "red panda", "raccoon" and "skunk" as
  separate subjects from their first round, and the check kept most red pandas (11 of 14, 6 of
  10). Qwen's run 2 asked for red pandas in its second round (14 of 15 kept). Red-panda false
  alarms on D_test: 28% and 29% (Opus 5.5's runs 1 and 2) and 39% (Qwen's run 2), against 65%
  for the control and 42 to 48% for Opus 5.5's free runs. Qwen's run 1 generated only bears and
  pandas. It wanted red pandas in its first round when that round's 30 images were already used,
  and did not come back to them; its red-panda false alarms stayed at 61%.
- **D_val agreed with D_test where it mattered.** After the runs, every round's model of these
  four runs (data seed 0) was also scored on D_test, which no agent saw
  ([table](../reports/rounds.md#d_val-against-d_test-round-by-round)). From one round to the
  next, D_val and D_test moved the same way in 8 of 11 AP changes and 10 of 11 false-alarm
  changes. Every change at least as large as the stop rule's thresholds (1.5 AP, 3 points) had
  the same sign on both; the four that did not were smaller. The largest disagreement was Opus
  5.5 run 2's second round: -0.4 AP on D_val, +4.1 on D_test, with more false alarms on both.
  Opus 5.5's run 1 and Qwen's run 2 submitted the round that was also best on D_test.
- **Run and control share the training seed.** Every training in rounds runs at seed 0. The
  scoring trains the run's sets and the control at seed 1 on data seed 0, and at seed 0 on data
  seeds 1 and 2.
- **Caveats.** Two runs per agent. D_val is small (180 photos with a bear or panda, 200
  without): for changes below the stop rule's thresholds, its direction matched D_test's in only
  4 of 8.

Report: [reports/rounds.md](../reports/rounds.md), with each run's own report (Opus 5.5
[run 1](../reports/rounds_c1_report.md), [run 2](../reports/rounds_c2_report.md); Qwen
[run 1](../reports/rounds_q1_report.md), [run 2](../reports/rounds_q2_report.md)).

### In rounds, workflow mode

Does the local model do better when it only plans the images, and fixed code runs the loop?
Workflow mode keeps the rounds setup above, the budget, D_val, the stop rule and the scoring,
and replaces the agent's loop with fixed code
([workflow.py](../src/agentic_synth/improve/workflow.py)). It ran four times, after the runs
above. Three more runs of Qwen as the agent in rounds, q3, q4 and q5, ran between them for
comparison, with the same prompt as Qwen's runs above and launched the same way. All seven
used the image check v2 ([reports/check.md](../reports/check.md)); the runs above used v1.
- **The seven also got another task text and another `generate_images`.** With v2 the
  server's texts changed, and all seven runs read the new ones. Compare `get_task`'s answer
  in [c1's log](../evidence/runs/rounds/c1/calls.jsonl) and in
  [q3's](../evidence/runs/rounds/q3/calls.jsonl).
  - The task's paragraph on generation said "any other subject (an animal, an object, a
    scene)" to the first eight runs. To the seven it says "any other subject (a look-alike
    animal, an object)", and that each caption must name its animal: "raccoon" for "A raccoon
    on a log". It also describes the new check.
  - `generate_images` has one more argument, `animals`: what each caption shows.
  - So the seven were told of look-alike animals, and shown a raccoon, where the first eight
    were told of no failure type and no animal. Any comparison of the first eight runs with
    the seven, v1 against v2, carries that difference as well as the check's.
  - The workflow runs and q3, q4 and q5 read the same texts, so comparisons among the seven
    do not carry it.
- **A round, in a fixed order:**
  1. The code scores the current model on D_dev (`evaluate`) and takes its three failure sheets
     (`show_failures`: false alarms, misses, bear and panda mix-ups).
  2. Qwen3.5-9B reads them, with the task text and the rounds so far, and answers with the
     round's image sets as JSON: subject, count, captions and, for a look-alike, its animal. It
     thinks first, up to 8192 tokens. It calls no tools.
  3. The code checks the answer as `generate_images` would. An answer it would refuse goes back
     with the reason, at most three answers per round.
  4. The code generates the sets, trains on every set kept so far at training seed 0, and reads
     the server's D_val report.
- **Stop and submit:** the code stops when the server's stop rule is met, or after 5 rounds. It
  submits the round with the fewest D_val false alarms among the rounds whose D_val AP is at most
  1 point below the start model's. This rule was fixed before the first run; as with the
  success rule, the git history shows that only for workflow runs 3 and 4, which the repo's
  first commit predates. The agent runs, like Qwen's runs above, decided both themselves.
- **Seeds:** each agent run used the same generation seed numbers as one workflow run: q3 as
  workflow run 1, q4 as run 3 and q5 as run 4. Run 2 used seeds of its own. q3 and workflow run
  1 were given no seeds of their own, so both ran on the default, seed base 900; the two later
  pairs were set up as pairs. Only the numbers are shared. A run's image sets get the seed base
  plus 0, 1, 2 and so on, and the two runs of a pair asked for different sets at them, with
  other subjects, counts and captions: at the first shared seed, workflow run 3 asked for 15
  look-alikes of 13 kinds and q4 for 30 red pandas. One request is the same in both runs of a
  pair: the first raccoon of workflow run 1 and of q3, "A raccoon in a tree". So the pairing
  controls little. The planner samples at temperature 0.6, so a second run is a new draw.

| run, round | generated images in the training | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|
| start model | 0 | 52.3 | 22.5% | |
| workflow run 1, round 1 | 29 | 54.9 | 13.5% | not met |
| workflow run 1, round 2 (submitted) | 59 | **57.0** | **11.5%** | not met |
| workflow run 1, round 3 | 83 | 54.8 | 13.5% | met |
| workflow run 2, round 1 (submitted) | 30 | 54.6 | 14.5% | not met |
| workflow run 2, round 2 | 58 | 55.8 | 17.0% | met |
| workflow run 3, round 1 | 30 | 51.3 | 16.5% | not met |
| workflow run 3, round 2 (submitted) | 55 | 52.3 | 12.5% | not met |
| workflow run 3, round 3 | 84 | 55.4 | 14.0% | not met |
| workflow run 3, round 4 | 112 | 55.1 | 15.0% | met |
| workflow run 4, round 1 | 30 | 54.4 | 16.0% | not met |
| workflow run 4, round 2 (submitted) | 60 | 55.2 | 14.0% | met |
| Qwen run 3, round 1 (submitted) | 25 | 56.0 | 15.5% | not met |
| Qwen run 3, round 2 | 40 | 55.4 | 20.0% | met |
| Qwen run 4, round 1 (submitted) | 30 | 54.1 | 17.5% | not met |
| Qwen run 4, round 2 | 60 | 53.8 | 17.0% | met |
| Qwen run 5, round 1 (submitted) | 30 | 53.2 | 20.0% | met |

| D_test, mean of 3 data seeds | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| + the control's 136 bears and pandas | 56.0 (55.3 to 57.1) | 32% | 20% |
| + the 136 look-alikes chosen by hand | 56.2 (54.7 to 57.4) | 21% | 20% |
| + workflow run 1's 59 images | 55.6 (54.9 to 56.3) | 18% | 22% |
| + workflow run 2's 30 images | 55.2 (52.5 to 58.3) | 20% | 22% |
| + workflow run 3's 55 images | 55.6 (53.9 to 57.9) | 24% | 20% |
| + workflow run 4's 60 images | 56.4 (55.3 to 57.1) | 22% | 21% |
| + Qwen run 3's 25 images | 53.5 (52.1 to 55.6) | 24% | 22% |
| + Qwen run 4's 30 images | 56.1 (54.0 to 57.3) | 22% | 21% |
| + Qwen run 5's 30 images | 53.2 (49.6 to 56.4) | 29% | 21% |

- **Workflow mode met the success rule in all four runs.** Against the control, false alarms
  fell by 14.1, 12.1, 8.3 and 10.8 points, lower on all 3 data seeds in every run, at -0.5,
  -0.8, -0.5 and +0.3 AP. Run 2 came closest to the AP limit: 0.81 below the control's, inside
  the rule's 1-point margin by 0.19. The training seed alone moves AP by 0.6 on average and
  by up to 1.6, so another training seed could have put it on either side. At equal recall the
  four have 21%, 23%, 25% and 22% false alarms, against the control's 31%
  ([matched_recall.md](../reports/matched_recall.md)).
- **Qwen as the agent, with the same check, met it once in three runs.**
  - q4 cut false alarms by 10.3 points, lower on all 3 data seeds, at the control's AP: a
    success.
  - q3 cut them by 7.9 points, lower on all 3 data seeds, but its AP was 2.6 below the
    control's, past the rule's 1-point margin. Most of that gap is data seed 1: 52.7 against
    57.1.
  - q5 cut them by 2.9 points, lower on 2 of 3 data seeds, at 2.9 AP below the control.
  - In the three pairs with the same seed numbers, the workflow run met the rule every time,
    the agent run once: q4, whose pair, workflow run 3, met it too. The pairs share little but
    the numbers (Seeds, above), so this is not a paired comparison of like with like.
  - At equal recall the two groups overlap: q3, q4 and q5 have 28.0%, 24.6% and 31.6% false
    alarms, the workflow runs 20.8%, 23.3%, 24.7% and 21.9%. q4 is just below workflow run 3.
- **The check's version is an unlikely cause of the difference.** Both groups used v2, and it
  dropped 1 image in these seven runs, one of workflow run 3's 113. In Qwen's runs above, v1
  had dropped almost nothing either: none of run 1's 60 images and 1 of run 2's 75.
- **The stop and submit decisions are an unlikely cause too.** All three agent runs stopped
  when the stop rule was first met, as the workflow does. q3 and q5 submitted the round the
  workflow's rule picks. q4 submitted round 1, where the rule would have picked round 2 (17.0%
  D_val false alarms against 17.5%), and it met the success rule anyway.
- **What differs visibly is the images the runs asked for.** That this is the cause is a
  hypothesis: seven runs cannot separate it from chance (Caveats, below).
  - The workflow runs asked for look-alikes in every round, and for red pandas in 10 of their
    11 rounds. Run 1's submitted model has 39 look-alikes, 10 of them red pandas, and 20 bears
    and pandas. Run 2 submitted its first round: 10 red pandas and 10 raccoons with no box,
    and 10 bears. Run 3's submitted model has 30 look-alikes and 25 bears and pandas; run 4's
    has 40 look-alikes (20 red pandas, 10 raccoons, 10 skunks) and 20 bears.
  - q3 asked for 15 pandas and 10 raccoons in round 1, and 15 bears in round 2. It asked for no
    red pandas, though its own report lists them at 71% false alarms on D_dev, the highest of any
    species, and says its pandas were meant "to reduce red panda confusion"
    ([its report](../reports/rounds_q3_report.md)).
  - q4 asked for 30 red pandas with no box in round 1, and 30 bears in round 2. It submitted
    round 1: red pandas only.
  - q5 asked for 15 bears and 15 pandas, then for raccoons, when the round's 30 images were
    already used; the server refused them. The stop rule was met after that round, and q5
    stopped. Its own report calls the red pandas "the most critical issue" and lists red pandas
    with no box as the next thing to try ([its report](../reports/rounds_q5_report.md)).
  - Red-panda false alarms on D_test: 24%, 26%, 37% and 27% for the four workflow runs, 50%,
    26% and 55% for q3, q4 and q5, and 65% for the control.
- **A planning error that no check caught.** In workflow run 2's second round, Qwen asked for red
  pandas twice: 7 as look-alikes with no box, and 7 as pandas, with captions such as "A red panda
  in a forest". The plan check tests a look-alike's captions for its animal's name, not a bear's
  or panda's. The image check keeps a bear or panda image when OWLv2 finds the animal, and OWLv2
  scores red pandas as giant pandas. So round 2 trained on 7 red pandas boxed as pandas. Its D_val
  false alarms rose from 14.5% to 17.0%, though not on red pandas (11 of 32 in both rounds), and
  the stop rule ended the run. Round 1 was submitted, so the D_test results above do not include
  these images.
- **Against Opus 5.5 in rounds:** at 0.25 the workflow runs have about as many false alarms (18
  to 24%, against 22% and 21% for the Opus 5.5 runs), at equal recall about as many (21 to 25%,
  against 20% and 25%), and less AP than Opus 5.5's run 1 (55.2 to 56.4, against 58.9 and
  55.6). Opus 5.5's runs used v1, which dropped some of their look-alikes, and their
  task text named no animal (above). Trained again with the look-alikes v2 keeps, they reach
  17.9% and 19.6% false alarms at 0.25, at 59.9 and 56.3 AP
  ([check.md](../reports/check.md#retrained-with-the-look-alikes-v2-keeps)). That retrain
  re-checks Opus 5.5's own images; it is not a new run.
- **Caveats.** Four workflow runs and three agent runs with v2. If the mode made no difference,
  a split at least as uneven as 4 of 4 against 1 of 3 would come up about 1 time in 7 (Fisher's
  exact test, one-sided). Three of the four passes were closer to the AP limit than the noise
  of one training seed, by 0.19 to 0.52 points. Whether the difference comes from the narrower planning task (one prompt
  with the round's numbers and sheets, and only the image sets to decide), from the plan
  check, or from chance, these runs cannot tell apart.

Report: [reports/rounds.md](../reports/rounds.md), with the agent runs' own reports
([q3](../reports/rounds_q3_report.md), [q4](../reports/rounds_q4_report.md),
[q5](../reports/rounds_q5_report.md)). The workflow's record of each round, the prompt's text,
the planner's answers and its plan, is in `evidence/runs/rounds/w1/workflow/` to
`w4/workflow/`.

### Blind discovery and stop rule v2

Does the workflow still find the look-alikes when no tool names them? In every run above,
`evaluate` counted the false alarms by kind and `show_failures` wrote each photo's kind under
it. Fifteen more workflow-mode runs came after those, all with Qwen3.5-9B as the planner and
the image check v2:
- **b1 to b10, blind discovery:** the tools say nothing about what is in the false-alarm
  photos. b1 to b5 ran with the stop rule above, b6 to b10 with a second one, v2.
- **w5 to w9:** the kinds named, as in workflow runs 1 to 4, with stop rule v2. They show what
  v2 does without the blind setup.

Every number in this section is from [reports/blind.md](../reports/blind.md), which
`make verify` rebuilds from [evidence/](../evidence/README.md). False alarms are at confidence
0.25, the success rule's measure. These 15 runs' models were not scored at equal recall, so
the chart at the top of this chapter does not have them.

**What a blind run is told.** One switch, `blind = true` in the run's entry in
[configs/runs.toml](../configs/runs.toml), gives the run other tool texts
([server.py](../src/agentic_synth/improve/server.py), `BlindSession`):

| tool | the other runs | a blind run |
|---|---|---|
| `get_task` | the example animal is a raccoon | the example is a heron, and one more paragraph says that what sets off the false alarms is not given |
| `evaluate`, and a training's report | false alarms overall, and counted for each look-alike kind | the overall number only |
| `show_failures` | each photo's kind under it; the false alarms can be narrowed to one kind | each photo's number and what it was detected as ("3. detected as bear 0.89"); no narrowing by kind |
| the other tools | | the same, to the byte |

- **The look step.** Before it plans a round, the workflow pages through the current model's
  false alarms on D_dev, the 48 most confident at most. It shows Qwen3.5-9B each photo on its
  own, with the detector's box drawn in, and asks what is in the box: a name of one to three
  words and one sentence. The planner's prompt gets one line per photo and the names counted,
  after the three failure sheets, whose captions carry no kind either.
- **The kinds are still stored,** in each result file and in the server's own log of what it
  showed, for the scoring after the run. No tool reads them out, and tests check that no tool
  text and no sheet caption of a blind run has a kind in it
  ([tests/test_blind.py](../tests/test_blind.py)).
- **Blind means that the names are hidden, no more.** D_dev and D_test hold the same seven
  kinds by construction, so these runs do not show what happens with a look-alike of a kind
  the test set does not have.

**Stop rule v2.** Blind runs b3 and b5 ended after one round: the first rule ends a run at
its first round that adds less than 1.5 AP on D_val and cuts false alarms by less than 3
points. Both had generated only sets with a box in that round. Both rules are in
[improve/rules.py](../src/agentic_synth/improve/rules.py). Under v2:
- such a round is a weak round, and it is measured against the best D_val model so far, not
  against the previous round's. The best model is the one with the fewest D_val false alarms
  among the start model and the earlier rounds' models whose D_val AP is at most 1 point below
  the start model's;
- the run ends after two weak rounds in a row, or after round 5;
- the submit rule is the one of workflow runs 1 to 4: the round with the fewest D_val false
  alarms among the rounds within 1 AP of the start model.
- **v2 was written on 2026-11-28, after b1 to b5 had been scored on D_test.** It was chosen in
  the light of the first rule's results, and then fixed before the runs that use it, which
  have generation seeds no earlier run had. They test v2; they do not test the choice of it.

| D_test, mean of 3 data seeds | runs | met the success rule | false alarms at 0.25: mean of the runs (lowest to highest run) | AP | rounds | images in the submitted sets |
|---|---|---|---|---|---|---|
| + the control's 136 bears and pandas | | | 32.4% | 56.0 | | 136 |
| kinds named, first stop rule: workflow runs 1 to 4, from above | 4 | 4 | 21.0% (18.3 to 24.1) | 55.7 (55.2 to 56.4) | 2 to 4 | 30 to 60 |
| kinds named, stop rule v2: w5 to w9 | 5 | 5 | 21.0% (18.1 to 22.6) | 57.0 (55.2 to 58.5) | 5 | 90 to 150 |
| blind, first stop rule: b1 to b5 | 5 | 3 | 27.1% (20.6 to 35.0) | 55.3 (53.3 to 57.1) | 1 to 3 | 16 to 60 |
| blind, stop rule v2: b6 to b10 | 5 | 5 | 23.7% (20.2 to 26.4) | 56.4 (55.3 to 57.8) | 3 to 5 | 21 to 137 |

| blind run | rounds | images in the submitted sets: with a box + with none | AP | false alarms at 0.25 | against the control: false alarms, AP | success rule |
|---|---|---|---|---|---|---|
| b1, first stop rule | 3 | 46 + 10 | 57.1 | 26.6% | -5.7, +1.1 | met |
| b2 | 3 | 34 + 26 | 55.6 | 22.9% | -9.4, -0.5 | met |
| b3 | 1 | 30 + 0 | 53.3 | 35.0% | +2.7, -2.8 | not met: false alarms and AP |
| b4 | 2 | 29 + 30 | 55.4 | 20.6% | -11.7, -0.7 | met |
| b5 | 1 | 16 + 0 | 54.9 | 30.1% | -2.3, -1.1 | not met: AP |
| b6, stop rule v2 | 5 | 39 + 43 | 56.6 | 22.7% | -9.6, +0.6 | met |
| b7 | 3 | 8 + 13 | 55.7 | 24.4% | -8.0, -0.4 | met |
| b8 | 5 | 40 + 20 | 55.3 | 20.2% | -12.2, -0.7 | met |
| b9 | 5 | 67 + 38 | 57.8 | 26.4% | -6.0, +1.7 | met |
| b10 | 5 | 71 + 66 | 56.7 | 24.9% | -7.5, +0.6 | met |

- **With the kinds named and stop rule v2, all five runs met the rule.** False alarms fell
  by 9.7 to 14.3 points against the control, on all 3 data seeds in every run, at AP from
  0.9 below the control to 2.4 above. Their false alarms, 18.1% to 22.6%, are those of
  workflow runs 1 to 4 (18.3% to 24.1%). Their AP is 57.0 on average, against 55.7.
- **Blind runs met the rule in 3 of 5 runs under the first stop rule, and 5 of 5 under v2.**
  - Under the first rule, b3 and b5 ended after one round and submitted no set without a box.
    b3 had more false alarms than the control (35.0% against 32.4%). b5 had 30.1%, fewer on
    2 of the 3 data seeds, at 1.1 AP below the control.
  - Under v2, all five cut false alarms on all three data seeds, by 6.0 to 12.2 points. b7
    and b8 met the rule with 0.65 and 0.27 points of AP to spare. Their submitted models on
    data seed 0 had 3.1 and 1.8 points less AP there than their sets trained again at
    training seed 1; scored with those, they were 1.4 and 1.3 below the control, where the
    rule allows 1. The training seed alone moves AP by 0.6 on average and by up to 1.6
    ([matched_recall.md](../reports/matched_recall.md)), so verdicts this close to the limit
    can go either way, as for workflow run 2 above.
- **Blind against named, under the first stop rule,** the one fixed before the runs: 27.1%
  false alarms (20.6 to 35.0 over the runs) against 21.0% (18.3 to 24.1), and 3 of 5 against
  4 of 4 on the success rule. The runs overlap: b4 (20.6%) is below workflow runs 3 and 4
  (24.1% and 21.5%), and b2 (22.9%) below run 3. If blind made no difference, an order of the
  nine runs at least this one-sided would come up about 1 time in 18 (rank-sum test,
  one-sided). On the success rule alone the groups are too small to tell apart: both misses
  would fall in the blind group about 5 times in 18 (Fisher's exact test, one-sided). b3
  missed on false alarms and AP, b5 on AP alone.
- **Blind against named, both with v2,** the rule chosen after those results: 23.7% false
  alarms (20.2 to 26.4 over the runs) against 21.0% (18.1 to 22.6), and 5 of 5 against 5 of
  5 on the success rule. One blind run, b8 (20.2%), is below four of the five named runs. If
  blind made no difference, an order of the ten runs at least this one-sided would come up
  about 1 time in 21 (the same rank-sum test). This comparison was not planned before the
  first blind runs' results, so it is weaker evidence than the one under the first rule, and
  the two are not added up here.
- **Runs with v2 are longer, so the two rules' rows differ in more than the rule.** Nine of
  the ten v2 runs went to round 5, and b7 ended after round 3. Their submitted sets have 21
  to 150 images. Under the first rule the blind runs had 1 to 3 rounds and submitted 16 to 60
  images. The control adds 136 bears and pandas, so a run that submits few images with a box
  has less to hold its AP within 1 point of the control's.
- **The look step's names were mostly right.** It gave 682 names to 52 different photos, in
  33 rounds of the ten blind runs.
  - 453 of the 625 names for photos of the seven kinds (72%) are the photo's kind, by a
    whole-word rule ("striped skunk" for skunk).
  - Of the other 172, 161 fit what the box holds, by eye. Claude, the coding assistant that
    wrote the report, looked at those photos with the box drawn in; no person checked them.
    Three photos that Open Images files under raccoon show ring-tailed lemurs and a fourth a
    civet, a "skunk" photo shows a black and white ruffed lemur, and a "dog" photo an animal
    that looks like a wolf. In four "cattle" photos the box holds a water buffalo, a donkey,
    a lamb and the bars of a pen.
  - 16 of the 682 names (2.3%) are no animal or no name: "metal cage", "soccer ball", "tree
    trunk" and the like.
  - So agreement with Open Images' kind undercounts the look step. By how much is a judgment
    by eye, not a measurement.
- **What the blind planner asked for.** Eight of the ten blind runs (b1, b2 and b4 under the
  first stop rule, all five under v2) asked for red pandas, skunks, raccoons and lemurs with
  no box, six for civets and four for wolverines. Lemurs, civets and wolverines are not among
  the seven kinds, and no tool names them in the other runs. b3 and b5 asked for no set
  without a box.
- **A planning error in seven of the ten blind runs: look-alikes asked for as bears or pandas.**
  A set with the subject bear or panda gets a box. The plan check does not test such a set's
  captions, and the image check keeps a bear or panda image when OWLv2 finds the animal
  ([Limitations](#limitations-in-detail)).
  - b3's panda set was ten red pandas, "A red panda sleeping on a tree branch" and nine
    more. All ten passed the check and were trained on with a panda box. The planner's own
    reason: "Generating red pandas labeled as pandas".
  - b10's second round asked for 20 look-alikes under bear and panda, among them a raccoon, a
    civet cat and a Tasmanian devil as bears and red pandas and lemurs as pandas. The check
    dropped 9 and kept 11. b10 still met the success rule.
  - Seven blind runs asked for such images: b1, b2, b3 and b5 under the first stop rule, and
    b7, b9 and b10 under v2. The check dropped all four of b1's, and b7's seven were in rounds
    it did not submit. In the other five (b2, b3, b5, b9, b10), 32 such images are in the
    submitted models' trainings. The runs with the kinds named have none there
    ([table](../reports/blind.md#look-alikes-asked-for-as-bears-or-pandas)).
  - Whether the blind setup causes this, the runs cannot say. The blind planner writes the
    animals' names itself, where the other runs' planner copies them from `evaluate`'s list.
- **Caveats.**
  - Five runs per row, and one D_test, which had scored every earlier run.
  - b1's first round was planned under two versions of the planner's prompt. Its first start
    ended with no plan: the plan check sent back all three answers, two of them for a name
    written like a label ("red_panda" for a caption with "red panda"). It was started again
    with one more paragraph in the prompt, on how to write the names. The first start's
    prompt and answers are in `evidence/runs/rounds/b1/workflow/r1/attempt1/`. From b2 on,
    the plan check reads such a name as its words.
  - A run that stopped on a round with no usable plan was started again with the same
    command and went on from that round; the report says which runs had more than one start.
  - All 15 runs are workflow mode. No blind run was made with Qwen3.5-9B or Opus 5.5 as the
    agent; the server has the mode, and the prompt for it is
    [prompts/rounds_agent_blind.md](../prompts/rounds_agent_blind.md).

Report: [reports/blind.md](../reports/blind.md). Each run's record, with the look step's
names in `blind/naming_r<k>.json`, is in `evidence/runs/rounds/b1/` to `b10/` and `w5/` to
`w9/`.

### Blindness by the server, check v3, and the open loop

Six more runs came on 2 December 2026, after an outside review of the repo
([TODO.md](../TODO.md)). Each differs from the blind runs with stop rule v2, b6 to b10, in one
respect: how blindness is enforced and how the bear and panda sets are checked (b11 to b13),
or whether the loop looks at the model's mistakes at all (o1 to o3). All are Qwen3.5-9B in the
fixed workflow, with generation seeds no earlier run had, and are scored as the runs above
([reports/blind.md](../reports/blind.md)).

**b11 to b13: blind by the server, with image check v3.** Otherwise as b6 to b10.
- **The server keeps the kinds.** Up to b10 the blind server wrote each photo it showed, with
  its kind, to its own log (`blind/shown.jsonl`). The workflow read the photos from that log
  and left the kinds out of what the planner got, so the blindness rested on the client's
  code. From b11 on the workflow gets each false-alarm photo from a tool of the blind server,
  `show_photo`, which returns the photo with the detector's boxes drawn in and what it was
  detected as ("detected as bear 0.90"), and nothing else. The workflow does not read the log;
  the kinds go into the naming log after the run
  ([scripts/blind_kinds.py](../scripts/blind_kinds.py)). The photo is the same 640-pixel image
  as before, so the look step sees what it saw in b6 to b10. b1 to b10 have no such tool, and
  tests pin their tools to what they were ([tests/test_blind.py](../tests/test_blind.py)).
- **Image check v3 for the bear and panda sets.** Up to v2 a caption of a bear or panda set was
  not checked, and the image check kept such an image when OWLv2 found the animal, which it
  also does in red pandas: 32 look-alikes were trained on with a bear or panda box in five
  blind runs ([above](#blind-discovery-and-stop-rule-v2)). Under v3 a caption of such a set
  that names another animal is refused, by the plan check and by the server
  (`check.positive_problem`). An image of such a set is kept only if Qwen3.5-9B also says yes
  to "Is there a bear in this picture? A giant panda, a red panda, a koala or a teddy bear is
  not a bear." (for a panda set, the giant panda question), and for a bear set no to "Is there
  a giant panda in this picture?": asked the first question alone, the model calls giant pandas
  bears. On 233 images that earlier runs kept, the two questions dropped every giant panda
  asked for as a bear and every red panda asked for as a panda, and none of 150 drawn from the
  images whose captions named no other animal
  ([improve/check.py](../src/agentic_synth/improve/check.py)).

**o1 to o3: the open loop.** The question is whether the loop adds anything over what the
model already knows about look-alikes. An open-loop run has one round: Qwen3.5-9B plans up to
150 images at once, the budget of five rounds, from the task text alone, before it has trained
any model, and the images are trained on once. Its tools are the blind runs', so no text
names a look-alike, and it sees no false alarm: no `evaluate`, no failure sheet, no look step.
The submit rule is the loop's, so a run whose one training loses more than 1 AP on D_val
against the start model submits the start model.

**The rule with a minimum effect.** On 2 December 2026, before any D_test result of these six
runs was read, the success rule was made stricter for them and for comparing them with the
stored runs ([TODO.md](../TODO.md)). The control's false alarms differ by 2.2 points (standard
deviation) between its training seeds 0, 1 and 2 on the same data, so a verdict against one
control model can turn on that model's draw
([reports/uncertainty.md](../reports/uncertainty.md#against-the-controls-mean-over-its-training-seeds)).
Under the stricter rule a run is compared with the mean of the control's three models on each
data seed, and needs more than 2.0 points fewer false alarms on average and on at least 2 of
the 3 data seeds, with a mean AP at most 1 point lower. 2.0 points is the training-seed noise
of the false alarms ([reports/matched_recall.md](../reports/matched_recall.md)). The reports
give both rules' verdicts for every run.

| D_test, mean of 3 data seeds | runs | met the success rule | met the rule with a minimum effect | false alarms at 0.25: mean of the runs (lowest to highest run) | AP | rounds | images in the submitted sets |
|---|---|---|---|---|---|---|---|
| + the control's 136 bears and pandas: its model at the runs' training seeds; the mean of its nine models | | | | 32.4%; 31.0% | 56.0; 55.5 | | 136 |
| blind, stop rule v2: b6 to b10, from above | 5 | 5 | 5 | 23.7% (20.2 to 26.4) | 56.4 (55.3 to 57.8) | 3 to 5 | 21 to 137 |
| blind by the server, check v3: b11 to b13 | 3 | 3 | 3 | 20.5% (18.7 to 23.2) | 56.4 (55.7 to 57.5) | 3 to 5 | 25 to 114 |
| open loop: o1 to o3 | 3 | 0 | 0 | 29.8% (28.6 to 30.9) | 52.7 (51.2 to 54.6) | 1 | 0 to 150 |

- **The open loop did not find the look-alikes.** None of the three runs met either rule.
  Their false alarms, 28.6% to 30.9%, are 0.1 to 2.4 points below the mean of the control's
  models, within its training-seed noise, and above those of every blind run with stop rule
  v2 (b6 to b13: 18.7% to 26.4%). Against b6 to b10, the comparison planned in
  [TODO.md](../TODO.md): if the loop made no difference, all three open-loop runs would rank
  above all five about 1 time in 56 (rank-sum test, one-sided). o2 and o3 also lost AP, 4.3
  and 3.2 points against the control's mean.
- **What the open loop asked for.** Each plan put 100 of its 150 images into bears and
  pandas, 50 of each. For the other 50, o1 asked for 30 dogs and 20 rocks, o2 for 50 wolves,
  and o3 for 50 "other" animals from a list of nearly 60, from dogs and birds to whales and
  giraffes. None asked for a red panda, a raccoon or a skunk, the kinds the start model fires
  on most on D_dev (12 of 17 red pandas, 6 of 14 raccoons, 4 of 14 skunks). b11 to b13 each
  asked for all three, after their look step had named them. So in these runs it is the look at the model's mistakes that finds
  the look-alikes, not what Qwen3.5-9B knows about animals that resemble bears and pandas.
- **o3 submitted the start model.** Its one training lost 1.1 AP on D_val (51.2 against
  52.3), more than the submit rule's 1 point. Its row is the start set trained at its seeds.
- **b11 to b13 met both rules, all three.** Their false alarms, 18.7% to 23.2%, are 20.5% on
  average, against 23.7% for b6 to b10, at the same AP. Three runs against five, with two
  changes at once, so this does not say whether either change did it. The server's photo tool
  gives the planner the same photos and words as before; check v3 changes which images are
  trained on.
- **Check v3 at work.** The server refused no caption. The question to Qwen3.5-9B dropped 3 of
  the 91 bear and panda images generated: b13 asked four times for "a giant panda with reddish
  fur", the generator drew giant pandas with orange fur, and the check dropped three of them.
  The fourth is in b13's submitted training. No submitted model of b11 to b13 was trained on a
  look-alike asked for as a bear or panda, by the report's caption rule; in b1 to b10 there
  were 32 such images in five runs
  ([table](../reports/blind.md#look-alikes-asked-for-as-bears-or-pandas)).
- **The look step** gave 216 names to 42 photos in 12 rounds of b11 to b13. 67% of the names
  for photos of the seven kinds are the photo's kind, by the rule above (72% in b1 to b10).
- **The rule with a minimum effect on every run:** 26 of the 36 meet it. Of the 30 earlier
  runs 23 do, where 24 met the success rule: rounds q2 cut false alarms by more than 2 points
  on one data seed only ([reports/uncertainty.md](../reports/uncertainty.md)).
- **What these runs do not show.** Three runs per group, scored on the same D_test as every
  run before them. The open loop was tried with Qwen3.5-9B only; a model that knows more
  about animals might plan better without the loop. The open loop's 150 images were trained
  on once, where a loop trains on 30 more each round. And there is still no reference with
  real photos of the look-alikes.

The look step's question asked for "what it is and where it is". In 25 image sets of b1 to b13
the planner copied an answer such as "A raccoon is in the red bounding box" into a caption.
For some of them the generator drew a raccoon sitting in a red box. From 2 December 2026, after
b13, the question asks for a description without the box
([improve/workflow.py](../src/agentic_synth/improve/workflow.py), `LOOK`). On 64 stored look
photos of b11 to b13, the new descriptions mention the box or the image in none, where the
old ones did in 24, and give the same name for 55.

Report: [reports/blind.md](../reports/blind.md). The runs' records are in
`evidence/runs/rounds/b11/` to `b13/` and `o1/` to `o3/`.

### Limitations in detail

The README lists the main ones briefly.
- **One task.** The agent was measured on bears and giant pandas only, and the code is written
  for them, from the photo sets ([data/bears.py](../src/agentic_synth/data/bears.py)) and the
  look-alike kinds ([tools/prompts.py](../src/agentic_synth/tools/prompts.py)) to the image
  check ([improve/check.py](../src/agentic_synth/improve/check.py)) and the agent's task
  ([improve/server.py](../src/agentic_synth/improve/server.py)).
- **Few runs, and noise.** Two to five runs per group (agent or mode, image check, stop rule),
  each on one data seed. A
  run's submitted image sets were then trained on two more data seeds, three in all.
  Comparisons use one training seed. D_dev is small (53 bears and 53 pandas), and training on
  Apple's GPU does not repeat exactly.
  [reports/uncertainty.md](../reports/uncertainty.md) puts intervals next to every verdict,
  as far as the stored results allow: over the three data seeds, and from the counts of
  D_test photos with a detection. It has no paired interval over the photos, because the
  stored results have each model's counts and not its detections per photo.
- **The gaps were pointed out to the agent in the first 15 runs.** `evaluate` counts D_dev's
  false alarms for each look-alike kind ("red panda 12/17 (71%), ... cat 0/14 (0%)"), and
  D_dev is balanced over the kinds like D_test
  ([The premise](#the-premise-a-skewed-training-set)). So the agent is told which kinds the
  detector fires on, and does not have to discover them. It is not told that the training set
  has few of them. The 13 blind runs and the open loop hide the kinds
  ([above](#blind-discovery-and-stop-rule-v2)). They are workflow mode only, and D_dev and
  D_test still hold the same seven kinds.
- **Stop rule v2 was chosen after results.** It was written on 2026-11-28, after blind runs b1
  to b5 had been scored on D_test, because two of them had ended after one round. It was fixed
  before the runs that use it, with fresh generation seeds, but the same D_test scored the
  runs before and after it. Those runs also run longer and submit more images than the runs
  with the first rule, so the two rules are not compared like with like.
- **The 21 later runs are small groups, scored at 0.25 only.** Three to five runs per group. Their
  models were not run again on D_test at a low threshold, so they have no false alarms at
  equal recall, and they are not in [matched_recall.md](../reports/matched_recall.md),
  [val_metrics.md](../reports/val_metrics.md) or the chart above.
- **No reference with real photos.** The pool that the training photos were sampled from still
  has real photos of rare kinds that no set uses: 270 red pandas and 270 raccoons, and no
  skunks. No detector was trained with them in place of the generated look-alikes, so the
  results do not say how generated look-alikes compare with real ones. That reference has not
  been run.
- **The tools and the client.** Outside the blind runs, the image sheets wrote each false
  alarm's species under it, and `evaluate` counted the false alarms per species. Only the task
  kept the Opus 5.5 runs to the
  MCP tools: Claude Code did not block its own tools. Its shell and file tools can read files
  on the Mac, D_test's photos and labels among them. Each of the four sessions' manifests in
  [evidence/](../evidence/README.md) lists every tool the session called: the `asd-improve`
  tools, and one `ToolSearch`. Opus 5.5's planning runs in Experiment A also used Claude
  Code's `Bash`, `Read`, `Write` or `Edit`.
- **The first eight runs' image check (v1) dropped good look-alikes:** 111 of the 208 the Opus
  5.5 runs generated; looked at on contact sheets, none shows a bear or panda.
  - 104 were asked for as "animal" or "look-alike animal". OWLv2 then saw a bear or giant panda
    in red pandas, wolverines and lemurs, or did not find an "animal".
  - Opus 5.5's first free run then left out red pandas, skunk close-ups and badgers, "which the
    OWLv2 check dropped", as it wrote in
    [its last image request](../evidence/runs/improve/a1/g04/spec.json).
  - v2 keeps 206 of the 208. Given real bear and panda photos as if they were look-alikes, it
    fails to catch the same few as v1: 8 photo-and-animal pairs on 6 photos
    ([reports/check.md](../reports/check.md)).
  - With v2, the free Opus 5.5 runs' image sets keep 52 and 34 more look-alikes. Trained again
    with them, they gain 3.1 and 2.7 points of AP, on every data seed more than changing only
    the training seed does. At equal recall, their false alarms fall from 20% to 16% and from
    19% to 12%. The Opus 5.5 runs in rounds keep 12 and 11 more, and change less.
- **The check of generated bears and pandas keeps a red panda asked for as a panda:** OWLv2
  scores red pandas as giant pandas. In the second workflow run, Qwen asked for 7 red pandas as
  pandas in round 2, and that round trained on them, boxed as pandas. The round was not
  submitted ([above](#in-rounds-workflow-mode)). Seven of the first ten blind runs asked for
  such images, and in five of them they reached the submitted models: 32 look-alikes with a
  bear or panda box ([above](#blind-discovery-and-stop-rule-v2)). Image check v3, from b11 on,
  refuses such captions and asks the vision-language model what the image shows; none
  reached the submitted models of b11 to b13
  ([above](#blindness-by-the-server-check-v3-and-the-open-loop)).
- **Overwritten models.** The runs in rounds saved their models under the same file names as the
  free runs. That overwrote the free Qwen runs' models, so Qwen's run 2 in the README is a
  retrain of its image sets ([above](#qwen35-9b-free-mode)). It also overwrote a second training
  of the start model, at training seed 1, with a repeat of the same training. The code now keeps
  the two modes' files apart and never trains over another run's model.
- **The look-alikes chosen by hand were checked differently from v1:** for red pandas, OWLv2's
  "giant panda" boxes were ignored, and the kept ones were also looked at on contact sheets
  ([above](#generated-images-and-look-alikes), [scripts/bears_run.py](../scripts/bears_run.py)).
- **D_test was looked at before the runs, and reused.**
  - The label check
    ([scripts/archive/bears_label_check.py](../scripts/archive/bears_label_check.py)) began
    with a look at D_test, and it changed D_test most: 42 of the 49 boxes it removed are on D_test
    photos, 4 on D_dev and 3 on training photos. It also dropped 39 photos as toys, costumes,
    statues or unclear: 19 of D_test's, 6 of D_dev's and 14 training photos.
  - A vision-language model and a coding assistant made that check, and its record names no
    review by a person ([The setup](#the-setup)).
  - The same D_test scored every study on this page and every agent run. The image check v2 and
    workflow mode were designed after the earlier runs' D_test results, so D_test is not a fresh
    test set for the seven runs that used them, nor for the 21 later runs: the blind setup,
    stop rule v2, check v3 and the open loop came after those results too.
  - No agent saw D_test: no MCP tool reaches it, and the scoring runs outside the agent.
    Claude Code's own shell and file tools could have reached it, and the Opus 5.5 sessions
    did not call them (the first limitation above).
- **The headline measure came after the first results.** False alarms at equal recall were
  added on 2026-11-21 ([scripts/matched_recall.py](../scripts/matched_recall.py)). The first
  eight runs had been scored on D_test on 16 and 17 November, with the success rule's measure,
  false alarms at 0.25.
- **The seven later runs read another task text,** which speaks of look-alike animals and
  shows a raccoon caption, and their `generate_images` had one more argument. Comparisons of
  the first eight runs with the seven carry that difference
  ([above](#in-rounds-workflow-mode)).
- **One attempt was discarded and run again.** Qwen's first try at its run 1 in rounds, on
  2026-11-17, made 109 tool calls and generated 150 images. The harness had started the server
  with a relative jobs folder, which doubled the path in each training's data file: all four
  trainings failed, and the run submitted nothing. Started again with the folder fixed, it is
  rounds q1. The attempt's tool calls and jobs are in
  [evidence/](../evidence/runs/rounds_invalid/q1_relative_root/manifest.json); no report reads
  them.
- **D_val's labels** have not been checked: D_val was built after the label check, from other
  photos, and the check was not run on it.
- **The data seeds share photos:** any two of the three draws of real training photos have 12 to
  14 of their 292 to 296 photos in common, so the three data seeds are not independent samples.
- **Mac only:** latency is measured on a Mac.

### Next

The blind runs answer part of what was planned next. In workflow mode the local model named
most false-alarm photos' kinds from the photos alone. Under the first stop rule, the runs
planned from those names ended with more false alarms than the runs planned from the tools'
kinds (27.1% against 21.0%), and three of five met the success rule against four of four. Under stop rule v2, chosen
after that result, the blind runs came closer in false alarms (23.7% against 21.0%), and all
five met the rule, as did the five with the kinds named. The open loop, Qwen3.5-9B planning
once from the task text alone, asked for none of the kinds the detector fires on most and
stayed within the noise of the control (29.8%); three blind runs with image check v3 met
both rules (20.5%). Still open:
- a blind run with an agent that runs the loop itself, Qwen3.5-9B or Opus 5.5, in place of
  the fixed workflow;
- the open loop with a model that knows more about animals, such as Opus 5.5;
- two fixed sets to compare a blind run with, animals picked at random and the species the
  tools named here, to measure how much of the gap between the two it closes;
- false alarms at equal recall for the 21 later runs;
- a simple fix as a reference: the false-alarm photos themselves as training images with no
  box;
- real photos of the rare kinds in place of generated ones.

## Training supervisor: an agent tunes the detector

Here an agent changes the training recipe instead of the data. Opus 5.5 tuned the bear/panda
recipe through another MCP server, `asd-tune`, with six tools: `get_task` (the goal, the rules,
the budget and every setting it may change), `start_training`, `watch` (a running training's
progress), `stop_training`, `list_runs` and `submit_final`.
- **The default recipe:** the fixed recipe, on the best training set of the first study: 50 real
  photos per class, S and the 136 look-alikes chosen by hand. The task gave two trainings of it
  as references.
- **What it could change:** 12 settings. These are the optimizer, the learning rate and its
  decay, the number of steps, freezing the base detector's first layers, the augmentations
  (mosaic, which tiles four images into one, when mosaic turns off, random scale, and mixup,
  which blends two images), how often the real photos repeat, and which generated sets go in.
- **What it saw:** each training's losses and its D_dev AP about every 100 steps.
- **What it could do:** stop a training and get its unused steps back. The task told it not to
  read files or run commands; its transcript shows only the `asd-tune` tools, plus one call to
  Claude Code's tool for loading their definitions.
- **Budget:** 8000 training steps (about eight default trainings), on data seed 0, with D_dev
  only.

![An agent, Opus 5.5, supervising a YOLO training through MCP tools: a replay of the real session, drawn from its logs](../reports/tune_replay.gif)

**The loop the agent ran:**

```mermaid
flowchart TD
    nTask["get_task<br/>goal, false-alarm limit, 8000-step budget,<br/>12 settings, the default recipe's two reference trainings"]
    nTask --> nStart["start_training<br/>the settings and a written hypothesis"]
    nStart --> nWatch["watch<br/>losses, D_dev AP about every 100 steps"]
    nWatch -- "clearly worse, or levelled off" --> nStop["stop_training<br/>the unused steps come back"]
    nWatch -- "finished" --> nRes["D_dev AP and false alarms"]
    nStop --> nRes
    nRes -- "budget left" --> nStart
    nRes -- "budget spent" --> nSub["submit_final<br/>the chosen training and a report"]
    nSub --> nCheck["Outside the agent: trained again on data seeds 1 and 2, scored on D_test.<br/>The same for a random search with the same budget and rule."]
```

**How the pick was made and checked:**
- **Selection rule,** the same for the agent and for a random search: the best D_dev AP among
  trainings that fire on at most 14.5% of D_dev's photos without a bear or panda. That limit is
  the default recipe's 11.5% plus 3 points.
- **Baseline:** a random search over the same settings, with the same budget and the same rule.
- **Test:** each pick was trained again on data seeds 1 and 2 and scored on D_test, which
  neither saw.

Reports: [reports/tune.md](../reports/tune.md) and the agent's own report,
[reports/tune_agent_report.md](../reports/tune_agent_report.md).

| recipe | D_test AP | change from the default, paired | false alarms at 0.25 | D_dev AP |
|---|---|---|---|---|
| default recipe, training seed 0 | 56.1 (54.7 to 56.9) | | 20.4% | 59.1 |
| the agent's pick: learning rate 0.0008, mosaic off for the last 500 of 988 steps, training seed 1 | **58.6** (58.4 to 58.9) | **+2.6** (+1.8 to +3.9) | 19.0% | 62.3 |
| the random search's pick: the default recipe, training seed 1 | 56.3 (55.5 to 57.2) | +0.2 (-1.5 to +2.5) | 19.9% | 60.2 |

Mean (range) over data seeds 0, 1 and 2, D_dev AP too. Paired: each data seed's change, then
the mean. At the agent's training seed, 1, the default recipe (the random search's pick) is
2.3 points below the agent's pick.

![Every tuning run on D_dev, and the picks on D_test](../reports/tune_runs.png)

- **What the agent found.** With the default learning rate (AdamW, 0.00167), D_dev AP collapses
  right after the warmup, the first ~100 steps, in which the learning rate ramps up: from 34.8
  to 22.0 at step 208. In every training, AP also jumps when mosaic turns off.
  - Halving the learning rate removed the collapse.
  - At the lower learning rate, a mosaic-free phase of 500 steps instead of 260 added +1.7 at
    the same training seed, with fewer false alarms.
  - The same longer phase at the default learning rate raised false alarms to 18%, so the two
    changes only work together.
  - It repeated the recipe at a second training seed before submitting it.
- **It treated false alarms as the binding constraint.** Three of its seven trainings went over
  the limit: three times the real photos, 1.5 times the steps, and the longer mosaic-free phase
  alone. Its report names this pattern.
- **On D_test, the recipe beats the default on every data seed.** The gain is +1.8 to +3.9
  points, with 1.4 points fewer false alarms.
- **The recipe carries over to Experiment A unchanged.** It was trained on Experiment A's three
  rare COCO classes: 20 real photos per class plus Experiment A's 136 generated images, on three
  data seeds. It was compared with Experiment A's own recipe: learning rate 0.001, chosen on that
  task's dev set, with mosaic off for the last 100 steps.
  - Experiment A's test set, D_test: +2.6 (+2.3 to +2.9).
  - Its second, larger test set, D_test2: +0.8 (+0.6 to +1.1).
  - Both gains are positive on every data seed, and the base detector's 77 classes are
    forgotten less (+1.3 on D_test).
  - On Experiment A's dev set the change is only +0.4.
  - [reports/recipe_transfer.md](../reports/recipe_transfer.md)
- **The random search never stayed within the limit.** Its 8 trainings fired on 15 to 40% of
  D_dev's photos without a bear or panda, and 5 of them had left the 136 look-alikes out. Its
  best D_dev AP, 63.1, came at 16.3%. The rule therefore fell back to a reference training of
  the default recipe. Trained again, that pick shows how much training again alone moves the
  result: +0.2 on average, -1.5 to +2.5 per data seed. The agent's +2.6 is above that, and
  positive on every data seed.
- **The agent stopped no training early.** The curve it watched shows only AP. The false alarms that
  ruled its trainings out appeared only in the final evaluation. A false-alarm curve in `watch`
  is the obvious next tool.
- **Cost:** 29 tool calls over 2.2 hours of a Claude Code session on a subscription plan. The
  7440 training steps took about two hours of that.
- **Caveats.**
  - The tuning used one data seed, and the random search ran once: 8 recipes from one random
    seed.
  - Eight random recipes over 12 settings make a weak baseline. They show that the space has
    traps (leaving out the look-alikes), not that random search cannot find this recipe.
  - The agent submitted the better of its two training seeds (61.2 against 60.1), so its D_dev
    number is optimistic; D_test is not.
  - Training the default recipe again on data seed 0 gave 57.3 on D_dev, against 55.8 in the
    first study. Training on MPS does not repeat exactly.
  - The agent's report has one error: it counts 5452 of the 7440 steps as its own, but all 7440
    were.
