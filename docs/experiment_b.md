# Experiment B: bear and panda, and the agents

This page has the details behind the README's example: a detector for bears and giant pandas
that also boxes look-alike animals. Three studies use the same data:
- [Generated images and look-alikes](#generated-images-and-look-alikes): generated bears and
  pandas, and look-alikes chosen by hand, with no agent. This study made the agents' start
  model, the control and the 136 look-alikes chosen by hand.
- [An agent generates the training images](#an-agent-generates-the-training-images): the
  agents' runs, in free mode and in rounds, and workflow mode, where fixed code runs the rounds
  and the local model only plans the images.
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
    the label check (below) removed as toys, costumes, statues or unclear: 92–96 photos at
    N = 50. Plus 200 photos of look-alike animals with neither; on a data seed, every
    training set gets the same 200. On data seed 2, two more of the N = 50 photos have
    neither, 202 in all: the label check removed their only box and the photos stayed.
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
- **AP:** mAP50-95 × 100, the mean of bear's and panda's AP.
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
| real training photos | 292–296 | 92–96 (103–121) | 200 (202 on data seed 2) | the training only | every detector |
| the start set, generated | 396 | 396, drawn by FLUX 3 Klein at a given box, then boxed by OWLv2, an open-vocabulary detector | – | the training only | the start model and every detector after it |
| the agent's image sets, generated | at most 150 per run | the agent's choice | the agent's choice | the agent, as image sheets: grids of small images | its trainings |
| D_dev, the dev set | 194 | 90 (106) | 104 | the agent: numbers and image sheets | finding the mistakes |
| D_val, the validation set | 380 | 180 (218) | 200 | the agent, in rounds: numbers only | deciding when to stop, in rounds |
| D_test, the test set | 581 | 242 (291) | 339 | no agent: no MCP tool reaches it | scoring every run: the [README's Result](../README.md#result) |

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
| 10 real photos per class | 23.1 (22.8–23.5) | 6% | 64% |
| + S | 43.5 (41.1–47.2) | 20% | 35% |
| + S + the 136 look-alikes | 44.7 (42.4–49.0) | **10%** | 40% |
| + S + the control's 136 bears and pandas | 44.8 (42.5–46.7) | 18% | 34% |
| 50 real photos per class | 47.9 (45.5–50.1) | 23% | 23% |
| + S: the agents' start set | 52.2 (50.9–54.6) | 31% | 22% |
| + S + the 136 look-alikes | **56.1** (54.7–56.9) | **20%** | 21% |
| + S + the control's 136 bears and pandas | 56.0 (55.2–57.1) | 31% | 21% |
| S only (1 data seed) | 30.0 | 9% | 61% |

D_test. Mean (range) over three data seeds, one training each; S alone has one data seed.

![Generated training images. Top: the start set S, drawn by FLUX 3 Klein at a given box, with OWLv2's boxes in yellow. Bottom: look-alikes with no box, drawn by Z-Image-Turbo: red panda, raccoon, skunk, teddy bear toy, cow, dog, cat](../reports/figures/bears_examples.jpg)

![AP against false alarms, at 10 and 50 real photos per class: S raises both; the look-alikes cut false alarms at the same AP; the control does not](../reports/bears_tradeoff.png)

In the chart, up is better AP and left is fewer false alarms.
- S moves each detector up and to the right.
- After that, the look-alikes (blue) and the same number of extra bears and pandas (orange)
  raise AP by about as much. Only the look-alikes move the detector left.

- **S.** Paired by data seed (each data seed's change, then the mean), it adds +20.4 points of
  AP at N = 10 (range +18.3 … +23.7) and +4.3 at N = 50 (+3.1 … +5.3). Pandas called a bear
  fall from 45% (the base detector) to 0–3%. But the detector also fires on more photos without
  a bear or panda: +14 points at N = 10, +8 at N = 50.
- **The look-alikes against the control.** AP is the same (−0.1 at N = 10, +0.0 at N = 50).
  False alarms fall by 8 points at N = 10 and by 11 at N = 50 (paired range −12.7 … −8.8).
  - At N = 50 the detector misses no more bears and pandas (−0.8 points).
  - At N = 10 it misses 5.5 points more: with so few real photos, the look-alikes make the
    detector more cautious.
- **Net, at N = 50.** S plus the look-alikes beats real photos alone by +8.2 points of AP (+4.6
  … +11.4). It also has fewer false alarms than real photos alone (20% against 23%), where S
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
writes each round's image sets ([below](#in-rounds-workflow-mode)).

The chart shows every run's false alarms on D_test at equal recall: the share of photos
without a bear or panda that still get a box, with each detector's threshold set so that it
finds as many bears and pandas as the control finds at 0.25, 79% of them. † and ‡ are
explained under the README's [Result](../README.md#result) table.

```mermaid
%%{init: {"xyChart": {"height": 810, "yAxis": {"showLabel": false, "showTick": false, "showAxisLine": false}}, "themeVariables": {"xyChart": {"plotColorPalette": "#868e96, #d55e00, #009e73, #0072b2"}}}}%%
xychart-beta horizontal
    title "False alarms on D_test, at equal recall"
    x-axis ["start model: 32%", "control, 136 more bears and pandas: 30%", "Qwen, run 1 (start model): 32%", "Qwen, run 2 †: 18%", "Qwen in rounds, run 1 (start model): 32%", "Qwen in rounds, run 2: 24%", "Qwen in rounds, run 3 ‡: 24%", "Qwen in rounds, run 4 ‡: 21%", "Qwen in rounds, run 5 ‡: 29%", "Qwen in workflow mode, run 1 ‡: 18%", "Qwen in workflow mode, run 2 ‡: 20%", "Qwen in workflow mode, run 3 ‡: 21%", "Qwen in workflow mode, run 4 ‡: 22%", "Opus 5.5, run 1: 20%", "Opus 5.5, run 2: 19%", "Opus 5.5 in rounds, run 1: 17%", "Opus 5.5 in rounds, run 2: 20%", "136 look-alikes chosen by hand: 20%"]
    y-axis "share of photos without a bear or panda that get a box" 0 --> 35
    bar [31.7, 30.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.1]
    bar [0, 0, 31.7, 18.4, 31.7, 24.1, 24.2, 20.6, 28.9, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    bar [0, 0, 0, 0, 0, 0, 0, 0, 0, 18.0, 19.7, 21.3, 22.3, 0, 0, 0, 0, 0]
    bar [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.3, 19.5, 17.2, 20.2, 0]
```

### The task and the tools

Each run is a fresh session of the agent with the task prompt
([prompts/improve_agent.md](../prompts/improve_agent.md)). The runs went one after the other,
and none saw another's work.
- **Tools:**
  - `get_task` gives the task: the goal, the two metrics (AP and false alarms) and the budget.
  - `evaluate` gives a model's numbers on D_dev, and `show_failures` **image sheets** (grids of
    small images) of its worst false alarms, misses or bear-panda mix-ups, with the boxes drawn
    in and each animal's species.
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
  its dev set, such as small or blurry ones, did not carry over to the test sets. It named no
  failure type and no animal.
- **What the agents were told not to do:** read files or run commands. Only the task said so:
  Claude Code did not block its own tools. The Opus 5.5 transcripts show only the `asd-improve`
  tools, plus one call each to Claude Code's tool for loading their definitions (`ToolSearch`).
- **Scoring:** outside the agent's tools. The image sets behind the submitted model were trained
  again on data seeds 1 and 2, and the three models were scored on D_test.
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
    nSub --> nOut["Outside the agent: its sets trained again on data seeds 1 and 2, scored on D_test"]
```

### Opus 5.5, free mode

Two runs, run 1 and run 2. The [step-by-step figure](how_it_works.md#one-run-step-by-step)
follows run 1, with images from its logs.

| training set (D_test, mean of 3 data seeds) | AP | false alarms at 0.25 | missed |
|---|---|---|---|
| the start model: 50 real photos per class + S | 52.2 (50.9–54.6) | 31% | 22% |
| + the control's 136 bears and pandas | 56.0 (55.2–57.1) | 31% | 21% |
| + the 136 look-alikes chosen by hand | 56.1 (54.7–56.9) | **20%** | 21% |
| + run 1's 98 images | 57.9 (57.3–58.9) | 22% | 20% |
| + run 2's 114 images | **60.1** (59.8–60.4) | 27% | **18%** |

Every row is trained at training seed 0. Both runs submitted models trained at training seed 1:
run 1 58.2 (56.7–58.9), run 2 59.6 (59.4–59.8). The table shows their image sets trained again
at seed 0, so that they differ from the control only in the data. The success verdicts listed
in [reports/improve.md](../reports/improve.md) are for the submitted seed-1 models: false
alarms −9.6 and −5.2 points against the control, AP +2.1 and +3.6. Its training-seed check has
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
| + the control's 136 bears and pandas | 56.0 (55.2–57.1) | 31% | 21% |
| run 1: none of its 150 images passed the check | 54.1 (51.9–55.4) * | 30% | 21% |
| + run 2's 148 images: 60 bears, 60 pandas, 28 red pandas | 58.0 (57.0–58.6) | 23% | 22% |

\* Run 1 submitted the start model, trained at training seed 1. At seed 0 the start model
gives 52.2.

The Qwen runs in rounds later saved their models under the same file names and overwrote these.
Run 2's image sets were then trained again with the same recipe and seeds, for the README's
Result: AP 57.4, 20% false alarms at 0.25 and 18% at equal recall, with each detector's
threshold set to find as many bears and pandas as the control does at 0.25. On data seeds 1 and
2 the retrain repeated the original to the last digit; on data seed 0 it has 15% false alarms,
the original model 23%.

- **Run 2 passed the success rule** with its original models: 8.8 points fewer false alarms
  than the control (lower on all 3 data seeds), AP +2.0, at the control's training seed. The
  retrain passes too: AP +1.3, false alarms lower on all 3 data seeds. Run 1 did not pass.
- **Both runs found the red pandas.** Each opened the false-alarm sheet on its third call and
  named red pandas as the main problem. Run 2 asked for "red panda" by name, with captions such
  as "a red panda in a tree", and the check kept 28 of 30. Red-panda false alarms on D_test fell
  to 30%: control 64%, the look-alikes chosen by hand 33%, Opus 5.5's runs 42% and 48%.
- **Run 2's bears and pandas were generic.** It looked at the large and medium misses, then
  asked for 60 bears and 60 pandas with the tool's built-in captions. Misses stayed near the
  control's level (22% against 21%); Opus 5.5's close-ups brought them to 18–20%.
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
rounds, then two Qwen3.5-9B runs on the same Mac. The setup was fixed before the runs.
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
  seeds 1 and 2 and scored on D_test, against the control.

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
| + the control's 136 bears and pandas | 56.0 (55.2–57.1) | 31% | 21% |
| + the 136 look-alikes chosen by hand | 56.1 (54.7–56.9) | **20%** | 21% |
| + Opus 5.5 run 1's 76 images | **59.2** (58.8–59.5) | 22% | **19%** |
| + Opus 5.5 run 2's 19 images | 55.6 (54.2–58.0) | 22% | 20% |
| Qwen run 1: the start model, training seed 1 | 53.9 (51.8–55.1) | 31% | 21% |
| + Qwen run 2's 14 red pandas | 55.5 (54.3–56.6) | 27% | 21% |

- **Both Opus 5.5 runs passed the success rule.** Run 1 cut false alarms by 9.6 points against
  the control and run 2 by 9.7, lower on all 3 data seeds for both. Run 1 gained 3.2 AP; run 2
  was 0.5 below the control, within the rule's 1-point margin.
- **Both Opus 5.5 runs followed the stop rule.** Run 1's fourth round added 0.4 AP on D_val and
  raised its false alarms by 2 points; run 2's second round lost 0.4 AP and also raised them by
  2. Each stopped there, and submitted the round with the fewest D_val false alarms rather than
  the last one.
- **Qwen passed once.** Run 2 cut false alarms by 4.6 points against the control, lower on all
  3 data seeds, at 0.5 AP below it: a success by the rule. Run 1 did not (false alarms −0.2, AP
  −2.1).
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
  far as the 136 look-alikes chosen by hand (22% against 20%), with no added bears or pandas.
- **Red pandas by name.** Both Opus 5.5 runs asked for "red panda", "raccoon" and "skunk" as
  separate subjects from their first round, and the check kept most red pandas (11 of 14, 6 of
  10). Qwen's run 2 asked for red pandas in its second round (14 of 15 kept). Red-panda false
  alarms on D_test: 31% and 30% (Opus 5.5's runs 1 and 2) and 37% (Qwen's run 2), against 64%
  for the control and 42–48% for Opus 5.5's free runs. Qwen's run 1 generated only bears and
  pandas. It wanted red pandas in its first round when that round's 30 images were already used,
  and did not come back to them; its red-panda false alarms stayed at 61%.
- **D_val agreed with D_test where it mattered.** After the runs, every round's model of these
  four runs (data seed 0) was also scored on D_test, which no agent saw
  ([table](../reports/rounds.md#d_val-against-d_test-round-by-round)). From one round to the
  next, D_val and D_test moved the same way in 8 of 11 AP changes and 10 of 11 false-alarm
  changes. Every change at least as large as the stop rule's thresholds (1.5 AP, 3 points) had
  the same sign on both; the four that did not were smaller. The largest disagreement was Opus
  5.5 run 2's second round: −0.4 AP on D_val, +4.1 on D_test, with more false alarms on both.
  Opus 5.5's run 1 and Qwen's run 2 submitted the round that was also best on D_test.
- **The comparison is at one training seed.** Every training in rounds runs at seed 0, the
  control's seed.
- **Caveats.** Two runs per agent. D_val is small (180 photos with a bear or panda, 200
  without): for changes below the stop rule's thresholds, its direction matched D_test's in only
  4 of 8.

Report: [reports/rounds.md](../reports/rounds.md), with each run's own report (Opus 5.5
[run 1](../reports/rounds_c1_report.md), [run 2](../reports/rounds_c2_report.md); Qwen
[run 1](../reports/rounds_q1_report.md), [run 2](../reports/rounds_q2_report.md)).

### In rounds, workflow mode

Does the local model do better when it only plans the images, and fixed code runs the loop?
Workflow mode keeps the rounds setup above, the same task text, tools, budget, D_val, stop rule
and scoring, and replaces the agent's loop with fixed code
([workflow.py](../src/agentic_synth/improve/workflow.py)). It ran four times, after the runs
above. Three more runs of Qwen as the agent in rounds, q3, q4 and q5, ran between them for
comparison: the same prompt and tools as Qwen's runs above, launched the same way. All seven
used the image check v2 ([reports/check.md](../reports/check.md)); the runs above used v1.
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
| + the control's 136 bears and pandas | 56.0 (55.2–57.1) | 31% | 21% |
| + the 136 look-alikes chosen by hand | 56.1 (54.7–56.9) | 20% | 21% |
| + workflow run 1's 59 images | 56.4 (55.5–57.5) | 19% | 21% |
| + workflow run 2's 30 images | 56.3 (55.0–58.3) | 20% | 21% |
| + workflow run 3's 55 images | 55.0 (53.4–57.9) | 22% | 21% |
| + workflow run 4's 60 images | 55.8 (55.3–56.7) | 23% | 22% |
| + Qwen run 3's 25 images | 54.4 (52.7–55.6) | 25% | 21% |
| + Qwen run 4's 30 images | 56.4 (55.2–57.3) | 22% | 21% |
| + Qwen run 5's 30 images | 53.6 (50.7–56.4) | 29% | 21% |

- **Workflow mode met the success rule in all four runs.** Against the control, false alarms
  fell by 12.7, 11.4, 9.3 and 8.8 points, lower on all 3 data seeds in every run, at +0.4,
  +0.3, −1.0 and −0.2 AP. Run 3 passed only just: its AP was 0.98 below the control's, inside
  the rule's 1-point margin by 0.02. The training seed alone moves AP by 0.6 on average and
  by up to 1.6, so another training seed could have put it on either side. At equal recall the
  four have 18%, 20%, 21% and 22% false alarms, against the control's 30%
  ([matched_recall.md](../reports/matched_recall.md)).
- **Qwen as the agent, with the same check, met it once in three runs.**
  - q4 cut false alarms by 9.7 points, lower on all 3 data seeds, at 0.4 AP above the control:
    a success.
  - q3 cut them by 6.9 points, lower on all 3 data seeds, but its AP was 1.7 below the
    control's, past the rule's 1-point margin. Most of that gap is data seed 1: 52.7 against
    57.1.
  - q5 cut them by 2.3 points, lower on 2 of 3 data seeds, at 2.5 AP below the control.
  - In the three pairs with the same seed numbers, the workflow run met the rule every time,
    the agent run once: q4, whose pair, workflow run 3, met it too. The pairs share little but
    the numbers (Seeds, above), so this is not a paired comparison of like with like.
  - At equal recall the two groups overlap: q3, q4 and q5 have 24.2%, 20.6% and 28.9% false
    alarms, the workflow runs 18.0%, 19.7%, 21.3% and 22.3%. q4 is below workflow runs 3 and 4.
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
  - Red-panda false alarms on D_test: 27%, 27%, 34% and 32% for the four workflow runs, 45%,
    24% and 53% for q3, q4 and q5, and 64% for the control.
- **A planning error that no check caught.** In workflow run 2's second round, Qwen asked for red
  pandas twice: 7 as look-alikes with no box, and 7 as pandas, with captions such as "A red panda
  in a forest". The plan check tests a look-alike's captions for its animal's name, not a bear's
  or panda's. The image check keeps a bear or panda image when OWLv2 finds the animal, and OWLv2
  scores red pandas as giant pandas. So round 2 trained on 7 red pandas boxed as pandas. Its D_val
  false alarms rose from 14.5% to 17.0%, though not on red pandas (11 of 32 in both rounds), and
  the stop rule ended the run. Round 1 was submitted, so the D_test results above do not include
  these images.
- **Against Opus 5.5 in rounds:** at 0.25 the workflow runs have about as many false alarms
  (19–23%, against 22% for both Opus 5.5 runs), at equal recall about as many or a little more
  (18–22%, against 17% and 20%), and less AP than Opus 5.5's run 1 (55.0–56.4, against 59.2 and
  55.6). Opus 5.5's runs used v1, which dropped some of their look-alikes. Trained again with the
  look-alikes v2 keeps, they reach 17.9% and 19.6% false alarms at 0.25, at 59.9 and 56.3 AP
  ([check.md](../reports/check.md#retrained-with-the-look-alikes-v2-keeps)). That retrain
  re-checks Opus 5.5's own images; it is not a new run.
- **Caveats.** Four workflow runs and three agent runs with v2. If the mode made no difference,
  a split at least as uneven as 4 of 4 against 1 of 3 would come up about 1 time in 7 (Fisher's
  exact test, one-sided). One of the four passes was by 0.02 points of AP, within the noise of
  one training seed. Whether the difference comes from the narrower planning task (one prompt
  with the round's numbers and sheets, and only the image sets to decide), from the plan
  check, or from chance, these runs cannot tell apart.

Report: [reports/rounds.md](../reports/rounds.md), with the agent runs' own reports
([q3](../reports/rounds_q3_report.md), [q4](../reports/rounds_q4_report.md),
[q5](../reports/rounds_q5_report.md)). The workflow's record of each round, the prompt's text,
the planner's answers and its plan, is in `evidence/runs/rounds/w1/workflow/` to
`w4/workflow/`.

### Limitations in detail

The README lists the main ones in one line each.
- **The tools and the client.** The image sheets wrote each false alarm's species under it, and
  `evaluate` counted the false alarms per species. Only the task kept the Opus 5.5 runs to the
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
  submitted ([above](#in-rounds-workflow-mode)).
- **Overwritten models.** The runs in rounds saved their models under the same file names as the
  free runs. That overwrote the free Qwen runs' models, so Qwen's run 2 in the README is a
  retrain of its image sets ([above](#qwen35-9b-free-mode)). It also overwrote a second training
  of the start model, at training seed 1, with a repeat of the same training. The code now keeps
  the two modes' files apart and never trains over another run's model.
- **The look-alikes chosen by hand were checked differently from v1:** for red pandas, OWLv2's
  "giant panda" boxes were ignored, and the kept ones were also looked at on contact sheets
  ([above](#generated-images-and-look-alikes), [scripts/bears_run.py](../scripts/bears_run.py)).
- **D_test was looked at before the runs, and reused.**
  - The label check ([scripts/bears_label_check.py](../scripts/bears_label_check.py)) began with
    a look at D_test, and it changed D_test most: 42 of the 49 boxes it removed are on D_test
    photos, 4 on D_dev and 3 on training photos. It also dropped 39 photos as toys, costumes,
    statues or unclear: 19 of D_test's, 6 of D_dev's and 14 training photos.
  - A vision-language model and a coding assistant made that check, and its record names no
    review by a person ([The setup](#the-setup)).
  - The same D_test scored every study on this page and every agent run. The image check v2 and
    workflow mode were designed after the earlier runs' D_test results, so D_test is not a fresh
    test set for the seven runs that used them.
  - No agent saw D_test: no MCP tool reaches it, and the scoring runs outside the agent.
    Claude Code's own shell and file tools could have reached it, and the Opus 5.5 sessions
    did not call them (the first limitation above).
- **D_val's labels** have not been checked: D_val was built after the label check, from other
  photos, and the check was not run on it.
- **The data seeds share photos:** any two of the three draws of real training photos have 12–14
  of their 292–296 photos in common, so the three data seeds are not independent samples.
- **Mac only:** latency is measured on a Mac.

### Next

The next experiment asks whether an agent finds the look-alike animals when it sees only the
false-alarm images, with no species names.
- It compares the agent's images with two fixed sets, animals picked at random and the species
  the tools named here, and measures how much of the gap between the two the agent closes.
- The agent records its claims through tools, so the server can check them against its own log.
- It also tests a simple fix: the false-alarm photos themselves as training images with no box.
- Its images go through check v2.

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
| default recipe, training seed 0 | 56.1 (54.7–56.9) | | 20.4% | 59.1 |
| the agent's pick: learning rate 0.0008, mosaic off for the last 500 of 988 steps, training seed 1 | **58.6** (58.4–58.9) | **+2.6** (+1.8 … +3.9) | 19.0% | 62.3 |
| the random search's pick: the default recipe, training seed 1 | 56.3 (55.5–57.2) | +0.2 (−1.5 … +2.5) | 19.9% | 60.2 |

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
  - Experiment A's test set, D_test: +2.6 (+2.3 … +2.9).
  - Its second, larger test set, D_test2: +0.8 (+0.6 … +1.1).
  - Both gains are positive on every data seed, and the base detector's 77 classes are
    forgotten less (+1.3 on D_test).
  - On Experiment A's dev set the change is only +0.4.
  - [reports/recipe_transfer.md](../reports/recipe_transfer.md)
- **The random search never stayed within the limit.** Its 8 trainings fired on 15–40% of
  D_dev's photos without a bear or panda, and 5 of them had left the 136 look-alikes out. Its
  best D_dev AP, 63.1, came at 16.3%. The rule therefore fell back to a reference training of
  the default recipe. Trained again, that pick shows how much training again alone moves the
  result: +0.2 on average, −1.5 to +2.5 per data seed. The agent's +2.6 is above that, and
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
