# Experiment A: three rare COCO classes

## Results

A YOLO26n detector, a small YOLO model, learns three rare COCO classes, the targets: fire
hydrant, stop sign and parking meter, from N = 20, 50 or 100 real photos each. Every training
starts from the same base detector, a YOLO26n trained on COCO's 77 other classes. Generated
images fill the gap:
- OWLv2, an open-vocabulary detector, boxes them. Boxes from a model, not a person, are
  pseudo-labels.
- A judge, Qwen3.5-9B asked yes/no questions about each image, drops the bad ones
  ([below](#the-judge-checked-against-a-person)).

The set names on this page are Experiment A's own: D_dev, D_test and D_test2 are COCO sets, not
the bear and panda sets that the README calls D_dev and D_test. A false alarm here is one wrong
detection: a box on something that is not a target.

**Results on two test sets that no agent or tool sees, AP50-95 x 100.** D_test is COCO's
validation set, val2017. D_test2 is every image of COCO's training set, train2017, with a
target that no other set here uses (2853), plus 10 000 without one; it has 10 to 20 times
D_test's objects per class. Seeds are data seeds, three draws of the real photos; +/- is the
standard deviation over them.

| | test set | fire hydrant | stop sign | parking meter | mean of targets |
|---|---|---|---|---|---|
| 20 real photos per class (3 seeds) | D_test | 25.2 +/- 0.8 | 39.1 +/- 1.9 | 12.6 +/- 0.5 | 25.7 +/- 0.5 |
| + 136 generated images that passed the judge (3 seeds) | D_test | **35.9 +/- 1.3** | **43.0 +/- 0.9** | **16.5 +/- 1.8** | **31.8 +/- 0.9** |
| 20 real photos per class (3 seeds) | D_test2 | 32.2 +/- 1.1 | 48.7 +/- 1.6 | 10.9 +/- 1.5 | 30.6 +/- 1.1 |
| + 136 generated images that passed the judge (3 seeds) | D_test2 | **42.3 +/- 0.3** | **53.9 +/- 0.5** | **13.6 +/- 0.7** | **36.6 +/- 0.4** |

- Generated images help most when real photos are few. On D_test: +6.1 points at N = 20 (mean
  of three data seeds; +4.7 on data seed 0), and on data seed 0 +1.6 at N = 50 and +0.2 at
  N = 100. On D_test2: +6.0 (+5.9 on data seed 0), +2.6 and +1.1. The same 136 images each
  time.
- The judge's first version agreed with a person no better than chance: Cohen's kappa, agreement
  beyond chance, was -0.03 on 187 hand-labelled images. Error analysis found three causes;
  the rebuilt judge reaches kappa 0.55 on held-out images. Filtering did not raise mAP at this
  scale, though.
- Planning agents (planners) ran the same closed loop under the same budget: look at the
  detector's failures on the dev set, D_dev, then generate, judge and train. Qwen3.5-9B ran
  twice on the same Mac (runs 1 and 2), and Opus 5.5 twice in Claude Code, Anthropic's agent
  app (runs 3 and 4). In run 3, Opus 5.5 planned best (57 of 120 images passed the judge,
  every training used, +3.7 on D_dev). Even so, no planner beat a random sample of the same
  size from the static pool: the 136 images above, made from built-in caption templates.
  Trained again at three training seeds, the training's own randomness, Opus 5.5's 57 images
  gave -1.0 to -0.1 points on D_test and +1.2 to +2.0 on D_test2; random samples of 57 gave +2.5
  to +4.8 and +3.8 to +5.4. The agents
  built narrow image sets aimed at the kinds of objects the detector missed most on D_dev
  (failure tags such as small or blurry, [below](#failure-analysis)), and those gains did not
  carry over to the test sets.
- In run 4, started from the static pool instead, Opus 5.5 added 82 images aimed at the
  failures of the detector trained with the pool. As a control, 78 images from the built-in
  templates, in the same generation modes and class mix (the template control), were added
  instead. On D_test2 both gave +6.2 (pool alone +5.5, three training seeds each); on D_test
  the template control did better. Aiming images at the detector's failures did not beat more
  images of the same kind. [Details below](#the-planning-agent).
- The training recipe an agent tuned for Experiment B's bear and panda detector, the training
  supervisor, used unchanged, adds +2.6 on D_test and +0.8 on D_test2, positive on every seed
  ([details](experiment_b.md#training-supervisor-an-agent-tunes-the-detector)).
- Fine-tuning forgets the base detector's 77 other classes: their AP on D_test drops from 18.1
  to 5.6. Mixing 6 instead of 2 photos of those classes into the training per real photo
  (replay), in the same 1000 steps, keeps 9.8, with the same target AP on D_test2 and a lower
  false-alarm cost ([details below](#forgetting-and-replay)).
- Text-only generation, the `free` generation mode (below; not the README's free mode), gave
  the largest gain from 26 images on D_dev and on D_test2, and it is the fastest mode. On D_test
  the three runs with one mode each were all within +/-2 points of the baseline, the real photos
  alone.
![D_dev AP against the number of real images: real only vs real + 136 synthetic](../reports/ablation_n.png)

## Setup

```mermaid
flowchart TD
    nP["Planner: Qwen3.5-9B, or an MCP client such as Claude Code<br/>reads the failure report, plans the next batch"]
    subgraph srv ["MCP server asd-mcp, under a budget of minutes, images and trainings"]
        direction LR
        nG["generate_images<br/>Z-Image-Turbo, FLUX 3 Klein<br/>free, layout, insert"] --> nL["pseudo_label<br/>OWLv2 for the target,<br/>base YOLO for 77 others"]
        nL --> nJ["judge_images<br/>Qwen3.5-9B, 6 checks"]
        nJ --> nT["train_detector<br/>YOLO26n, 1000 steps, MPS"]
        nT --> nE["evaluate, analyze_failures<br/>D_dev AP, recall per<br/>failure tag (small, night, ...)"]
    end
    nP -- "tool calls" --> srv
    srv -- "D_dev results and failures" --> nP
    srv -. "every call" .-> nDB[("DuckDB: runs, images, labels, judge scores,<br/>human labels, AP, failure tags, agent steps")]
```

- **Data.** The base detector learned the other 77 COCO classes and never saw a target object.
  The real training photos, D_real (N = 20 / 50 / 100 per class, three data seeds), come from
  train2017; D_dev (100 photos per class + 300 without a target, also train2017) is what the
  agent sees. D_test is all of val2017. D_test2
  ([scripts/test2_build.py](../scripts/test2_build.py)) is every train2017 image with a target
  that no other list uses, plus 10 000 without one. Both are evaluated outside the agent's
  tools.
- **Same compute for every run.** Each fine-tune starts from the same base weights with the
  same recipe (AdamW at learning rate 1e-3, no warmup of the bias learning rate, 1000 steps,
  mosaic augmentation off for the last ~100; chosen from a learning curve on D_dev,
  [reports/ft_curve_adamw1e-3_wb0.md](../reports/ft_curve_adamw1e-3_wb0.md)), and the last
  checkpoint is the result, so runs differ only in their data.
- **Noise.** The baseline, real photos alone, varies by 4.2 points on D_dev (the mean of the
  three targets) across the three data seeds; every tool reports this spread next to the gain,
  and the main result is repeated on three data seeds.

**Who sees which set.** The agents and their tools see only D_dev. The test sets are scored
outside the tools, once per model. The chart puts this experiment (A) next to Experiment B,
the bear and panda detector ([experiment_b.md](experiment_b.md)).

```mermaid
flowchart LR
    subgraph tr ["Train on"]
        tA["A: D_real, COCO train2017<br/>20 / 50 / 100 images per class<br/>3 data seeds"]
        tB["B: Open Images train<br/>10 / 50 images per class<br/>+ 200 real look-alikes, no box,<br/>a random sample: mostly dogs and cats<br/>3 data seeds"]
        tS["+ generated images"]
    end
    subgraph dv ["Choose on: what the agents see"]
        dA["A: D_dev, train2017<br/>100 images per class + 300 without"]
        dB["B: D_dev, Open Images validation (topped up with train photos)<br/>194 images, 104 without a bear or panda,<br/>about as many of each look-alike kind"]
    end
    subgraph te ["Report on: scored outside the agents' tools"]
        eA["A: D_test, COCO val2017, 5000 images"]
        eA2["A: D_test2, 2853 unused train2017 images<br/>with a target + 10 000 without"]
        eB["B: D_test, Open Images test (topped up with train photos)<br/>291 bears and pandas, 339 images without,<br/>about as many of each look-alike kind"]
    end
    tr --> nM(["fine-tuned YOLO26n"])
    nM --> dv
    nM --> te
```

### Generation

The generation tool has three modes. `free` here is a generation mode, text only; it is not the
README's free mode, an agent's budget mode.

| mode | generator | s / image | pass the judge | what it is good for |
|---|---|---|---|---|
| `free` | Z-Image-Turbo, text only, 9 steps | 25 | 85% | fast and varied; the object is always large |
| `layout` | FLUX 3 Klein, the box in the prompt | 32 | 51% | position and size, small objects too (`size="small"`) |
| `insert` | FLUX 3 Klein edit of a real COCO street photo | 59 | 32% | real backgrounds, but often an implausible placement |

![Generated images that passed the judge. Rows: free, layout. Columns: fire hydrant, stop sign, parking meter. Yellow: pseudo-labels.](../reports/figures/modes.jpg)

The insert-mode row is not published: those images are edits of COCO photos, and some of
their licences do not allow sharing edited copies.

Boxes come from OWLv2, not from the request: FLUX 3 places the object at about IoU 0.7 to 0.8
(intersection over union, the boxes' overlap) with the requested box, while OWLv2 and
Qwen3.5-9B agree with each other at 0.94 on the same images
([reports/box_source.md](../reports/box_source.md)). COCO boxes only the head of a parking meter,
so the query is "parking meter head", and of a nested pair (head, head + pole) the inner box is
kept. The other 77 classes on synthetic images get labels from the base detector, so generated
cars and people are not learned as background.

## The judge, checked against a person

The judge asks Qwen3.5-9B, a vision-language model, yes/no questions about each image, and
scores each answer by the probability of "yes" as the first answer token, P(yes), as the
published VQAScore method does. Version 1 asked four questions. 187 generated images were
labelled by hand on a small review page ([scripts/judge_review.py](../scripts/judge_review.py)),
and the judge was compared with them
([reports/judge_agreement.md](../reports/judge_agreement.md)):

| judge | images | precision | recall | Cohen's kappa |
|---|---|---|---|---|
| v1: present, real photo, crop, STOP text | all 187 | 72% | 90% | -0.03 |
| v2: six checks + per-box check | all 187 | 85% | 85% | 0.45 |
| v2 | 65 held out | 85% | 89% | 0.55 |

- **v1's four questions:** is the class present; is it a real photograph; does a crop around
  the box show the class; is a stop sign's STOP text right.
- **v2's six checks:** the class is present; a real photograph, not a drawing or a render; a
  crop around the main box shows the class; nothing strange about the object's place or size;
  one class-specific check (a stop sign's lettering is not garbled, a parking meter's box shows
  the head); every object of the class has a box. The per-box check asks the crop question for
  every further box of the class.
- **The 65 held out:** v2's checks and threshold were chosen on the other 122 images.
  [reports/judge_probe.md](../reports/judge_probe.md) gives kappa 0.57 for the same checks on the
  same 65 images: it scored them from v1's answers and its own answers to the new questions. The
  judge as built asked every question again, and reaches 0.55.

The three causes of v1's failure, and the fixes
([scripts/archive/judge_probe.py](../scripts/archive/judge_probe.py), questions and threshold
chosen on 122 of the hand-labelled images only, the other 65 held out,
[reports/judge_probe.md](../reports/judge_probe.md)):

1. **Implausible placement** in insert mode (half of those images were rejected by the person).
   "Is it a real photograph?" scored them 0.95 to 1.0, because they are photographs. New check:
   "Is anything strange or impossible about where the object is or how big it is?"

   Examples of rejected insert-mode images: a giant hydrant in a canal, a hydrant on an airport
   railing, a stop sign on a wing, a stop sign on a car bonnet. (The figure is not published:
   the images are edits of COCO photos, and some of their licences do not allow that.)

2. **Wrong boxes on parking meters**: OWLv2 returns both the head and head + pole with close
   scores. The pseudo-labelling now keeps the inner box (green below, the old label in red), and
   the judge asks on a tight crop whether the box shows the head.

   ![Parking meters: head + pole box in red, head box in green](../reports/figures/pm_fix.jpg)

3. **Junk extra boxes** a few pixels wide on lights and other signs. Every extra target box now
   gets its own crop question, and boxes below 0.5 are removed from the label (the image stays).
   Top row: lowest judge scores; bottom row: highest.

   ![Crops of extra boxes: red blobs and other signs score near 0, real parking meters near 1](../reports/figures/extra_boxes.jpg)

The STOP-text question was also turned around ("Is the lettering misspelled or garbled?"), so
the back of a sign, which has no text, no longer fails.

## Ablations

Each ablation changes one thing in the training
([reports/ablations.md](../reports/ablations.md), all numbers via SQL from DuckDB). One training
per number, at N = 20 and data seed 0 unless the row says otherwise; gains against the
baseline (real photos alone) of the same data seed; an empty cell was not measured:

| run | synthetic images | D_dev | D_test | D_test2 |
|---|---|---|---|---|
| all 136 images that passed the judge, data seeds 0 / 1 / 2 | 136 | +6.1 / +8.8 / +6.3 | +4.7 / +6.6 / +7.2 | +5.9 / +6.8 / +5.4 |
| the same, data seed 0, training seeds 0 / 1 / 2 | 136 | +6.1 / +6.2 / +6.1 | +4.7 / +5.7 / +6.0 | +5.9 / +5.3 / +5.2 |
| judge off: every image the pseudo-labelling kept | 187 | +6.5 | +5.0 | +5.4 |
| share of generated images 0.1 / 0.3 / 0.5 / 0.69 | 7 / 26 / 60 / 136 | +1.9 / +3.3 / +4.0 / +6.1 | | |
| one mode only: free / layout / insert | 26 each | +5.7 / +4.0 / +3.5 | +0.8 / -0.6 / +1.8 | +4.2 / +2.3 / +3.3 |
| random sample of the 136 | 32 / 48 / 57 | +4.8 / +4.0 / +5.3 | +3.0 / +4.8 / +4.8 | +3.3 / +4.5 / +4.3 |
| three random samples of 57 | 57 | +5.3 / +5.0 / +3.8 | +4.8 / +3.2 / +2.5 | +4.3 / +4.0 / +3.8 |
| N = 50 / N = 100 | 136 | +2.5 / +0.8 | +1.6 / +0.2 | +2.6 / +1.1 |

![Share of synthetic images](../reports/ablation_share.png)

![Generation mode: AP gain, and AP gain per GPU hour of generation](../reports/ablation_mode.png)

- **One training is noisy.** The same images trained with another training seed moved the
  target mean by up to 1.2 points on D_dev and 1.8 on D_test, and single classes on D_test by
  up to 4.8 ([reports/noise.md](../reports/noise.md), [reports/day8.md](../reports/day8.md)).
  Another random sample of the same size adds about as much again. On D_test2 the same
  retrainings span at most 1.0 point, so part of D_test's spread was the test set's own
  noise. Differences of 1 to 2 points between single trainings are not a ranking.
- **D_test2 agrees with D_dev, D_test less so.** Over the 38 models with generated images
  measured on all of them, the rank correlation of the gains is 0.93 between D_dev and D_test2,
  0.80 between D_dev and D_test, and 0.82 between the two test sets. D_test's 60 to 101 objects
  per class made it the noisiest of the three.
- More synthetic images helped at every step up to 136. The share and the count grow together
  here, and no optimum near a 30% share of generated images showed up.
- The judge's filtering did not raise mAP: 51 more images outweighed their noise. Its value at
  this scale is cleaner data, not AP.
- Mode comparison caveat: the judge passes different class mixes per mode (no insert-mode
  parking meter passed). On D_test the three 26-image runs all landed within +/-2 points of
  the baseline. On D_test2 all three helped, `free` most (+4.2, against +2.3 for `layout` and
  +3.3 for `insert`). `free` is also the fastest, so its lead per GPU hour in the chart holds
  there too; `layout` and `insert` swap places.

### Forgetting and replay

Every training so far mixed in 2 photos of the base detector's 77 classes per real photo, so
that it keeps them (replay: 120 for 60 real photos). The model still lost most of the 77 other
classes, and its most confident false alarms on D_test are other objects called a target (see
Limitations). Two more baselines replay 6x and 15x instead, in the same 1000 steps
([scripts/archive/replay_baseline.py](../scripts/archive/replay_baseline.py)), and the 136
images of the static pool were trained on each (`train_synth.py --ft ft_n20_s0_rp6`). AP50-95
x 100, N = 20, data seed 0. "False-alarm cost" is the AP lost when 5000 unused train2017
photos without a target join D_dev: D_dev minus D_dev + 5000 negatives
([below](#the-planning-agent)):

| training set | targets, D_test2 | targets, D_test | false-alarm cost | other 77, D_test |
|---|---|---|---|---|
| base detector | - | - | - | 18.1 |
| 60 real + 120 replay (2x, every run above) | 30.5 | 26.0 | 8.2 | 5.6 |
| ... + 136 synthetic | 36.4 | 30.7 | 9.1 | 6.6 |
| 60 real + 360 replay (6x) | 30.0 | 26.2 | 6.3 | 9.8 |
| ... + 136 synthetic | **36.3** | **31.8** | **6.2** | **10.0** |
| 60 real + 900 replay (15x) | 26.6 | 20.7 | 6.8 | 12.6 |
| ... + 136 synthetic | 34.9 | 31.9 | 5.5 | 12.7 |

- 6x replay costs nothing measurable: with the synthetic images, the targets stay the same on
  D_test2 (36.3 vs 36.4), D_test gains 1.1 points, the false-alarm cost falls from 9.1 to 6.2,
  and the other classes keep 10.0 instead of 6.6.
- The synthetic images themselves lift the other classes a little (5.6 → 6.6 at 2x), because
  generated cars and people get labels too.
- 15x keeps 12.7 of the base detector's 18.1. The real-only model then loses 4 points on its
  targets, because 1000 steps now hold fewer passes over the 60 real images. The synthetic
  images make up most of that (34.9), so their gain grows to +8.3 on D_test2.
- One training per row. The other-class differences are far beyond the baseline's seed spread
  (+/-0.2); target differences under 1 point are not.

## Failure analysis

`analyze_failures` tags every target object in D_dev once: by its box (small / medium / large,
cut off, one of several) and by Qwen3.5-9B (night, snow/rain/fog, partly hidden, blurry,
unusual look, steep angle). Qwen says "yes" too easily to the last four (median P(yes)
0.6 to 0.8). Its ranking looked right on the highest- and lowest-scored objects of each tag, an
informal look and not a measurement, so those tags go to the top quarter of each class. An
analysis then only runs the detector and counts recall, the share of objects found, per tag,
with words for the next captions (for small: "far away and small in the frame").

On the fire hydrant, synthetic data lifted large (0.61 → 0.77), occluded (0.17 → 0.30) and
steep-angle objects, and did nothing for small (0.04 → 0.04) and blurry ones: the generators
drew large, sharp hydrants. Two reasons were found: `free` mode ignores "far away", and
`layout` mode's boxes had a minimum of 0.5% of the image (~39 px). `generate_images` now takes
`size="small"`; FLUX 3 draws small objects about 1.6x larger than asked and slightly off, so
for small requests the pseudo-labelling matches by centre and size instead of IoU. Result: 8 of
8 small layout hydrants kept and passed the judge
([reports/label_judge_gen-20261112-234053-61c617.md](../reports/label_judge_gen-20261112-234053-61c617.md);
before the change, 0 of 8 were kept:
[reports/size_check_fire_hydrant_small.md](../reports/size_check_fire_hydrant_small.md)).

![Small hydrants in layout mode, with their pseudo-labels](../reports/figures/small.jpg)

## The planning agent

`uv run asd-agent` starts the MCP server as a child process, lists its tools and hands them to a
planner. The loop checks every call against the budget before it runs (a call that does not fit
comes back as an error saying what is left), tells the planner the remaining budget after every
turn, and asks for a final report when it runs out. Every turn and tool call goes to DuckDB
(`agent_steps`) and to a JSONL transcript. Qwen3.5-9B runs as the local planner with mlx_lm,
MLX's language-model library. It is the judge's model, loaded for each turn so that the
generators keep the memory. A Claude planner through the Anthropic API is implemented and
unit-tested with a fake client, but was not run: there is no API key.

The MCP server can also enforce the budget itself
(`asd-mcp --budget-minutes 210 --budget-images 120 --budget-trainings 3`, plus a
`budget_status` tool) and log every call. Any MCP client can then run the same experiment
under the same rules. Opus 5.5 did this in Claude Code, with
[configs/claude_planner.mcp.json](../configs/claude_planner.mcp.json) and
[prompts/claude_planner.md](../prompts/claude_planner.md), running on a subscription, not the API.
For the fourth run the server also takes `--eval-split`, `--start-model` and `--base-runs`
([configs/claude_planner_v3.mcp.json](../configs/claude_planner_v3.mcp.json)).

**How a planner's images are tested.** Each planner's final images are trained again next to a
control of the same size, at three training seeds, and scored on D_dev, D_test and D_test2.

```mermaid
flowchart LR
    nA["Planner's images<br/>aimed at D_dev's failure tags"]
    nC["Control of the same size<br/>runs 1-3: a random sample of the static pool<br/>run 4: the template control, same modes and classes"]
    nA --> nR["Retrain on the same real images<br/>1000 steps, training seeds 0-2"]
    nC --> nR
    nR --> nS["Score on D_dev, D_test and D_test2<br/>against the real-only baseline"]
```

**Runs 1 to 3, one task:** improve all three classes. Runs 1 and 2 were Qwen3.5-9B, run 3 Opus
5.5. Each run had the same budget (210 min, 120 generated images, 3 trainings) and saw only
D_dev. Runs 2 and 3 also got the measurements above as a short playbook in the system prompt:
which mode does what, small objects only in `layout` mode, generate for the failure tags with
the lowest recall, use the whole budget.

| planner | generated | passed the judge | trainings | D_dev | D_test | D_test2 |
|---|---|---|---|---|---|---|
| Qwen3.5-9B, local | 105 | 49, 48 of them trained on | 1 | +1.3 | -2.5 | +1.1 |
| Qwen3.5-9B + playbook | 120 | 32 | 2 | +0.7 | -1.9 | +0.2 |
| Opus 5.5 + playbook | 120 | 57 | 3 | +3.7 | -0.1 | +1.7 |
| random sample of the static pool, same count | | 48 / 32 / 57 | | +4.0 / +4.8 / +5.3 | **+4.8 / +3.0 / +4.8** | **+4.5 / +3.3 / +4.3** |

![Agent vs static images on D_dev, D_dev + negatives, D_test and D_test2, with ranges over retrainings; run 4 is compared with the pool plus 78 untargeted images](../reports/ablation_agents.png)

**How each planner worked:**
- **Qwen, run 1:**
  - It asked for 45 small objects in insert mode, the weakest mode; one passed.
  - Then it asked for 60 large, clear objects in `free` mode, which match none of the failure
    tags the detector missed most.
  - It trained once and stopped with half of the budget left.
  - Its close-up parking meters cost 6.4 points on D_test.
- **Qwen, run 2:**
  - It chose well on paper: small objects in layout mode for every class.
  - The judge passed 25 fire hydrants, 7 stop signs and no parking meters.
  - It again stopped with a training left.
- **Opus 5.5, run 3** ([its report](../reports/agent_claude_code.md)):
  - It ran batches of 6 to 10 images and dropped settings that failed. Small parking meters in
    groups passed 0 of 15; meters at real-like sizes passed 10 of 18.
  - Between trainings it read the failure analysis again.
  - It used the whole image budget and all three trainings, in 155 of 210 minutes.
  - On D_dev, fire hydrant rose above the noise (+7.8) and the other two classes stayed
    within it.

**Why the D_dev gains did not transfer:**
- **It is not noise.** Opus 5.5's 57 images and a random 57 were retrained with training
  seeds 1 and 2, and two more random samples of 57 were drawn. On D_test, Opus 5.5's set
  scored -1.0 to -0.1, the random samples +2.5 to +4.8. The smallest gap, 2.6 points, is
  larger than either range. On D_test2 the gap is smaller but just as clear: +1.2 to +2.0
  against +3.8 to +5.4.
- **The agents' image sets were narrow.** Each run built its set from what D_dev's failure
  analysis flagged: small, distant, blurry or bad-weather objects, almost all in `layout` mode.
  - From D_dev to D_test, the agents' sets lost 2.6 to 3.8 points.
  - Two of the three sets of one mode each lost 4.6 to 4.9 points.
  - Random samples of the static pool changed by -1.8 to +0.8 from D_dev to D_test.
- **Fire hydrant shows the effect most clearly.**
  - The targeted images raised the small-hydrant recall on D_dev from 0.04 to 0.15.
  - On D_test, the agents' fire hydrant AP moved by -2.0 to +1.7 points.
  - On D_test, every training at N = 20 with no agent's images gained 3.5 to 12.6 points on
    fire hydrant, layout-only included
    ([reports/ablations.md](../reports/ablations.md#d_test-coco-val2017)).
  - Precision and recall show where the difference is
    ([reports/pr_dev_test.md](../reports/pr_dev_test.md), at confidence 0.25). The agents'
    models make as many false alarms as those trained with random samples of the pool. They find
    fewer large, ordinary hydrants: 33 to 36 of 55 on D_test, against 40 to 43 with the random
    samples and 34 for the baseline. D_dev shows the same: 38 to 41 of 64, against 45 to 48.
- **The loop diagnosed and scored on the same set.** It read D_dev's misses in detail (the
  failure tags and descriptions of the missed objects) and was scored on D_dev. With about
  120 to 215 objects per class, that set cannot separate a real gain from a fit to its own
  objects.

**D_dev with realistic negatives.** D_dev had too few images without a target (see
Limitations), so its scores underweighted false alarms. I added 5000 unused train2017 photos
without a target (negatives) and re-scored the 12 models compared so far: the pool, three
random samples of it, the three one-mode sets, Qwen's two runs and Opus 5.5's three trainings
in run 3 ([reports/dev_negatives.md](../reports/dev_negatives.md),
[scripts/dev_negatives.py](../scripts/dev_negatives.py)). No model was retrained.
- The rank correlation of the gains with D_test rose from 0.63 to 0.87, and precision at
  confidence 0.25 fell to about 22%, close to D_test's 15 to 20%.
  - Over the 36 to 38 models measured since (retrainings and the fourth run included), the rank
    correlation with D_test is 0.82 for D_dev + negatives and 0.80 for plain D_dev
    ([reports/day8.md](../reports/day8.md)). The negatives help to tell a narrow set from a
    broad one. They do not rank models that are within 1 to 2 points of each other.
  - Against D_test2, the larger test set, over the same models: plain D_dev 0.93, D_dev +
    negatives 0.85, D_test 0.82. The rise against D_test does not repeat. The negatives made D_dev's
    mix of images like D_test's (about 95% without a target). They show the false alarms
    that D_dev hides, but they do not make it a better ranker.
- On this set the agent's gap behind the random sample is visible before D_test: -3.7 points
  for Opus 5.5, against -1.6 on the plain D_dev and -4.9 on D_test. With the negatives in
  its evaluation set, the agent would have seen that its images were behind.
- Twelve models from one seed, nested image sets: this shows a direction, not a precise
  figure.

**Run 4: Opus 5.5 on top of the static pool.** The same model and budget, with two changes
([prompt](../prompts/claude_planner_v3.md), [its report](../reports/agent_claude_code_v3.md)):
- Every training included the 136 pool images, so the agent could only add images.
- `evaluate` scored on D_dev + 5000 negatives, against the detector trained with the pool.

The playbook also got the numbers from runs 1 to 3.

| model | added images | D_dev | D_dev + negatives | D_test | D_test2 |
|---|---|---|---|---|---|
| static pool, training seeds 0 / 1 / 2 | 0 | +6.1 / +6.2 / +6.1 | +5.2 / +5.3 / +5.3 | +4.7 / +5.7 / +6.0 | +5.9 / +5.3 / +5.2 |
| + the agent's first batch / both batches (final) / second batch alone | 46 / 82 / 36 | +6.4 / +7.5 / +6.4 | +5.9 / +6.3 / +6.0 | +3.8 / +4.2 / +4.0 | +5.6 / +6.2 / +5.4 |
| + the agent's final 82, training seeds 0 / 1 / 2 | 82 | +7.5 / +8.1 / +7.9 | +6.3 / +8.0 / +6.7 | +4.2 / +3.3 / +5.1 | +6.2 / +6.0 / +6.4 |
| + the template control's 78 images, training seeds 0 / 1 / 2 | 78 | +6.6 / +5.6 / +6.9 | +5.3 / +5.5 / +6.0 | +5.4 / +6.2 / +4.7 | +6.2 / +5.7 / +6.7 |
| + Opus 5.5's 57 from run 3 | 57 | +6.6 | +6.0 | +5.1 | +6.0 |

- **What it did:**
  - It skipped small objects, which no model finds.
  - It aimed at the medium and large objects that the detector trained with the pool still
    missed: blurry, partly hidden or unusual stop signs, single parking meters, blurry or
    hidden hydrants.
  - 82 of 120 images passed the judge. `free` mode and `layout` mode without a size passed
    about 80%.
  - Scenes with two parking meters failed the judge's box check (8 of 10), although most
    meters in COCO stand in groups.
- **On its evaluation set:**
  - All three of the agent's own trainings (46, 82 and 36 added images) were 0.7 to 1.0 points
    above the pool. That is more than the pool's training-seed range there (0.1), but the same
    as adding run 3's narrow images (+0.7).
  - The planner itself called the gain within noise. It traced the gain to fewer false
    alarms, not to the groups it targeted, whose recall moved by one to three objects.
  - Its most consistent class, stop sign (+1.6 to +4.5 over the pool alone), moves by 3.3
    points on that set with the training seed alone.
- **On D_test:** all three of them scored below all three trainings of the pool, at training
  seeds 0 to 2 (+3.8 to +4.2, against +4.7 to +6.0).
- **The targeting test** tests the planner's own explanation, that any varied images would
  do the same
  ([scripts/archive/untargeted_pool.py](../scripts/archive/untargeted_pool.py),
  [reports/day8.md](../reports/day8.md)). The template control used the built-in captions, no
  scenes and no conditions, in the agent's modes: `free`-mode parking meters and stop signs,
  `layout`-mode hydrants without a size. After the judge, it kept as many per class as the
  agent had: 78 images, since only 28 of 48 parking meters passed where the agent had 32.
  Both sets were trained on top of the pool with the same three training seeds, then on data
  seeds 1 and 2.
  - On the agent's own evaluation set the targeted images lead: +7.0 against +5.6 (means over
    the training seeds). That is the set the agent aimed and scored them on.
  - On D_test2 they are equal: +6.2 (+6.0 to +6.4) against +6.2 (+5.7 to +6.7). Over all five
    trainings, data seeds included: +6.1 against +6.4. On D_test, over the same five trainings:
    +5.1 against +6.7.
  - Per class on D_test2, both lifted parking meter the same (pool +1.8, then +3.1 and +3.0);
    fire hydrant and stop sign stayed within 1 point of the pool.
- **What it shows:**
  - Starting from the pool removed the large loss of runs 1 to 3.
  - Aiming at the failures added nothing over as many images from the templates. About 80
    more images of either kind add about 0.7 points on D_test2, close to one training's range.
  - The agent's lead existed only on the set it diagnosed and scored on.

**What I would change next:**
1. Run the failure analysis on one half of D_dev and score on the other half. Retrain every
   candidate with two or more training seeds before accepting a gain under about 1.5 points;
   trainings, not images, then become the binding budget.
2. Make 6x replay the default recipe and repeat the main comparison with it.
3. Calibrate the judge:
   - Let the box check match any labelled parking meter, since most stand in groups.
   - Recheck the crop and completeness checks for small stop signs and meters.

## Limitations

- Many ablations are one training each, on D_dev. The main result is repeated on three data
  seeds and checked on both test sets. Judge off is one training, on data seed 0, scored on
  both test sets too. A single training's target mean moves by up to 1.8 points on D_test and
  1.0 on D_test2 with the training seed alone, so single-run differences smaller than that are
  not a ranking. The replay rows are single trainings.
- The judge was validated against one person's labels on 187 images.
- Each planner ran once, on one data seed. Run 3's and run 4's final images were retrained
  with other training seeds, run 4's also on data seeds 1 and 2. D_dev has 119 to 215 objects per
  target class: too few to rank image sets that differ by 2 to 3 points, which is why the test
  sets are reported next to it.
- D_dev has too few negatives. Half of its 600 images contain a target; in D_test fewer than
  200 of 5000 do. Every model makes about the same number of false alarms per image on both
  sets, but D_test has 16 times as many images without a target (4819 against 300). As a
  result, precision at confidence 0.25 is 56 to 68% on D_dev and 15 to 20% on D_test.
  - The most confident false alarms are toilets, buses, bottles and post boxes called parking
    meters at 0.9 or more. This is the fine-tuning's forgetting of the 77 other classes, and it
    hurts every model, the baseline included.
  - Adding 5000 negatives fixes the ratio (see [the agent section](#the-planning-agent)). Choosing the
    dev set's design was checked against D_test, which is one more use of the test set; no
    model or recipe was chosen this way.
- D_test has now scored 43 models with generated images: the 40 of
  [reports/ablations.md](../reports/ablations.md#d_test-coco-val2017) and the 3 trainings of
  the supervisor's recipe ([reports/recipe_transfer.md](../reports/recipe_transfer.md)). No
  model was chosen on it, but run 4's setup (start from the pool, broad images) was designed
  after seeing runs 1 to 3 on D_test.
  D_test2 was built for that reason, after every image set and recipe above had been fixed,
  and every model was scored on it once. It comes from train2017, like D_dev and D_real,
  which may help D_dev agree with it. It has more images with a target (22%) than D_test
  (4%), so false alarms weigh less on it.
- The static pool came from the built-in caption templates, with the boxes' sizes and places
  taken from data seed 0's real photos; data seeds 1 and 2 reuse it.
- COCO labels are noisy (some "stop signs" are no-entry signs; some meters are unlabelled).
- FLUX 3 Klein's licence is non-commercial, with commercial generation of outputs only for
  users under a revenue limit ([THIRD_PARTY.md](../THIRD_PARTY.md)); Z-Image-Turbo, Qwen3.5
  and OWLv2 are Apache-2.0.
