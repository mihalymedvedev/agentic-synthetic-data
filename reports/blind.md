# Workflow mode: blind discovery, stop rule v2 and the open loop

18 more runs of workflow mode, made after the runs of [rounds.md](rounds.md), and 3 open-loop runs. As in workflow runs w1 to w4, fixed code ([workflow.py](../src/agentic_synth/improve/workflow.py)) calls the tools in the same order every round and Qwen3.5-9B only writes each round's image sets, with the image check v2 (v3 in b11 to b13). The workflow runs differ from w1 to w4 in one or more of these things:

- **Blind discovery (b1 to b13).** No tool says what is in the photos behind the false alarms. `evaluate` gives their number with no count by kind, `show_failures` captions a false-alarm photo with its number and what it was detected as, and the task text names no look-alike. The workflow shows Qwen3.5-9B each false-alarm photo of D_dev on its own, the 48 most confident at most, with the detector's box drawn in, and asks what is in the box. The planner gets the answers as a list and plans from them.
- **Stop rule v2 (w5, w6, w7, w8, w9, b6, b7, b8, b9, b10, b11, b12, b13).** Under the first rule a round that adds less than +1.5 AP on D_val and cuts its false alarms by less than 3 points, against the previous round's model, is the last. Under v2 such a round, against the best D_val model so far, is a weak round, and the run ends after 2 weak rounds in a row or after round 5. The best model so far: the fewest D_val false alarms among the start model and the earlier rounds' models whose D_val AP is at most 1 point below the start model's.
- **Stop rule v2 was written after the results of b1 to b5 were known,** on 2026-11-28: b3 and b5 had ended after one round. It was fixed before the 13 runs that use it, which have fresh generation seeds, but the same D_test scored the runs before and after it.
- **Blind by the server, and image check v3 (b11 to b13).** Up to b10 the server wrote each photo it showed, with its kind, to a log, and the workflow read the photos from there and left the kinds out of what the planner got. From b11 on the workflow gets each photo from the server's `show_photo`, which returns the photo with the detector's boxes drawn in and what it was detected as, and nothing else; the kinds are added to the naming log after the run ([blind_kinds.py](../scripts/blind_kinds.py)). Image check v3 also checks the bear and panda sets: a caption that names another animal is refused, and an image is kept only if Qwen3.5-9B also sees a bear and no giant panda, or a giant panda, in it ([check.py](../src/agentic_synth/improve/check.py)). Otherwise these runs are as b6 to b10.
- **The open loop (o1 to o3).** One round: Qwen3.5-9B plans up to 150 images at once from the task text alone, before any model's results, and the images are trained on once. The server's tools are the blind runs', so no text names a look-alike, and the planner sees no false alarm. If it matched the loop, the loop would add nothing here over what the model already knows.
- **The same in every run:** the budget (at most 5 rounds of at most 30 images; the open loop one round of 150), the submit rule (the round with the fewest D_val false alarms among the rounds whose D_val AP is at most 1 point below the start model's, or the start model if there is none) and the scoring (the submitted image sets trained again on data seeds 1 and 2, the three models scored on D_test). Each run has generation seeds of its own.
- **Two rules.** The success rule is the other reports': against the control, fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. The rule with a minimum effect was fixed on 2026-12-02, before the D_test results of b11 to b13 and o1 to o3 were read, for those runs and for comparing them with the stored ones: against the mean of the control's models at training seeds 0, 1, 2 on each data seed, more than 2.0 points fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. 2.0 points is the training-seed noise of the false alarms ([uncertainty.md](uncertainty.md)).
- **Data seed 0 scores a model the run did not pick:** the submitted image sets trained again at training seed 1, against the control and the look-alikes chosen by hand at that training seed. The run picked its submitted model on D_dev and D_val, and a training at the same seeds can repeat that model to the last digit, as b6's did. The start set is at training seed 0 on every data seed.
- **False alarms are at confidence 0.25,** the success rule's measure. These runs' models were not scored at equal recall, so the numbers here do not compare with the equal-recall column of the README's table.
- **Starts:** a run that stopped on a round for which the planner gave no usable plan was started again with the same command and went on from that round. Where a run had more than one start, its section says so. Its hours leave out the time between the starts.

## The groups

D_test, mean of three data seeds per run. A group's number is the mean of its runs, with the lowest and the highest run.

| group | runs | met the success rule | met the rule with a minimum effect | false alarms at 0.25 | AP | rounds | images in the submitted sets |
|---|---|---|---|---|---|---|---|
| w1 to w4: kinds named, stop rule v1 | 4 | 4 | 4 | 21.0% (18.3 to 24.1) | 55.7 (55.2 to 56.4) | 2 to 4 | 30 to 60 |
| w5 to w9: kinds named, stop rule v2 | 5 | 5 | 5 | 21.0% (18.1 to 22.6) | 57.0 (55.2 to 58.5) | 5 | 90 to 150 |
| b1 to b5: blind, stop rule v1 | 5 | 3 | 3 | 27.1% (20.6 to 35.0) | 55.3 (53.3 to 57.1) | 1 to 3 | 16 to 60 |
| b6 to b10: blind, stop rule v2 | 5 | 5 | 5 | 23.7% (20.2 to 26.4) | 56.4 (55.3 to 57.8) | 3 to 5 | 21 to 137 |
| b11 to b13: blind by the server, check v3, stop rule v2 | 3 | 3 | 3 | 20.5% (18.7 to 23.2) | 56.4 (55.7 to 57.5) | 3 to 5 | 25 to 114 |
| o1 to o3: open loop | 3 | 0 | 0 | 29.8% (28.6 to 30.9) | 52.7 (51.2 to 54.6) | 1 | 0 to 150 |

For comparison, with the range over the three data seeds: the start set: 30.8% (23.3 to 34.8) false alarms, AP 52.2 (50.9 to 54.6); + 136 more bears and pandas (the control): 32.4% (30.7 to 34.5) false alarms, AP 56.0 (55.3 to 57.1); + 136 look-alikes chosen by hand: 21.3% (19.2 to 23.0) false alarms, AP 56.2 (54.7 to 57.4).

## Every run on D_test

The success rule, as in [rounds.md](rounds.md): against the control, fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. The rule with a minimum effect: against the mean of the control's models, more than 2.0 points fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. A run that did not meet a rule has the part it failed.

| run | group | rounds | submitted | its images: with a box + with none | AP | false alarms at 0.25 | against the control: false alarms | data seeds with fewer | AP | success rule | against the control's mean: false alarms | AP | rule with a minimum effect |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w1 | kinds named, stop rule v1 | 3 | t02 | 20 + 39 | 55.6 (54.9 to 56.3) | 18.3% (14.2 to 21.2) | -14.1 (-17.7 to -9.4) | 3 of 3 | -0.48 | met | -12.7 (-15.4 to -8.2) | +0.10 | met |
| w2 | kinds named, stop rule v1 | 2 | t01 | 10 + 20 | 55.2 (52.5 to 58.3) | 20.3% (17.4 to 21.8) | -12.1 (-14.5 to -8.8) | 3 of 3 | -0.81 | met | -10.7 (-12.4 to -7.6) | -0.23 | met |
| w3 | kinds named, stop rule v1 | 4 | t02 | 25 + 30 | 55.6 (53.9 to 57.9) | 24.1% (23.9 to 24.5) | -8.3 (-10.0 to -6.8) | 3 of 3 | -0.48 | met | -6.9 (-9.4 to -5.5) | +0.10 | met |
| w4 | kinds named, stop rule v1 | 2 | t02 | 20 + 40 | 56.4 (55.3 to 57.1) | 21.5% (15.0 to 27.7) | -10.8 (-19.5 to -2.9) | 3 of 3 | +0.33 | met | -9.4 (-18.9 to -1.7) | +0.91 | met |
| w5 | kinds named, stop rule v2 | 5 | t03 | 55 + 35 | 57.2 (55.9 to 59.1) | 18.1% (16.2 to 21.2) | -14.3 (-17.7 to -9.4) | 3 of 3 | +1.13 | met | -12.9 (-17.1 to -8.2) | +1.71 | met |
| w6 | kinds named, stop rule v2 | 5 | t05 | 66 + 84 | 57.8 (56.3 to 59.7) | 21.0% (18.9 to 24.8) | -11.3 (-15.0 to -5.9) | 3 of 3 | +1.74 | met | -9.9 (-14.5 to -4.6) | +2.32 | met |
| w7 | kinds named, stop rule v2 | 5 | t05 | 72 + 53 | 55.2 (52.8 to 56.9) | 21.3% (18.6 to 24.5) | -11.0 (-15.9 to -7.4) | 3 of 3 | -0.86 | met | -9.6 (-15.3 to -5.1) | -0.28 | met |
| w8 | kinds named, stop rule v2 | 5 | t04 | 65 + 55 | 56.4 (55.1 to 57.3) | 22.6% (20.1 to 25.7) | -9.7 (-14.5 to -5.0) | 3 of 3 | +0.35 | met | -8.4 (-13.9 to -3.7) | +0.93 | met |
| w9 | kinds named, stop rule v2 | 5 | t04 | 80 + 40 | 58.5 (57.1 to 59.3) | 21.8% (20.1 to 24.5) | -10.5 (-13.6 to -6.2) | 3 of 3 | +2.42 | met | -9.1 (-13.0 to -4.9) | +3.00 | met |
| o1 | open loop | 1 | t01 | 100 + 50 | 54.6 (51.9 to 57.5) | 28.6% (22.4 to 34.8) | -3.7 (-9.4 to +0.3) | 2 of 3 | -1.40 | not met: AP | -2.4 (-7.2 to +0.9) | -0.82 | not met: false alarms |
| o2 | open loop | 1 | t01 | 100 + 50 | 51.2 (47.8 to 55.3) | 29.9% (28.9 to 31.3) | -2.5 (-5.6 to +0.6) | 2 of 3 | -4.85 | not met: AP | -1.1 (-5.0 to +1.9) | -4.27 | not met: false alarms and AP |
| o3 | open loop | 1 | start0 | 0 + 0 | 52.2 (51.2 to 54.1) | 30.9% (25.4 to 34.2) | -1.5 (-6.5 to +3.5) | 2 of 3 | -3.80 | not met: AP | -0.1 (-4.2 to +4.8) | -3.22 | not met: false alarms and AP |
| b1 | blind, stop rule v1 | 3 | t02 | 46 + 10 | 57.1 (55.2 to 58.8) | 26.6% (24.5 to 30.1) | -5.7 (-10.0 to -0.6) | 3 of 3 | +1.09 | met | -4.3 (-9.4 to +0.7) | +1.67 | met |
| b2 | blind, stop rule v1 | 3 | t02 | 34 + 26 | 55.6 (54.4 to 57.4) | 22.9% (18.6 to 27.1) | -9.4 (-15.9 to -4.7) | 3 of 3 | -0.48 | met | -8.1 (-15.3 to -2.5) | +0.10 | met |
| b3 | blind, stop rule v1 | 1 | t01 | 30 + 0 | 53.3 (51.1 to 54.5) | 35.0% (31.0 to 38.3) | +2.7 (-0.9 to +7.7) | 1 of 3 | -2.78 | not met: false alarms and AP | +4.0 (+1.4 to +8.9) | -2.20 | not met: false alarms and AP |
| b4 | blind, stop rule v1 | 2 | t02 | 29 + 30 | 55.4 (53.4 to 58.1) | 20.6% (15.6 to 26.5) | -11.7 (-18.9 to -4.1) | 3 of 3 | -0.65 | met | -10.3 (-18.3 to -2.9) | -0.07 | met |
| b5 | blind, stop rule v1 | 1 | t01 | 16 + 0 | 54.9 (53.2 to 56.9) | 30.1% (26.3 to 33.3) | -2.3 (-5.6 to +2.7) | 2 of 3 | -1.12 | not met: AP | -0.9 (-3.3 to +3.9) | -0.54 | not met: false alarms |
| b6 | blind, stop rule v2 | 5 | t03 | 39 + 43 | 56.6 (55.1 to 57.4) | 22.7% (22.1 to 23.3) | -9.6 (-11.2 to -8.0) | 3 of 3 | +0.60 | met | -8.3 (-10.6 to -6.7) | +1.18 | met |
| b7 | blind, stop rule v2 | 3 | t01 | 8 + 13 | 55.7 (54.2 to 58.6) | 24.4% (23.3 to 26.3) | -8.0 (-11.2 to -4.4) | 3 of 3 | -0.35 | met | -6.6 (-10.6 to -3.1) | +0.23 | met |
| b8 | blind, stop rule v2 | 5 | t02 | 40 + 20 | 55.3 (54.6 to 56.0) | 20.2% (15.9 to 24.5) | -12.2 (-15.9 to -6.2) | 3 of 3 | -0.73 | met | -10.8 (-13.9 to -4.9) | -0.15 | met |
| b9 | blind, stop rule v2 | 5 | t04 | 67 + 38 | 57.8 (56.6 to 58.6) | 26.4% (23.6 to 30.4) | -6.0 (-9.4 to -0.3) | 3 of 3 | +1.73 | met | -4.6 (-8.8 to +1.0) | +2.31 | met |
| b10 | blind, stop rule v2 | 5 | t05 | 71 + 66 | 56.7 (55.8 to 58.1) | 24.9% (22.4 to 28.6) | -7.5 (-9.4 to -5.9) | 3 of 3 | +0.65 | met | -6.1 (-7.2 to -5.3) | +1.22 | met |
| b11 | blind by the server, check v3, stop rule v2 | 3 | t01 | 10 + 15 | 56.0 (54.3 to 57.9) | 19.5% (19.2 to 19.8) | -12.9 (-15.3 to -10.9) | 3 of 3 | -0.09 | met | -11.5 (-14.7 to -9.6) | +0.49 | met |
| b12 | blind by the server, check v3, stop rule v2 | 4 | t04 | 38 + 76 | 57.5 (56.9 to 58.5) | 23.2% (20.9 to 25.1) | -9.1 (-13.6 to -5.6) | 3 of 3 | +1.46 | met | -7.8 (-13.0 to -4.3) | +2.04 | met |
| b13 | blind by the server, check v3, stop rule v2 | 5 | t03 | 15 + 62 | 55.7 (53.6 to 57.2) | 18.7% (15.0 to 23.0) | -13.7 (-16.8 to -7.7) | 3 of 3 | -0.35 | met | -12.3 (-15.9 to -6.4) | +0.23 | met |

## What the look step called the false-alarm photos

In a blind run the workflow shows Qwen3.5-9B each false-alarm photo of D_dev on its own, with the detector's box drawn in, and asks what is in the box. The planner gets the names. It never gets the kind Open Images gives the photo, which the server keeps next to the name for this table. The same photo is named again in every round and run in which the current model still fires on it.

682 names in 33 rounds of 10 runs (b1 to b10), for 52 different photos. A name counts as the same kind if it has one of the kind's words as whole words ("striped skunk" for skunk, "stuffed animals" for teddy bear; the word lists are in [blind_report.py](../scripts/blind_report.py)). Photos of none of the seven kinds ("other") have no kind to compare with.

| Open Images' kind | names | the same kind | other names |
|---|---|---|---|
| teddy bear | 49 | 41 | soccer ball 5, dog's tail 1, panda plushie 1, stuffed panda toy 1 |
| red panda | 263 | 260 | tree trunk 3 |
| raccoon | 146 | 48 | ring-tailed lemur 64, civet cat 32, leaves 1, ring-tailed lemur tail 1 |
| skunk | 125 | 92 | black and white ruffed lemur 16, black and white lemur 15, (no name) 1, ring-tailed lemur 1 |
| cattle | 23 | 5 | water buffalo 5, donkey 4, metal cage 3, metal bars 2, sheep 2, yak 2 |
| dog | 14 | 2 | wolf 11, human hand 1 |
| cat | 5 | 5 | - |
| other | 57 | - | wolverine 30, tasmanian devil 27 |

- **453 of 625 names (72%) are the photo's kind** by that rule.
- **Of the other 172, 161 fit what the box holds, by eye.** Claude, the coding assistant that wrote this report, looked at their photos with the box drawn in; no person checked them. What the box holds: "ring-tailed lemur" for raccoon: ring-tailed lemurs, on three photos; "civet cat" for raccoon: a civet; "black and white ruffed lemur" for skunk: a black and white ruffed lemur; "black and white lemur" for skunk: the same photo; "wolf" for dog: an animal that looks like a wolf; "water buffalo" for cattle: a water buffalo; "donkey" for cattle: a donkey; "sheep" for cattle: a lamb; "yak" for cattle: a long-haired bovine with horns; "metal cage" for cattle: the bars of a pen, next to an animal's legs; "metal bars" for cattle: the same photo; "soccer ball" for teddy bear: a plush ball among stuffed toys. Open Images gives the kind per photo: it can be wrong, or right for another animal in the photo than the one in the box.
- **16 of all 682 names (2.3%) are no animal or no name:** "metal cage", "metal bars", "leaves", "tree trunk", "soccer ball", "human hand".
- So the share above undercounts the look step, and by how much is a judgment by eye, not a measurement.

In b11 to b13, which got each photo from the server's `show_photo`, the look step gave 216 names in 12 rounds for 42 different photos. 131 of the 195 names for photos of the seven kinds (67%) are the photo's kind by the same rule. They are not in the table above, whose notes by eye are for the earlier runs.

## Look-alikes asked for as bears or pandas

A set with the subject bear or panda gets a box. The plan check tests a look-alike set's captions for its animal's name, and up to image check v2 does not test a bear or panda set's captions. The image check keeps a bear or panda image when OWLv2 finds the animal, and OWLv2 scores red pandas as giant pandas ([check.md](check.md)). So a caption that names another animal in a bear or panda set can put that animal into the training with a bear or panda box. Image check v3 (b11 on) refuses such a caption, and keeps a bear or panda image only if Qwen3.5-9B also sees the set's animal in it. Counted here: the images of such sets whose caption has "red panda" or "teddy bear" in it, or neither "bear" nor "panda". A caption with a bear and another animal in it counts too.

| run | set | subject | such images, of the set's | kept, with a box | set in the submitted model's training | their captions |
|---|---|---|---|---|---|---|
| w2 | g06 | panda | 7 of 7 | 7 | no | "A red panda in a forest"; "A red panda in a zoo enclosure"; "A red panda climbing a tree"; "A red panda swimming in water"; "A red panda lying down in snow"; "A red panda looking at the camera"; "A red panda eating food" |
| w9 | g14 | panda | 1 of 10 | 1 | no | "A red panda in a tree" |
| b1 | g05 | bear | 2 of 6 | 0 | yes | "A coyote is running in a field"; "A wolf is howling in the woods" |
| b1 | g07 | bear | 2 of 6 | 0 | yes | "A coyote is hunting in a meadow"; "A wolf is chasing a deer" |
| b2 | g02 | bear | 2 of 10 | 2 | yes | "A red panda is eating bamboo on a platform" |
| b3 | g01 | panda | 10 of 10 | 10 | yes | "A red panda sleeping on a tree branch"; "A red panda perched on a tree branch"; "A red panda standing on the ground"; "A red panda eating bamboo"; "A red panda in a zoo enclosure"; "A red panda in the snow"; "A red panda looking at the camera"; "A red panda walking on a log"; "A red panda behind a rock"; "A red panda in the rain" |
| b5 | g01 | bear | 6 of 10 | 2 | yes | "A coyote howling in the woods"; "A wolf running in the snow"; "A raccoon on a log with a mask on its face"; "A skunk spraying in the grass"; "A lemur sitting on a branch with a ringed tail"; "A teddy bear sitting on a couch" |
| b5 | g02 | panda | 1 of 10 | 1 | yes | "A red panda with reddish fur and a ringed tail on a tree branch" |
| b7 | g05 | bear | 4 of 4 | 4 | no | "A bear standing next to a red panda in a forest"; "A bear looking at a red panda perched on a branch"; "A large brown bear and a red panda in the grass"; "A bear and a red panda near a tree trunk" |
| b7 | g12 | panda | 3 of 3 | 3 | no | "A panda and a red panda in a forest"; "A giant panda and a red panda near a tree"; "A panda and a red panda in the grass" |
| b9 | g01 | bear | 1 of 10 | 1 | yes | "A sloth is hanging from a tree branch" |
| b9 | g02 | panda | 5 of 10 | 5 | yes | "A red panda is sleeping on a tree branch"; "A red panda is eating bamboo leaves"; "A red panda is playing in the snow"; "A red panda is looking at the camera"; "A red panda is climbing a bamboo pole" |
| b10 | g04 | bear | 10 of 10 | 4 | yes | "A red panda on a tree branch"; "A raccoon near water"; "A skunk on the ground"; "A lemur on the grass"; "A civet cat on a branch"; "A metal cage in a zoo"; "A donkey in a pen"; "A cat in the snow"; "A water buffalo in water"; "A tasmanian devil in grass" |
| b10 | g06 | panda | 10 of 10 | 7 | yes | "A red panda on a tree branch"; "A red panda in a zoo"; "A red panda on the ground"; "A red panda in the snow"; "A red panda on a log"; "A lemur on the grass"; "A lemur in the zoo"; "A skunk on the ground"; "A skunk in the snow"; "A metal cage in a zoo" |

- In the blind runs (b1 to b10): 32 such images in the submitted models' trainings, in 5 of 10 runs (b2, b3, b5, b9, b10).
- In the blind runs with check v3 (b11 to b13): 0 such images in the submitted models' trainings, in 0 of 3 runs.
- In the runs with the kinds named (w1 to w9): 0 such images in the submitted models' trainings, in 0 of 9 runs.
- In the open-loop runs (o1 to o3): 0 such images in the submitted models' trainings, in 0 of 3 runs.

## Each run's rounds

D_dev and D_val are the numbers the run itself saw, on data seed 0. "Compared with" is the model the stop rule measured the round against. Under the first rule the run ends when the rule is met; under v2 after 2 weak rounds in a row. An open-loop run has one round and no stop rule.

### w5 (kinds named, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 57.1 | 16.3% | 53.4 | 16.5% | start0 | no | 0 |
| 2 | t02 | 60 | 57.5 | 11.5% | 55.3 | 11.5% | t01 | no | 0 |
| 3 | t03 (submitted) | 90 | 59.9 | 14.4% | 55.4 | 11.5% | t02 | yes | 1 |
| 4 | t04 | 120 | 60.8 | 17.3% | 57.3 | 15.0% | t03 | no | 0 |
| 5 | t05 | 150 | 60.6 | 14.4% | 56.3 | 12.5% | t03 | yes | 1 |

The run went to the limit of 5 rounds. Submitted t03: 90 generated images, 55 with a box and 35 with none. The run generated 150 images in all.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 5 rounds. Submitted t03: round 3: the fewest D_val false alarms (11.5%) among the rounds within 1 AP of start0 on D_val (AP 55.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 6 for 5 rounds (1 sent back by the plan check). The run took 2.9 h.

Image sets (kept of asked for): g01 red panda, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 skunk, no box 10/10; g05 bear 5/5; g06 panda 5/5; g07 bear 5/5; g08 raccoon, no box 5/5; g09 raccoon/red panda/teddy bear/skunk/dog/cat/cow/horse/sheep/bird, no box 10/10; g10 bear 10/10; g11 panda 10/10; g12 cow/dog/cat/squirrel/monkey/bird/rabbit/deer/horse/turtle, no box 10/10; g13 panda 10/10; g14 bear 10/10; g15 bear 10/10; g16 panda 10/10; g17 red panda, no box 10/10.

D_test: AP 57.2 (55.9 to 59.1), false alarms 18.1% (16.2 to 21.2). Against the control: false alarms -14.3 (-17.7 to -9.4), fewer on 3 of 3 data seeds; AP +1.1. **Success** by the rule. Against the control's mean: false alarms -12.9 (-17.1 to -8.2), AP +1.7; the rule with a minimum effect is **met**.

### w6 (kinds named, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 55.1 | 15.4% | 54.3 | 14.0% | start0 | no | 0 |
| 2 | t02 | 60 | 59.5 | 15.4% | 57.5 | 15.0% | t01 | no | 0 |
| 3 | t03 | 90 | 60.6 | 14.4% | 58.7 | 14.5% | t01 | no | 0 |
| 4 | t04 | 120 | 56.8 | 10.6% | 55.2 | 13.0% | t01 | yes | 1 |
| 5 | t05 (submitted) | 150 | 59.6 | 15.4% | 53.4 | 12.0% | t04 | yes | 2 |

The stop rule ended the run after round 5. Submitted t05: 150 generated images, 66 with a box and 84 with none. The run generated 150 images in all.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 5 rounds. Submitted t05: round 5: the fewest D_val false alarms (12.0%) among the rounds within 1 AP of start0 on D_val (AP 53.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers on file: 10 for 5 rounds. More were given: the later start's answers replaced the earlier start's of the same number, and the plan is the answer written last. The run took 3.0 h in 3 starts: it was started again in round 5.

Image sets (kept of asked for): g01 red panda, no box 12/12; g02 raccoon, no box 6/6; g03 bear 6/6; g04 panda 6/6; g05 skunk, no box 6/6; g06 raccoon, no box 6/6; g07 cattle, no box 6/6; g08 bear 6/6; g09 panda 6/6; g10 bear 8/8; g11 panda 8/8; g12 red panda, no box 5/5; g13 skunk, no box 5/5; g14 raccoon, no box 4/4; g15 raccoon/skunk, no box 14/14; g16 bear 8/8; g17 panda 8/8; g18 bear 5/5; g19 panda 5/5; g20 skunk, no box 5/5; g21 raccoon, no box 5/5; g22 teddy bear, no box 5/5; g23 red panda, no box 5/5.

D_test: AP 57.8 (56.3 to 59.7), false alarms 21.0% (18.9 to 24.8). Against the control: false alarms -11.3 (-15.0 to -5.9), fewer on 3 of 3 data seeds; AP +1.7. **Success** by the rule. Against the control's mean: false alarms -9.9 (-14.5 to -4.6), AP +2.3; the rule with a minimum effect is **met**.

### w7 (kinds named, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 12 | 56.6 | 16.3% | 57.1 | 18.0% | start0 | no | 0 |
| 2 | t02 | 37 | 56.8 | 15.4% | 55.2 | 16.0% | t01 | yes | 1 |
| 3 | t03 | 67 | 57.2 | 15.4% | 58.0 | 14.5% | t02 | no | 0 |
| 4 | t04 | 95 | 59.2 | 18.3% | 54.3 | 20.0% | t03 | yes | 1 |
| 5 | t05 (submitted) | 125 | 55.5 | 13.5% | 56.2 | 12.0% | t03 | yes | 2 |

The stop rule ended the run after round 5. Submitted t05: 125 generated images, 72 with a box and 53 with none. The run generated 125 images in all.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 5 rounds. Submitted t05: round 5: the fewest D_val false alarms (12.0%) among the rounds within 1 AP of start0 on D_val (AP 56.2). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 7 for 5 rounds (2 sent back by the plan check). The run took 2.8 h.

Image sets (kept of asked for): g01 red panda/raccoon/skunk, no box 3/3; g02 dog/teddy bear/civet, no box 3/3; g03 bear 3/3; g04 panda 3/3; g05 raccoon, no box 5/5; g06 red panda, no box 5/5; g07 skunk, no box 5/5; g08 bear 5/5; g09 panda 5/5; g10 bear 10/10; g11 panda 10/10; g12 raccoon/skunk/lemur/teddy bear/red panda/dog/cat/cattle/squirrel/monkey, no box 10/10; g13 bear 8/8; g14 panda 8/8; g15 raccoon, no box 4/4; g16 skunk, no box 4/4; g17 red panda, no box 4/4; g18 teddy bear/red panda/skunk, no box 10/10; g19 bear 10/10; g20 panda 10/10.

D_test: AP 55.2 (52.8 to 56.9), false alarms 21.3% (18.6 to 24.5). Against the control: false alarms -11.0 (-15.9 to -7.4), fewer on 3 of 3 data seeds; AP -0.9. **Success** by the rule. Against the control's mean: false alarms -9.6 (-15.3 to -5.1), AP -0.3; the rule with a minimum effect is **met**.

### w8 (kinds named, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 57.4 | 14.4% | 53.5 | 15.0% | start0 | no | 0 |
| 2 | t02 | 60 | 55.6 | 7.7% | 56.7 | 15.5% | t01 | no | 0 |
| 3 | t03 | 90 | 60.0 | 19.2% | 55.9 | 13.5% | t01 | no | 0 |
| 4 | t04 (submitted) | 120 | 56.9 | 14.4% | 55.8 | 11.5% | t03 | yes | 1 |
| 5 | t05 | 150 | 58.7 | 16.3% | 54.5 | 11.5% | t04 | yes | 2 |

The stop rule ended the run after round 5. Submitted t04: 120 generated images, 65 with a box and 55 with none. The run generated 150 images in all.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 5 rounds. Submitted t04: round 4: the fewest D_val false alarms (11.5%) among the rounds within 1 AP of start0 on D_val (AP 55.8). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers on file: 10 for 5 rounds. More were given: the later start's answers replaced the earlier start's of the same number, and the plan is the answer written last. The run took 3.2 h in 2 starts: it was started again in round 2.

Image sets (kept of asked for): g01 red panda/raccoon/skunk, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 skunk, no box 10/10; g05 raccoon, no box 5/5; g06 bear 10/10; g07 panda 5/5; g08 red panda/skunk/raccoon/dog/cat/wolf/fox/coyote/otter/beaver, no box 10/10; g09 bear 10/10; g10 panda 10/10; g11 skunk, no box 5/5; g12 red panda, no box 5/5; g13 raccoon, no box 5/5; g14 lemur, no box 5/5; g15 bear 5/5; g16 panda 5/5; g17 bear 15/15; g18 red panda, no box 10/10; g19 panda 5/5.

D_test: AP 56.4 (55.1 to 57.3), false alarms 22.6% (20.1 to 25.7). Against the control: false alarms -9.7 (-14.5 to -5.0), fewer on 3 of 3 data seeds; AP +0.4. **Success** by the rule. Against the control's mean: false alarms -8.4 (-13.9 to -3.7), AP +0.9; the rule with a minimum effect is **met**.

### w9 (kinds named, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 58.3 | 18.3% | 54.0 | 14.5% | start0 | no | 0 |
| 2 | t02 | 60 | 56.5 | 18.3% | 56.4 | 13.0% | t01 | no | 0 |
| 3 | t03 | 90 | 59.8 | 13.5% | 58.3 | 14.0% | t02 | no | 0 |
| 4 | t04 (submitted) | 120 | 59.5 | 13.5% | 56.0 | 11.5% | t02 | yes | 1 |
| 5 | t05 | 149 | 62.4 | 15.4% | 57.9 | 14.5% | t04 | no | 0 |

The run went to the limit of 5 rounds. Submitted t04: 120 generated images, 80 with a box and 40 with none. The run generated 150 images in all.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 5 rounds. Submitted t04: round 4: the fewest D_val false alarms (11.5%) among the rounds within 1 AP of start0 on D_val (AP 56.0). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 7 for 5 rounds (2 sent back by the plan check). The run took 3.1 h.

Image sets (kept of asked for): g01 red panda/raccoon/skunk, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 red panda/skunk/raccoon/teddy bear/lemur, no box 10/10; g05 bear 10/10; g06 panda 10/10; g07 skunk/raccoon/cat/dog/cow/red panda/teddy bear/monkey, no box 10/10; g08 bear 10/10; g09 panda 10/10; g10 red panda/skunk/raccoon, no box 10/10; g11 panda 10/10; g12 bear 10/10; g13 bear 10/10; g14 panda 10/10; g15 red panda, no box 9/10.

D_test: AP 58.5 (57.1 to 59.3), false alarms 21.8% (20.1 to 24.5). Against the control: false alarms -10.5 (-13.6 to -6.2), fewer on 3 of 3 data seeds; AP +2.4. **Success** by the rule. Against the control's mean: false alarms -9.1 (-13.0 to -4.9), AP +3.0; the rule with a minimum effect is **met**.

### o1 (open loop)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms |
|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% |
| 1 | t01 (submitted) | 150 | 56.2 | 24.0% | 55.9 | 22.5% |

The open loop has one round. Submitted t01: 150 generated images, 100 with a box and 50 with none. The run generated 150 images in all.

The workflow's note: "Open loop: a fixed loop of one round; Qwen3.5-9B planned every image set at once, before any model's results. Submitted t01: round 1: the fewest D_val false alarms (22.5%) among the rounds within 1 AP of start0 on D_val (AP 55.9)."

Planner answers: 2 for 1 round (1 sent back by the plan check). The run took 1.4 h.

Image sets (kept of asked for): g01 bear 50/50; g02 panda 50/50; g03 dog, no box 30/30; g04 rock, no box 20/20.

D_test: AP 54.6 (51.9 to 57.5), false alarms 28.6% (22.4 to 34.8). Against the control: false alarms -3.7 (-9.4 to +0.3), fewer on 2 of 3 data seeds; AP -1.4. **No success** by the rule: AP. Against the control's mean: false alarms -2.4 (-7.2 to +0.9), AP -0.8; the rule with a minimum effect is **not met: false alarms**.

### o2 (open loop)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms |
|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% |
| 1 | t01 (submitted) | 150 | 58.7 | 22.1% | 52.2 | 18.0% |

The open loop has one round. Submitted t01: 150 generated images, 100 with a box and 50 with none. The run generated 150 images in all.

The workflow's note: "Open loop: a fixed loop of one round; Qwen3.5-9B planned every image set at once, before any model's results. Submitted t01: round 1: the fewest D_val false alarms (18.0%) among the rounds within 1 AP of start0 on D_val (AP 52.2)."

Planner answers: 1 for 1 round (0 sent back by the plan check). The run took 1.2 h.

Image sets (kept of asked for): g01 bear 50/50; g02 panda 50/50; g03 wolf, no box 50/50.

D_test: AP 51.2 (47.8 to 55.3), false alarms 29.9% (28.9 to 31.3). Against the control: false alarms -2.5 (-5.6 to +0.6), fewer on 2 of 3 data seeds; AP -4.9. **No success** by the rule: AP. Against the control's mean: false alarms -1.1 (-5.0 to +1.9), AP -4.3; the rule with a minimum effect is **not met: false alarms and AP**.

### o3 (open loop)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms |
|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% |
| 1 | t01 | 148 | 60.1 | 19.2% | 51.2 | 16.5% |

The open loop has one round. Submitted start0: 0 generated images, 0 with a box and 0 with none. The run generated 150 images in all.

The workflow's note: "Open loop: a fixed loop of one round; Qwen3.5-9B planned every image set at once, before any model's results. Submitted start0: no round within 1 AP of start0 on D_val."

Planner answers: 1 for 1 round (0 sent back by the plan check). The run took 1.4 h.

Image sets (kept of asked for): g01 bear 50/50; g02 panda 50/50; g03 dog/cat/bird/eagle/heron/owl/duck/goose/swan/crow/sparrow/pigeon/rabbit/fox/wolf/deer/horse/cow/pig/sheep/goat/chicken/turkey/seal/dolphin/whale/shark/turtle/frog/snake/lizard/cobra/crocodile/alligator/bat/mouse/rat/squirrel/beaver/otter/penguin/lemur/gorilla/chimpanzee/orangutan/kangaroo/platypus/camel/llama/alpaca/reindeer/mule/donkey/zebra/hippo/giraffe, no box 48/50.

D_test: AP 52.2 (51.2 to 54.1), false alarms 30.9% (25.4 to 34.2). Against the control: false alarms -1.5 (-6.5 to +3.5), fewer on 2 of 3 data seeds; AP -3.8. **No success** by the rule: AP. Against the control's mean: false alarms -0.1 (-4.2 to +4.8), AP -3.2; the rule with a minimum effect is **not met: false alarms and AP**.

### b1 (blind, stop rule v1)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | stop rule |
|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | |
| 1 | t01 | 30 | 58.4 | 17.3% | 54.8 | 18.5% | start0 | not met |
| 2 | t02 (submitted) | 56 | 61.0 | 16.3% | 54.3 | 12.5% | t01 | not met |
| 3 | t03 | 86 | 59.4 | 9.6% | 54.1 | 13.0% | t02 | met |

The stop rule ended the run after round 3. Submitted t02: 56 generated images, 46 with a box and 10 with none. The run generated 90 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 3 rounds. Submitted t02: round 2: the fewest D_val false alarms (12.5%) among the rounds within 1 AP of start0 on D_val (AP 54.3)."

Planner answers: 4 for 3 rounds (1 sent back by the plan check). The run took 1.8 h in 2 starts: it was started again in round 1.

Round 1 was started once before: 3 answers, all sent back by the plan check, and no plan. They are kept in `workflow/r1/attempt1/` with a note, and are not in the count above.

Image sets (kept of asked for): g01 red panda/raccoon/civet cat/ring-tailed lemur/skunk/wolf/sloth/otter/teddy bear/coati, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 panda 6/6; g05 bear 4/6; g06 panda 6/6; g07 bear 4/6; g08 panda 6/6; g09 red panda, no box 5/5; g10 skunk, no box 5/5; g11 raccoon, no box 5/5; g12 lemur, no box 5/5; g13 bear 5/5; g14 panda 5/5.

D_test: AP 57.1 (55.2 to 58.8), false alarms 26.6% (24.5 to 30.1). Against the control: false alarms -5.7 (-10.0 to -0.6), fewer on 3 of 3 data seeds; AP +1.1. **Success** by the rule. Against the control's mean: false alarms -4.3 (-9.4 to +0.7), AP +1.7; the rule with a minimum effect is **met**.

### b2 (blind, stop rule v1)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | stop rule |
|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | |
| 1 | t01 | 30 | 60.8 | 18.3% | 56.8 | 15.0% | start0 | not met |
| 2 | t02 (submitted) | 60 | 58.0 | 16.3% | 58.5 | 13.0% | t01 | not met |
| 3 | t03 | 90 | 54.8 | 17.3% | 57.1 | 17.0% | t02 | met |

The stop rule ended the run after round 3. Submitted t02: 60 generated images, 34 with a box and 26 with none. The run generated 90 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 3 rounds. Submitted t02: round 2: the fewest D_val false alarms (13.0%) among the rounds within 1 AP of start0 on D_val (AP 58.5)."

Planner answers: 4 for 3 rounds (1 sent back by the plan check). The run took 1.8 h.

Image sets (kept of asked for): g01 red panda/raccoon/lemur/skunk/wolf/civet cat/teddy bear, no box 16/16; g02 bear 10/10; g03 panda 4/4; g04 red panda, no box 10/10; g05 bear 10/10; g06 panda 10/10; g07 skunk, no box 10/10; g08 red panda, no box 10/10; g09 raccoon, no box 5/5; g10 lemur, no box 5/5.

D_test: AP 55.6 (54.4 to 57.4), false alarms 22.9% (18.6 to 27.1). Against the control: false alarms -9.4 (-15.9 to -4.7), fewer on 3 of 3 data seeds; AP -0.5. **Success** by the rule. Against the control's mean: false alarms -8.1 (-15.3 to -2.5), AP +0.1; the rule with a minimum effect is **met**.

### b3 (blind, stop rule v1)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | stop rule |
|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | |
| 1 | t01 (submitted) | 30 | 54.9 | 26.0% | 52.6 | 21.0% | start0 | met |

The stop rule ended the run after round 1. Submitted t01: 30 generated images, 30 with a box and 0 with none. The run generated 30 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 1 rounds. Submitted t01: round 1: the fewest D_val false alarms (21.0%) among the rounds within 1 AP of start0 on D_val (AP 52.6)."

Planner answers: 1 for 1 round (0 sent back by the plan check). The run took 0.6 h.

Image sets (kept of asked for): g01 panda 10/10; g02 bear 10/10; g03 bear 10/10.

D_test: AP 53.3 (51.1 to 54.5), false alarms 35.0% (31.0 to 38.3). Against the control: false alarms +2.7 (-0.9 to +7.7), fewer on 1 of 3 data seeds; AP -2.8. **No success** by the rule: false alarms and AP. Against the control's mean: false alarms +4.0 (+1.4 to +8.9), AP -2.2; the rule with a minimum effect is **not met: false alarms and AP**.

### b4 (blind, stop rule v1)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | stop rule |
|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | |
| 1 | t01 | 29 | 55.6 | 18.3% | 56.2 | 15.0% | start0 | not met |
| 2 | t02 (submitted) | 59 | 57.3 | 11.5% | 54.2 | 14.0% | t01 | met |

The stop rule ended the run after round 2. Submitted t02: 59 generated images, 29 with a box and 30 with none. The run generated 60 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 2 rounds. Submitted t02: round 2: the fewest D_val false alarms (14.0%) among the rounds within 1 AP of start0 on D_val (AP 54.2)."

Planner answers: 3 for 2 rounds (1 sent back by the plan check). The run took 1.3 h.

Image sets (kept of asked for): g01 bear 9/10; g02 panda 10/10; g03 red panda/lemur/skunk/raccoon/wolf/civet cat/wolverine/black and white lemur/ring-tailed lemur/teddy bear, no box 10/10; g04 red panda, no box 10/10; g05 skunk, no box 5/5; g06 ring-tailed lemur/black and white lemur, no box 5/5; g07 bear 5/5; g08 panda 5/5.

D_test: AP 55.4 (53.4 to 58.1), false alarms 20.6% (15.6 to 26.5). Against the control: false alarms -11.7 (-18.9 to -4.1), fewer on 3 of 3 data seeds; AP -0.7. **Success** by the rule. Against the control's mean: false alarms -10.3 (-18.3 to -2.9), AP -0.1; the rule with a minimum effect is **met**.

### b5 (blind, stop rule v1)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | stop rule |
|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | |
| 1 | t01 (submitted) | 16 | 57.4 | 26.0% | 53.3 | 21.5% | start0 | met |

The stop rule ended the run after round 1. Submitted t01: 16 generated images, 16 with a box and 0 with none. The run generated 20 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 1 rounds. Submitted t01: round 1: the fewest D_val false alarms (21.5%) among the rounds within 1 AP of start0 on D_val (AP 53.3)."

Planner answers: 1 for 1 round (0 sent back by the plan check). The run took 0.5 h.

Image sets (kept of asked for): g01 bear 6/10; g02 panda 10/10.

D_test: AP 54.9 (53.2 to 56.9), false alarms 30.1% (26.3 to 33.3). Against the control: false alarms -2.3 (-5.6 to +2.7), fewer on 2 of 3 data seeds; AP -1.1. **No success** by the rule: AP. Against the control's mean: false alarms -0.9 (-3.3 to +3.9), AP -0.5; the rule with a minimum effect is **not met: false alarms**.

### b6 (blind, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 22 | 56.7 | 21.2% | 57.8 | 17.5% | start0 | no | 0 |
| 2 | t02 | 52 | 55.3 | 18.3% | 54.6 | 13.5% | t01 | no | 0 |
| 3 | t03 (submitted) | 82 | 59.3 | 9.6% | 57.3 | 13.0% | t02 | no | 0 |
| 4 | t04 | 112 | 57.4 | 12.5% | 57.3 | 14.0% | t03 | yes | 1 |
| 5 | t05 | 139 | 60.3 | 15.4% | 55.0 | 13.5% | t03 | yes | 2 |

The stop rule ended the run after round 5. Submitted t03: 82 generated images, 39 with a box and 43 with none. The run generated 139 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 5 rounds. Submitted t03: round 3: the fewest D_val false alarms (13.0%) among the rounds within 1 AP of start0 on D_val (AP 57.3). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 9 for 5 rounds (4 sent back by the plan check). The run took 3.2 h.

Image sets (kept of asked for): g01 raccoon, no box 2/2; g02 wolf, no box 2/2; g03 skunk, no box 2/2; g04 lemur, no box 2/2; g05 civet cat, no box 2/2; g06 wolverine, no box 2/2; g07 tasmanian devil, no box 2/2; g08 teddy bear, no box 2/2; g09 panda 2/2; g10 bear 2/2; g11 red panda, no box 2/2; g12 red panda, no box 10/10; g13 bear 10/10; g14 panda 10/10; g15 red panda, no box 10/10; g16 skunk, no box 5/5; g17 bear 10/10; g18 panda 5/5; g19 wolverine, no box 5/5; g20 tasmanian devil, no box 5/5; g21 raccoon, no box 5/5; g22 civet cat, no box 5/5; g23 teddy bear, no box 5/5; g24 black and white ruffed lemur, no box 5/5; g25 bear 3/3; g26 bear 3/3; g27 panda 3/3; g28 panda 3/3; g29 red panda, no box 3/3; g30 teddy bear, no box 3/3; g31 wolverine, no box 3/3; g32 raccoon, no box 3/3; g33 skunk, no box 3/3.

D_test: AP 56.6 (55.1 to 57.4), false alarms 22.7% (22.1 to 23.3). Against the control: false alarms -9.6 (-11.2 to -8.0), fewer on 3 of 3 data seeds; AP +0.6. **Success** by the rule. Against the control's mean: false alarms -8.3 (-10.6 to -6.7), AP +1.2; the rule with a minimum effect is **met**.

### b7 (blind, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 (submitted) | 21 | 56.4 | 17.3% | 56.0 | 14.5% | start0 | no | 0 |
| 2 | t02 | 46 | 57.1 | 24.0% | 55.0 | 19.0% | t01 | yes | 1 |
| 3 | t03 | 76 | 56.0 | 21.2% | 56.8 | 15.5% | t01 | yes | 2 |

The stop rule ended the run after round 3. Submitted t01: 21 generated images, 8 with a box and 13 with none. The run generated 76 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 3 rounds. Submitted t01: round 1: the fewest D_val false alarms (14.5%) among the rounds within 1 AP of start0 on D_val (AP 56.0). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 5 for 3 rounds (2 sent back by the plan check). The run took 1.9 h.

Image sets (kept of asked for): g01 red panda, no box 8/8; g02 lemur, no box 5/5; g03 bear 4/4; g04 panda 4/4; g05 bear 4/4; g06 bear 3/3; g07 bear 3/3; g08 bear 3/3; g09 bear 3/3; g10 panda 3/3; g11 panda 3/3; g12 panda 3/3; g13 red panda, no box 5/5; g14 skunk, no box 5/5; g15 lemur, no box 5/5; g16 raccoon, no box 5/5; g17 bear 5/5; g18 panda 5/5.

D_test: AP 55.7 (54.2 to 58.6), false alarms 24.4% (23.3 to 26.3). Against the control: false alarms -8.0 (-11.2 to -4.4), fewer on 3 of 3 data seeds; AP -0.4. **Success** by the rule. Against the control's mean: false alarms -6.6 (-10.6 to -3.1), AP +0.2; the rule with a minimum effect is **met**.

### b8 (blind, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 55.5 | 14.4% | 52.9 | 15.5% | start0 | no | 0 |
| 2 | t02 (submitted) | 60 | 54.2 | 13.5% | 55.3 | 12.5% | t01 | no | 0 |
| 3 | t03 | 90 | 54.3 | 18.3% | 54.9 | 12.5% | t02 | yes | 1 |
| 4 | t04 | 120 | 56.5 | 11.5% | 56.8 | 16.0% | t02 | no | 0 |
| 5 | t05 | 149 | 56.5 | 19.2% | 53.6 | 15.0% | t02 | yes | 1 |

The run went to the limit of 5 rounds. Submitted t02: 60 generated images, 40 with a box and 20 with none. The run generated 150 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 5 rounds. Submitted t02: round 2: the fewest D_val false alarms (12.5%) among the rounds within 1 AP of start0 on D_val (AP 55.3). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers on file: 8 for 5 rounds. More were given: the later start's answers replaced the earlier start's of the same number, and the plan is the answer written last. The run took 3.2 h in 2 starts: it was started again in round 1.

Image sets (kept of asked for): g01 red panda, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 red panda, no box 5/5; g05 skunk, no box 5/5; g06 bear 10/10; g07 panda 10/10; g08 bear 10/10; g09 panda 10/10; g10 red panda, no box 10/10; g11 bear 5/5; g12 panda 5/5; g13 skunk, no box 5/5; g14 red panda, no box 5/5; g15 civet, no box 1/1; g16 raccoon, no box 1/1; g17 wolverine, no box 1/1; g18 stuffed animals, no box 1/1; g19 human hand, no box 1/1; g20 tree trunk, no box 1/1; g21 teddy bear, no box 1/1; g22 ring-tailed lemur, no box 1/1; g23 tasmanian devil, no box 1/1; g24 metal bars, no box 1/1; g25 red panda/skunk/wolverine/civet cat/raccoon/black dog/yak/ruffed lemur, no box 9/10; g26 bear 10/10; g27 panda 10/10.

D_test: AP 55.3 (54.6 to 56.0), false alarms 20.2% (15.9 to 24.5). Against the control: false alarms -12.2 (-15.9 to -6.2), fewer on 3 of 3 data seeds; AP -0.7. **Success** by the rule. Against the control's mean: false alarms -10.8 (-13.9 to -4.9), AP -0.1; the rule with a minimum effect is **met**.

### b9 (blind, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 20 | 55.6 | 26.0% | 52.4 | 20.0% | start0 | yes | 1 |
| 2 | t02 | 47 | 56.3 | 16.3% | 55.0 | 19.5% | t01 | no | 0 |
| 3 | t03 | 77 | 58.0 | 18.3% | 55.9 | 21.0% | t02 | yes | 1 |
| 4 | t04 (submitted) | 105 | 56.7 | 16.3% | 57.4 | 13.5% | t02 | no | 0 |
| 5 | t05 | 130 | 61.8 | 16.3% | 55.6 | 17.0% | t04 | yes | 1 |

The run went to the limit of 5 rounds. Submitted t04: 105 generated images, 67 with a box and 38 with none. The run generated 131 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 5 rounds. Submitted t04: round 4: the fewest D_val false alarms (13.5%) among the rounds within 1 AP of start0 on D_val (AP 57.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 5 for 5 rounds (0 sent back by the plan check). The run took 2.9 h.

Image sets (kept of asked for): g01 bear 10/10; g02 panda 10/10; g03 red panda, no box 8/8; g04 skunk, no box 4/4; g05 raccoon, no box 4/4; g06 bear 3/4; g07 bear 4/4; g08 panda 4/4; g09 red panda/skunk/lemur/teddy bear/yak/fox, no box 10/10; g10 bear 10/10; g11 panda 10/10; g12 panda 8/8; g13 bear 8/8; g14 red panda, no box 4/4; g15 skunk, no box 4/4; g16 ring-tailed lemur/black and white ruffed lemur/blue-eyed black lemur/vervet monkey/collared lemur, no box 4/4; g17 bear 5/5; g18 panda 5/5; g19 skunk, no box 5/5; g20 lemur, no box 5/5; g21 cow, no box 5/5.

D_test: AP 57.8 (56.6 to 58.6), false alarms 26.4% (23.6 to 30.4). Against the control: false alarms -6.0 (-9.4 to -0.3), fewer on 3 of 3 data seeds; AP +1.7. **Success** by the rule. Against the control's mean: false alarms -4.6 (-8.8 to +1.0), AP +2.3; the rule with a minimum effect is **met**.

### b10 (blind, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 30 | 52.9 | 16.3% | 52.9 | 15.0% | start0 | no | 0 |
| 2 | t02 | 51 | 56.2 | 21.2% | 53.2 | 17.5% | t01 | yes | 1 |
| 3 | t03 | 81 | 55.6 | 23.1% | 55.0 | 17.0% | t01 | no | 0 |
| 4 | t04 | 111 | 59.4 | 21.2% | 54.8 | 15.5% | t01 | no | 0 |
| 5 | t05 (submitted) | 137 | 58.1 | 18.3% | 53.4 | 14.0% | t01 | yes | 1 |

The run went to the limit of 5 rounds. Submitted t05: 137 generated images, 71 with a box and 66 with none. The run generated 148 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 5 rounds. Submitted t05: round 5: the fewest D_val false alarms (14.0%) among the rounds within 1 AP of start0 on D_val (AP 53.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 6 for 5 rounds (1 sent back by the plan check). The run took 3.2 h.

Image sets (kept of asked for): g01 red panda/ring-tailed lemur/raccoon/skunk/wolf/wolverine/black and white lemur/teddy bear, no box 10/10; g02 bear 10/10; g03 panda 10/10; g04 bear 4/10; g05 bear 10/10; g06 panda 7/10; g07 bear 10/10; g08 panda 10/10; g09 raccoon/red panda/civet cat/wolverine/ring-tailed lemur/cat/stuffed animals/striped skunk/black and white ruffed lemur/tiger, no box 10/10; g10 red panda, no box 10/10; g11 raccoon, no box 10/10; g12 bear 5/5; g13 panda 5/5; g14 red panda, no box 10/10; g15 raccoon, no box 3/3; g16 ring-tailed lemur, no box 3/3; g17 civet cat, no box 1/2; g18 tasmanian devil, no box 1/1; g19 wolverine, no box 0/1; g20 teddy bear, no box 1/1; g21 two dogs, no box 1/1; g22 sheep, no box 1/1; g23 cat, no box 1/1; g24 donkey, no box 1/1; g25 water buffalo, no box 1/1; g26 black and white ruffed lemur, no box 1/1; g27 stuffed animals, no box 1/1.

D_test: AP 56.7 (55.8 to 58.1), false alarms 24.9% (22.4 to 28.6). Against the control: false alarms -7.5 (-9.4 to -5.9), fewer on 3 of 3 data seeds; AP +0.6. **Success** by the rule. Against the control's mean: false alarms -6.1 (-7.2 to -5.3), AP +1.2; the rule with a minimum effect is **met**.

### b11 (blind by the server, check v3, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 (submitted) | 25 | 59.3 | 19.2% | 55.4 | 15.5% | start0 | no | 0 |
| 2 | t02 | 50 | 56.9 | 14.4% | 54.5 | 16.5% | t01 | yes | 1 |
| 3 | t03 | 80 | 60.8 | 20.2% | 56.8 | 16.0% | t01 | yes | 2 |

The stop rule ended the run after round 3. Submitted t01: 25 generated images, 10 with a box and 15 with none. The run generated 81 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 3 rounds. Submitted t01: round 1: the fewest D_val false alarms (15.5%) among the rounds within 1 AP of start0 on D_val (AP 55.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 4 for 3 rounds (1 sent back by the plan check). The run took 1.8 h.

Image sets (kept of asked for): g01 bear 5/5; g02 panda 5/5; g03 red panda, no box 5/5; g04 raccoon, no box 2/2; g05 wolverine, no box 2/2; g06 wolf, no box 2/2; g07 skunk, no box 2/2; g08 lemur, no box 2/2; g09 red panda, no box 5/5; g10 skunk, no box 5/5; g11 lemur, no box 5/5; g12 raccoon, no box 5/5; g13 tasmanian devil, no box 2/2; g14 civet cat, no box 1/2; g15 stuffed animals/teddy bear, no box 2/2; g16 red panda, no box 5/5; g17 civet cat, no box 3/3; g18 tasmanian devil, no box 3/3; g19 wolverine, no box 3/3; g20 donkey, no box 3/3; g21 black and white cat, no box 3/3; g22 bear 5/5; g23 panda 5/5.

D_test: AP 56.0 (54.3 to 57.9), false alarms 19.5% (19.2 to 19.8). Against the control: false alarms -12.9 (-15.3 to -10.9), fewer on 3 of 3 data seeds; AP -0.1. **Success** by the rule. Against the control's mean: false alarms -11.5 (-14.7 to -9.6), AP +0.5; the rule with a minimum effect is **met**.

### b12 (blind by the server, check v3, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 25 | 58.3 | 14.4% | 53.6 | 14.5% | start0 | no | 0 |
| 2 | t02 | 55 | 54.5 | 16.3% | 55.6 | 11.5% | t01 | no | 0 |
| 3 | t03 | 85 | 56.3 | 17.3% | 55.2 | 14.0% | t02 | yes | 1 |
| 4 | t04 (submitted) | 114 | 58.0 | 20.2% | 55.4 | 11.0% | t02 | yes | 2 |

The stop rule ended the run after round 4. Submitted t04: 114 generated images, 38 with a box and 76 with none. The run generated 115 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 4 rounds. Submitted t04: round 4: the fewest D_val false alarms (11.0%) among the rounds within 1 AP of start0 on D_val (AP 55.4). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 6 for 4 rounds (2 sent back by the plan check). The run took 2.5 h.

Image sets (kept of asked for): g01 red panda, no box 5/5; g02 skunk, no box 2/2; g03 lemur, no box 2/2; g04 otter, no box 2/2; g05 wolf, no box 2/2; g06 wolverine, no box 2/2; g07 raccoon, no box 2/2; g08 sloth, no box 2/2; g09 bear 2/2; g10 bear 2/2; g11 panda 2/2; g12 skunk, no box 6/6; g13 red panda, no box 6/6; g14 lemur, no box 6/6; g15 bear 6/6; g16 panda 6/6; g17 red panda, no box 10/10; g18 bear 10/10; g19 panda 10/10; g20 civet cat, no box 4/5; g21 donkey, no box 5/5; g22 tasmanian devil, no box 5/5; g23 raccoon, no box 5/5; g24 wolverine, no box 5/5; g25 red panda, no box 5/5.

D_test: AP 57.5 (56.9 to 58.5), false alarms 23.2% (20.9 to 25.1). Against the control: false alarms -9.1 (-13.6 to -5.6), fewer on 3 of 3 data seeds; AP +1.5. **Success** by the rule. Against the control's mean: false alarms -7.8 (-13.0 to -4.3), AP +2.0; the rule with a minimum effect is **met**.

### b13 (blind by the server, check v3, stop rule v2)

| round | model | generated images in the training | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | compared with | weak round | weak rounds in a row |
|---|---|---|---|---|---|---|---|---|---|
| 0 | start0 | 0 | 53.6 | 25.0% | 52.3 | 22.5% | | | |
| 1 | t01 | 26 | 56.4 | 12.5% | 55.8 | 14.5% | start0 | no | 0 |
| 2 | t02 | 53 | 58.3 | 14.4% | 52.8 | 19.0% | t01 | yes | 1 |
| 3 | t03 (submitted) | 77 | 58.1 | 10.6% | 55.0 | 10.5% | t01 | no | 0 |
| 4 | t04 | 107 | 57.7 | 13.5% | 54.2 | 14.5% | t03 | yes | 1 |
| 5 | t05 | 137 | 59.2 | 11.5% | 54.2 | 11.0% | t03 | yes | 2 |

The stop rule ended the run after round 5. Submitted t03: 77 generated images, 15 with a box and 62 with none. The run generated 140 images in all.

The workflow's note: "Blind workflow mode: a fixed loop; no tool said what is in the photos behind the false alarms. Qwen3.5-9B named what each of them shows, then wrote each round's image sets. 5 rounds. Submitted t03: round 3: the fewest D_val false alarms (10.5%) among the rounds within 1 AP of start0 on D_val (AP 55.0). Stop rule v2: the run ends after two weak rounds in a row, each compared with the best D_val model so far."

Planner answers: 10 for 5 rounds (5 sent back by the plan check). The run took 3.5 h.

Image sets (kept of asked for): g01 panda 5/5; g02 bear 5/5; g03 red panda, no box 2/2; g04 raccoon, no box 2/2; g05 wolf, no box 2/2; g06 skunk, no box 2/2; g07 lemur, no box 2/2; g08 civet cat, no box 2/2; g09 wolverine, no box 2/2; g10 teddy bear, no box 2/2; g11 panda 1/4; g12 bear 4/4; g13 red panda, no box 4/4; g14 stuffed animals, no box 2/2; g15 soccer ball, no box 2/2; g16 black and white lemur, no box 2/2; g17 civet cat, no box 2/2; g18 raccoon, no box 2/2; g19 skunk, no box 2/2; g20 ring-tailed lemur, no box 2/2; g21 metal cage, no box 2/2; g22 tasmanian devil, no box 2/2; g23 red panda, no box 3/3; g24 raccoon, no box 3/3; g25 skunk, no box 3/3; g26 ring-tailed lemur, no box 3/3; g27 orange tabby cat, no box 3/3; g28 wolverine, no box 3/3; g29 tasmanian devil, no box 3/3; g30 teddy bear, no box 3/3; g31 skunk/red panda/raccoon/ring-tailed lemur/tasmanian devil/donkey/dogs/black and white ruffed lemur, no box 15/15; g32 bear 10/10; g33 panda 5/5; g34 red panda, no box 10/10; g35 skunk, no box 10/10; g36 civet cat, no box 5/5; g37 wolverine, no box 5/5.

D_test: AP 55.7 (53.6 to 57.2), false alarms 18.7% (15.0 to 23.0). Against the control: false alarms -13.7 (-16.8 to -7.7), fewer on 3 of 3 data seeds; AP -0.4. **Success** by the rule. Against the control's mean: false alarms -12.3 (-15.9 to -6.4), AP +0.2; the rule with a minimum effect is **met**.

