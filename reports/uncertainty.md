# Uncertainty next to the verdicts

Experiment B's verdicts come from the success rule, fixed before the runs: on D_test, against the control, fewer false alarms at confidence 0.25 on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower ([improve.md](improve.md), [rounds.md](rounds.md), [blind.md](blind.md)). This report changes neither the rule nor a verdict. It adds how uncertain the two differences behind each verdict are, as far as the stored results allow. Written by [uncertainty_report.py](../scripts/uncertainty_report.py) from stored results only; nothing in it is drawn at random.

## What the stored results allow

- **Stored** for every model and data seed: its AP on D_test, and how many of D_test's 339 photos without a bear or panda got a detection at 0.25.
- **Not stored** in [evidence/](../evidence/README.md): which photos those were. So this report has no paired bootstrap over D_test's photos, which would draw the photos again and score a run and the control on the same draw. That needs each model's detections per photo. evidence/ leaves predictions out; they are kept on the machine that ran the experiments (`runs/`, not in git). AP has no interval over photos here for the same reason.
- **Over the data seeds.** The run's result minus the control's on each of the three data seeds, then the mean of the three differences +/- 4.303 x their standard deviation / sqrt(3): Student's t with 2 degrees of freedom. It covers the draw of real training photos and one training on each. It does not cover another sample of test photos, and with three values it is wide. A run's images were chosen on data seed 0 and trained again on all three: on seed 0 at training seed 1, a model the run did not pick, against the control at that training seed (a1 and a2 at seed 0, their submitted models being of seed 1). The interval takes the three as exchangeable.
- **From the photo counts.** On one data seed, the run's and the control's numbers of photos with a detection, each out of 339, taken as two independent binomial samples: the difference has the standard error sqrt(p1 (1 - p1) / n + p2 (1 - p2) / n). The interval is the mean difference +/- 1.96 x the mean of the three data seeds' standard errors. The three seeds' models are scored on the same photos, so their errors are not independent; the mean of the three standard errors is the mean difference's error if they move together, the largest it can be. The run's and the control's samples are not independent either: they are the same photos. If the two tend to fire on the same photos, as detectors trained on mostly the same data may, a paired interval is narrower than this one. The counts cannot show whether they do. For two models with the control's rate this standard error is 3.6 points, so a difference has to be about 7.0 points for the interval to leave out zero.
- **With a margin of 2.0 points.** The rule's false-alarm clause read more strictly: fewer false alarms than the control by more than 2.0 points, on average and on at least 2 of the 3 data seeds. 2.0 points is the training-seed noise of the false alarms at 0.25: the mean absolute difference between training seeds 0 and 1 on the same data, over 8 pairs of models (largest 4.1), from [matched_recall.md](matched_recall.md#how-much-a-training-seed-alone-moves-each-metric). Two trainings on the same data are that far apart on average, so on one data seed a difference from the control that small could come from the training seed alone.
- **AP above the rule's limit.** The mean AP difference plus 1: at 0 or more the rule's AP clause holds. The same table gives the training-seed noise of AP as 0.6 points (6 pairs, largest 1.6); a run closer to the limit than that is marked.
- **Not covered by any of this:** how much a run's result would change if the same agent ran again. A run is one draw of that. The groups' table below has an interval over each group's runs.

## Every run

Differences are the run minus the control, in points; negative false alarms and positive AP are better. An interval that lies below zero leaves out "no fewer false alarms".

| run | group | false alarms against the control: mean (lowest to highest data seed) | data seeds with fewer | 95% interval over the data seeds | 95% interval from the photo counts | AP against the control | 95% interval over the data seeds | success rule | false-alarm clause with a margin of 2.0 | AP above the rule's limit |
|---|---|---|---|---|---|---|---|---|---|---|
| a1 | Opus 5.5 as the agent | -8.3 (-11.8 to -4.7) | 3 of 3 | -17.1 to +0.5 | -14.9 to -1.6 | +2.41 | +0.7 to +4.1 | met | yes | +3.41 |
| a2 | Opus 5.5 as the agent | -5.6 (-9.4 to -2.7) | 3 of 3 | -14.2 to +3.0 | -12.4 to +1.2 | +3.93 | +0.8 to +7.1 | met | yes | +4.93 |
| c1 | Opus 5.5 as the agent | -10.4 (-13.3 to -6.2) | 3 of 3 | -19.7 to -1.1 | -17.1 to -3.8 | +2.89 | +0.4 to +5.4 | met | yes | +3.89 |
| c2 | Opus 5.5 as the agent | -10.9 (-15.3 to -5.9) | 3 of 3 | -22.7 to +0.9 | -17.5 to -4.3 | -0.41 | -6.6 to +5.8 | met | yes | +0.59 (within the noise) |
| free q1 | Qwen3.5-9B as the agent, image check v1 | -2.8 (-5.6 to +2.4) | 2 of 3 | -13.8 to +8.3 | -9.7 to +4.2 | -1.99 | -5.0 to +1.0 | not met | yes | -0.99 |
| free q2 | Qwen3.5-9B as the agent, image check v1 | -9.0 (-12.7 to -5.0) | 3 of 3 | -18.6 to +0.5 | -15.7 to -2.3 | +1.00 | -2.9 to +4.9 | met | yes | +2.00 |
| rounds q1 | Qwen3.5-9B as the agent, image check v1 | -1.1 (-5.0 to +2.9) | 2 of 3 | -11.0 to +8.8 | -8.1 to +5.9 | -2.12 | -5.3 to +1.0 | not met | no | -1.12 |
| rounds q2 | Qwen3.5-9B as the agent, image check v1 | -4.2 (-8.8 to -1.8) | 3 of 3 | -14.2 to +5.7 | -11.1 to +2.7 | -0.95 | -4.8 to +2.9 | met | yes | +0.05 (within the noise) |
| q3 | Qwen3.5-9B as the agent, image check v2 | -7.9 (-12.4 to -1.5) | 3 of 3 | -22.0 to +6.3 | -14.6 to -1.1 | -2.56 | -8.0 to +2.8 | not met | yes | -1.56 |
| q4 | Qwen3.5-9B as the agent, image check v2 | -10.3 (-14.2 to -5.6) | 3 of 3 | -21.1 to +0.5 | -17.0 to -3.7 | 0.00 | -3.4 to +3.4 | met | yes | +1.00 |
| q5 | Qwen3.5-9B as the agent, image check v2 | -2.9 (-5.9 to +2.7) | 2 of 3 | -15.0 to +9.1 | -9.9 to +4.0 | -2.88 | -10.9 to +5.2 | not met | yes | -1.88 |
| w1 | workflow mode, kinds named, stop rule v1 | -14.1 (-17.7 to -9.4) | 3 of 3 | -24.5 to -3.6 | -20.5 to -7.6 | -0.48 | -3.2 to +2.2 | met | yes | +0.52 (within the noise) |
| w2 | workflow mode, kinds named, stop rule v1 | -12.1 (-14.5 to -8.8) | 3 of 3 | -19.3 to -4.9 | -18.7 to -5.5 | -0.81 | -7.9 to +6.3 | met | yes | +0.19 (within the noise) |
| w3 | workflow mode, kinds named, stop rule v1 | -8.3 (-10.0 to -6.8) | 3 of 3 | -12.3 to -4.2 | -15.0 to -1.5 | -0.48 | -7.0 to +6.0 | met | yes | +0.52 (within the noise) |
| w4 | workflow mode, kinds named, stop rule v1 | -10.8 (-19.5 to -2.9) | 3 of 3 | -31.4 to +9.8 | -17.4 to -4.2 | +0.33 | -4.3 to +4.9 | met | yes | +1.33 |
| w5 | workflow mode, kinds named, stop rule v2 | -14.3 (-17.7 to -9.4) | 3 of 3 | -24.9 to -3.6 | -20.7 to -7.8 | +1.13 | -3.7 to +6.0 | met | yes | +2.13 |
| w6 | workflow mode, kinds named, stop rule v2 | -11.3 (-15.0 to -5.9) | 3 of 3 | -23.2 to +0.6 | -17.9 to -4.7 | +1.74 | -2.9 to +6.4 | met | yes | +2.74 |
| w7 | workflow mode, kinds named, stop rule v2 | -11.0 (-15.9 to -7.4) | 3 of 3 | -22.0 to 0.0 | -17.6 to -4.4 | -0.86 | -5.2 to +3.5 | met | yes | +0.14 (within the noise) |
| w8 | workflow mode, kinds named, stop rule v2 | -9.7 (-14.5 to -5.0) | 3 of 3 | -21.5 to +2.0 | -16.4 to -3.1 | +0.35 | -4.8 to +5.5 | met | yes | +1.35 |
| w9 | workflow mode, kinds named, stop rule v2 | -10.5 (-13.6 to -6.2) | 3 of 3 | -20.1 to -1.0 | -17.2 to -3.9 | +2.42 | -2.9 to +7.7 | met | yes | +3.42 |
| b1 | workflow mode, blind, stop rule v1 | -5.7 (-10.0 to -0.6) | 3 of 3 | -17.6 to +6.1 | -12.5 to +1.1 | +1.09 | -5.4 to +7.6 | met | yes | +2.09 |
| b2 | workflow mode, blind, stop rule v1 | -9.4 (-15.9 to -4.7) | 3 of 3 | -23.9 to +5.0 | -16.1 to -2.8 | -0.48 | -5.4 to +4.4 | met | yes | +0.52 (within the noise) |
| b3 | workflow mode, blind, stop rule v1 | +2.7 (-0.9 to +7.7) | 1 of 3 | -8.4 to +13.7 | -4.4 to +9.8 | -2.78 | -6.3 to +0.8 | not met | no | -1.78 |
| b4 | workflow mode, blind, stop rule v1 | -11.7 (-18.9 to -4.1) | 3 of 3 | -30.0 to +6.6 | -18.3 to -5.1 | -0.65 | -8.1 to +6.8 | met | yes | +0.35 (within the noise) |
| b5 | workflow mode, blind, stop rule v1 | -2.3 (-5.6 to +2.7) | 2 of 3 | -13.1 to +8.5 | -9.2 to +4.7 | -1.12 | -7.4 to +5.2 | not met | yes | -0.12 (within the noise) |
| b6 | workflow mode, blind, stop rule v2 | -9.6 (-11.2 to -8.0) | 3 of 3 | -13.7 to -5.6 | -16.3 to -3.0 | +0.60 | -4.9 to +6.1 | met | yes | +1.60 |
| b7 | workflow mode, blind, stop rule v2 | -8.0 (-11.2 to -4.4) | 3 of 3 | -16.4 to +0.5 | -14.7 to -1.2 | -0.35 | -7.6 to +6.9 | met | yes | +0.65 |
| b8 | workflow mode, blind, stop rule v2 | -12.2 (-15.9 to -6.2) | 3 of 3 | -25.2 to +0.8 | -18.7 to -5.6 | -0.73 | -1.5 to 0.0 | met | yes | +0.27 (within the noise) |
| b9 | workflow mode, blind, stop rule v2 | -6.0 (-9.4 to -0.3) | 3 of 3 | -18.4 to +6.4 | -12.8 to +0.8 | +1.73 | -3.2 to +6.7 | met | yes | +2.73 |
| b10 | workflow mode, blind, stop rule v2 | -7.5 (-9.4 to -5.9) | 3 of 3 | -12.0 to -3.0 | -14.2 to -0.7 | +0.65 | -3.8 to +5.1 | met | yes | +1.65 |
| b11 | workflow mode, blind by the server, check v3, stop rule v2 | -12.9 (-15.3 to -10.9) | 3 of 3 | -18.5 to -7.3 | -19.4 to -6.4 | -0.09 | -6.3 to +6.1 | met | yes | +0.91 |
| b12 | workflow mode, blind by the server, check v3, stop rule v2 | -9.1 (-13.6 to -5.6) | 3 of 3 | -19.2 to +0.9 | -15.8 to -2.4 | +1.46 | -2.2 to +5.2 | met | yes | +2.46 |
| b13 | workflow mode, blind by the server, check v3, stop rule v2 | -13.7 (-16.8 to -7.7) | 3 of 3 | -26.6 to -0.8 | -20.1 to -7.2 | -0.35 | -7.2 to +6.5 | met | yes | +0.65 |
| o1 | open loop, Qwen3.5-9B planning once | -3.7 (-9.4 to +0.3) | 2 of 3 | -16.4 to +8.9 | -10.6 to +3.2 | -1.40 | -8.2 to +5.4 | not met | yes | -0.40 (within the noise) |
| o2 | open loop, Qwen3.5-9B planning once | -2.5 (-5.6 to +0.6) | 2 of 3 | -10.2 to +5.2 | -9.4 to +4.5 | -4.85 | -14.2 to +4.5 | not met | yes | -3.85 |
| o3 | open loop, Qwen3.5-9B planning once | -1.5 (-6.5 to +3.5) | 2 of 3 | -13.9 to +11.0 | -8.5 to +5.5 | -3.80 | -8.9 to +1.3 | not met | no | -2.80 |

- 27 of the 36 runs met the success rule. 27 of them still pass its false-alarm clause with the margin.
- 9 runs did not meet the rule. 8 of them passed the false-alarm clause and failed on AP; 6 of the 9 pass that clause with the margin too.
- The false-alarm interval over the data seeds lies below zero for 11 of the 36 runs, and the interval from the photo counts for 24. Both do for 11.
- Met the rule with an AP within the training-seed noise of the limit: c2, rounds q2, w1, w2, w3, w7, b2, b4, b8. Did not meet it, with an AP that close below the limit: b5, o1.
- The AP interval over the data seeds lies above the limit of -1 for 3 of the 36 runs, and below it for 0. For the others three data seeds do not settle the AP clause either way.

## Other models

Not agent runs of their own. The look-alikes chosen by hand have no verdict in the reports: the rule is for the agents' runs. a1 and a2 submitted models trained at training seed 1, which their rows above are for on data seeds 1 and 2; here their image sets are trained again at seed 0 on all three data seeds, against the control at seed 0 ([improve.md](improve.md#training-seed-check)).

| model | group | false alarms against the control: mean (lowest to highest data seed) | data seeds with fewer | 95% interval over the data seeds | 95% interval from the photo counts | AP against the control | 95% interval over the data seeds | success rule | false-alarm clause with a margin of 2.0 | AP above the rule's limit |
|---|---|---|---|---|---|---|---|---|---|---|
| look-alikes chosen by hand, no agent | - | -11.0 (-12.7 to -8.8) | 3 of 3 | -15.9 to -6.1 | -17.6 to -4.4 | +0.19 | -4.1 to +4.5 | - | yes | +1.19 |
| a1's image sets at training seed 0 | - | -9.4 (-13.9 to -6.2) | 3 of 3 | -19.3 to +0.4 | -16.1 to -2.8 | +1.88 | -1.9 to +5.6 | met | yes | +2.88 |
| a2's image sets at training seed 0 | - | -4.7 (-6.2 to -3.2) | 3 of 3 | -8.4 to -1.1 | -11.5 to +2.1 | +4.10 | +0.9 to +7.3 | met | yes | +5.10 |

## The groups

Each group's runs, by the mean of a run's three data seeds. The interval is over the runs: their mean +/- Student's t x their standard deviation / sqrt(runs). It takes a group's runs as independent draws of that agent or mode. They share the control, the test set and the three draws of training photos.

| group | runs | met the success rule | false-alarm clause with a margin of 2.0 | false alarms against the control: mean (lowest to highest run) | 95% interval over the runs | AP against the control: mean (lowest to highest run) | 95% interval over the runs |
|---|---|---|---|---|---|---|---|
| Opus 5.5 as the agent | a1, a2, c1, c2 | 4 of 4 | 4 of 4 | -8.8 (-10.9 to -5.6) | -12.7 to -4.9 | +2.2 (-0.4 to +3.9) | -0.7 to +5.2 |
| Qwen3.5-9B as the agent, image check v1 | free q1, free q2, rounds q1, rounds q2 | 2 of 4 | 3 of 4 | -4.3 (-9.0 to -1.1) | -9.7 to +1.2 | -1.0 (-2.1 to +1.0) | -3.3 to +1.3 |
| Qwen3.5-9B as the agent, image check v2 | q3, q4, q5 | 1 of 3 | 3 of 3 | -7.0 (-10.3 to -2.9) | -16.4 to +2.3 | -1.8 (-2.9 to 0.0) | -5.7 to +2.1 |
| workflow mode, kinds named, stop rule v1 | w1, w2, w3, w4 | 4 of 4 | 4 of 4 | -11.3 (-14.1 to -8.3) | -15.2 to -7.4 | -0.4 (-0.8 to +0.3) | -1.1 to +0.4 |
| workflow mode, kinds named, stop rule v2 | w5, w6, w7, w8, w9 | 5 of 5 | 5 of 5 | -11.4 (-14.3 to -9.7) | -13.5 to -9.2 | +1.0 (-0.9 to +2.4) | -0.6 to +2.5 |
| workflow mode, blind, stop rule v1 | b1, b2, b3, b4, b5 | 3 of 5 | 4 of 5 | -5.3 (-11.7 to +2.7) | -12.4 to +1.8 | -0.8 (-2.8 to +1.1) | -2.5 to +0.9 |
| workflow mode, blind, stop rule v2 | b6, b7, b8, b9, b10 | 5 of 5 | 5 of 5 | -8.7 (-12.2 to -6.0) | -11.6 to -5.7 | +0.4 (-0.7 to +1.7) | -0.8 to +1.6 |
| workflow mode, blind by the server, check v3, stop rule v2 | b11, b12, b13 | 3 of 3 | 3 of 3 | -11.9 (-13.7 to -9.1) | -17.9 to -5.9 | +0.3 (-0.4 to +1.5) | -2.1 to +2.8 |
| open loop, Qwen3.5-9B planning once | o1, o2, o3 | 0 of 3 | 2 of 3 | -2.6 (-3.7 to -1.5) | -5.4 to +0.3 | -3.4 (-4.9 to -1.4) | -7.7 to +1.0 |

The groups are not one planned comparison. Image check v2, workflow mode, the blind setup and stop rule v2 were each made after earlier runs had been scored on the same D_test ([README](../README.md#limitations), [blind.md](blind.md)), and these intervals do not correct for that. Check v3 and the open loop came after them too; for those six runs a rule with a minimum effect was fixed before their results (below).

## Against the control's mean over its training seeds

The rule compares a run with one model of the control on each data seed: at the training seed of the run's model there. The control was trained at training seeds 0, 1 and 2 on every data seed ([seed_queue.sh](../scripts/seed_queue.sh)), so here each run is compared with the mean of the control's models on that data seed instead. The runs' own models are the ones above. This shows how much a verdict hangs on the control's draw; the reports' verdicts stay the rule's, against one model.

| data seed | the control's false alarms at training seeds 0, 1 and 2 | mean | its AP at training seeds 0, 1 and 2 | mean |
|---|---|---|---|---|
| 0 | 31.9%, 34.5%, 35.4% | 33.9% | 55.2, 55.3, 51.8 | 54.1 |
| 1 | 30.7%, 28.9%, 28.6% | 29.4% | 57.1, 55.4, 55.1 | 55.9 |
| 2 | 31.9%, 31.0%, 26.0% | 29.6% | 55.8, 57.5, 56.0 | 56.4 |

Over the 9 models the control's false alarms are 31.0% on average (26.0 to 35.4%). Within a data seed the training seeds differ by a standard deviation of 2.2 points (pooled over the data seeds), so the mean of 3 models has a standard error of about 1.3 points, and one model of about 2.2.

| group | runs | met the success rule | met against the control's mean | met the rule with a minimum effect | false alarms against the control's mean: mean (lowest to highest run) | AP against the control's mean: mean (lowest to highest run) |
|---|---|---|---|---|---|---|
| Opus 5.5 as the agent | a1, a2, c1, c2 | 4 of 4 | 4 of 4 | 4 of 4 | -7.9 (-9.5 to -5.1) | +2.8 (+0.2 to +4.5) |
| Qwen3.5-9B as the agent, image check v1 | free q1, free q2, rounds q1, rounds q2 | 2 of 4 | 2 of 4 | 1 of 4 | -2.9 (-7.7 to +0.3) | -0.4 (-1.5 to +1.6) |
| Qwen3.5-9B as the agent, image check v2 | q3, q4, q5 | 1 of 3 | 1 of 3 | 1 of 3 | -5.7 (-8.9 to -1.6) | -1.2 (-2.3 to +0.6) |
| workflow mode, kinds named, stop rule v1 | w1, w2, w3, w4 | 4 of 4 | 4 of 4 | 4 of 4 | -9.9 (-12.7 to -6.9) | +0.2 (-0.2 to +0.9) |
| workflow mode, kinds named, stop rule v2 | w5, w6, w7, w8, w9 | 5 of 5 | 5 of 5 | 5 of 5 | -10.0 (-12.9 to -8.4) | +1.5 (-0.3 to +3.0) |
| workflow mode, blind, stop rule v1 | b1, b2, b3, b4, b5 | 3 of 5 | 4 of 5 | 3 of 5 | -3.9 (-10.3 to +4.0) | -0.2 (-2.2 to +1.7) |
| workflow mode, blind, stop rule v2 | b6, b7, b8, b9, b10 | 5 of 5 | 5 of 5 | 5 of 5 | -7.3 (-10.8 to -4.6) | +1.0 (-0.1 to +2.3) |
| workflow mode, blind by the server, check v3, stop rule v2 | b11, b12, b13 | 3 of 3 | 3 of 3 | 3 of 3 | -10.5 (-12.3 to -7.8) | +0.9 (+0.2 to +2.0) |
| open loop, Qwen3.5-9B planning once | o1, o2, o3 | 0 of 3 | 1 of 3 | 0 of 3 | -1.2 (-2.4 to -0.1) | -2.8 (-4.3 to -0.8) |

- 29 of the 36 runs meet the rule against the control's mean, 27 against its one model.
- The verdict changes for: b5, met (-0.9 points of false alarms, fewer on 2 of 3 data seeds; AP -0.54) against the mean, not met (-2.3 points of false alarms, fewer on 2 of 3 data seeds; AP -1.12) against the control's model; o1, met (-2.4 points of false alarms, fewer on 2 of 3 data seeds; AP -0.82) against the mean, not met (-3.7 points of false alarms, fewer on 2 of 3 data seeds; AP -1.40) against the control's model.
- **The rule with a minimum effect,** fixed on 2026-12-02 before the D_test results of b11 to b13 and o1 to o3 were read, for those runs and for comparing them with the others: against the control's mean, more than 2.0 points fewer false alarms on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower. 26 of the 36 runs meet it. Against the mean, the margin turns these runs' verdicts: rounds q2, b5, o1.
