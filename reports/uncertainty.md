# Uncertainty next to the verdicts

Experiment B's verdicts come from the success rule, fixed before the runs: on D_test, against the control, fewer false alarms at confidence 0.25 on average and on at least 2 of the 3 data seeds, with a mean AP at most 1 point lower ([improve.md](improve.md), [rounds.md](rounds.md), [blind.md](blind.md)). This report changes neither the rule nor a verdict. It adds how uncertain the two differences behind each verdict are, as far as the stored results allow. Written by [uncertainty_report.py](../scripts/uncertainty_report.py) from stored results only; nothing in it is drawn at random.

## What the stored results allow

- **Stored** for every model and data seed: its AP on D_test, and how many of D_test's 339 photos without a bear or panda got a detection at 0.25.
- **Not stored** in [evidence/](../evidence/README.md): which photos those were. So this report has no paired bootstrap over D_test's photos, which would draw the photos again and score a run and the control on the same draw. That needs each model's detections per photo. evidence/ leaves predictions out; they are kept on the machine that ran the experiments (`runs/`, not in git). AP has no interval over photos here for the same reason.
- **Over the data seeds.** The run's result minus the control's on each of the three data seeds, then the mean of the three differences +/- 4.303 x their standard deviation / sqrt(3): Student's t with 2 degrees of freedom. It covers the draw of real training photos and one training on each. It does not cover another sample of test photos, and with three values it is wide. A run's images were chosen on data seed 0 and trained again on seeds 1 and 2; the interval takes the three as exchangeable.
- **From the photo counts.** On one data seed, the run's and the control's numbers of photos with a detection, each out of 339, taken as two independent binomial samples: the difference has the standard error sqrt(p1 (1 - p1) / n + p2 (1 - p2) / n). The interval is the mean difference +/- 1.96 x the mean of the three data seeds' standard errors. The three seeds' models are scored on the same photos, so their errors are not independent; the mean of the three standard errors is the mean difference's error if they move together, the largest it can be. The run's and the control's samples are not independent either: they are the same photos. If the two tend to fire on the same photos, as detectors trained on mostly the same data may, a paired interval is narrower than this one. The counts cannot show whether they do. For two models with the control's rate this standard error is 3.6 points, so a difference has to be about 7.0 points for the interval to leave out zero.
- **With a margin of 2.0 points.** The rule's false-alarm clause read more strictly: fewer false alarms than the control by more than 2.0 points, on average and on at least 2 of the 3 data seeds. 2.0 points is the training-seed noise of the false alarms at 0.25: the mean absolute difference between training seeds 0 and 1 on the same data, over 8 pairs of models (largest 4.1), from [matched_recall.md](matched_recall.md#how-much-a-training-seed-alone-moves-each-metric). Two trainings on the same data are that far apart on average, so on one data seed a difference from the control that small could come from the training seed alone.
- **AP above the rule's limit.** The mean AP difference plus 1: at 0 or more the rule's AP clause holds. The same table gives the training-seed noise of AP as 0.6 points (6 pairs, largest 1.6); a run closer to the limit than that is marked.
- **Not covered by any of this:** how much a run's result would change if the same agent ran again. A run is one draw of that. The groups' table below has an interval over each group's runs.

## Every run

Differences are the run minus the control, in points; negative false alarms and positive AP are better. An interval that lies below zero leaves out "no fewer false alarms".

| run | group | false alarms against the control: mean (lowest to highest data seed) | data seeds with fewer | 95% interval over the data seeds | 95% interval from the photo counts | AP against the control | 95% interval over the data seeds | success rule | false-alarm clause with a margin of 2.0 | AP above the rule's limit |
|---|---|---|---|---|---|---|---|---|---|---|
| a1 | Opus 5.5 as the agent | -9.6 (-12.4 to -4.7) | 3 of 3 | -20.2 to +1.0 | -16.2 to -3.0 | +2.13 | -0.1 to +4.4 | met | yes | +3.13 |
| a2 | Opus 5.5 as the agent | -5.2 (-9.4 to -2.7) | 3 of 3 | -14.4 to +4.0 | -12.0 to +1.6 | +3.61 | +1.5 to +5.7 | met | yes | +4.61 |
| c1 | Opus 5.5 as the agent | -9.6 (-11.8 to -6.2) | 3 of 3 | -17.1 to -2.2 | -16.2 to -3.0 | +3.21 | -0.1 to +6.5 | met | yes | +4.21 |
| c2 | Opus 5.5 as the agent | -9.7 (-11.8 to -5.9) | 3 of 3 | -18.0 to -1.5 | -16.3 to -3.1 | -0.47 | -6.7 to +5.8 | met | yes | +0.53 (within the noise) |
| free q1 | Qwen3.5-9B as the agent, image check v1 | -1.9 (-5.0 to +2.4) | 2 of 3 | -11.3 to +7.6 | -8.8 to +5.1 | -1.97 | -4.9 to +1.0 | not met | no | -0.97 |
| free q2 | Qwen3.5-9B as the agent, image check v1 | -8.8 (-12.7 to -5.0) | 3 of 3 | -18.3 to +0.8 | -15.4 to -2.1 | +1.98 | -2.5 to +6.4 | met | yes | +2.98 |
| rounds q1 | Qwen3.5-9B as the agent, image check v1 | -0.2 (-5.0 to +2.9) | 1 of 3 | -10.7 to +10.3 | -7.2 to +6.8 | -2.11 | -5.2 to +1.0 | not met | no | -1.11 |
| rounds q2 | Qwen3.5-9B as the agent, image check v1 | -4.6 (-10.0 to -1.8) | 3 of 3 | -16.3 to +7.0 | -11.4 to +2.2 | -0.54 | -3.5 to +2.5 | met | yes | +0.46 (within the noise) |
| q3 | Qwen3.5-9B as the agent, image check v2 | -6.9 (-12.4 to -1.5) | 3 of 3 | -20.4 to +6.7 | -13.6 to -0.2 | -1.66 | -7.5 to +4.2 | not met | yes | -0.66 |
| q4 | Qwen3.5-9B as the agent, image check v2 | -9.7 (-12.4 to -5.6) | 3 of 3 | -18.7 to -0.7 | -16.3 to -3.1 | +0.40 | -2.0 to +2.8 | met | yes | +1.40 |
| q5 | Qwen3.5-9B as the agent, image check v2 | -2.3 (-5.9 to +2.7) | 2 of 3 | -13.2 to +8.7 | -9.2 to +4.6 | -2.48 | -9.3 to +4.3 | not met | yes | -1.48 |
| w1 | workflow mode, kinds named, stop rule v1 | -12.7 (-17.7 to -9.4) | 3 of 3 | -23.6 to -1.7 | -19.1 to -6.2 | +0.41 | -4.5 to +5.3 | met | yes | +1.41 |
| w2 | workflow mode, kinds named, stop rule v1 | -11.4 (-14.5 to -8.8) | 3 of 3 | -18.4 to -4.4 | -17.9 to -4.9 | +0.27 | -5.4 to +5.9 | met | yes | +1.27 |
| w3 | workflow mode, kinds named, stop rule v1 | -9.3 (-13.3 to -6.8) | 3 of 3 | -17.9 to -0.8 | -16.0 to -2.7 | -0.98 | -7.7 to +5.8 | met | yes | +0.02 (within the noise) |
| w4 | workflow mode, kinds named, stop rule v1 | -8.8 (-13.3 to -2.9) | 3 of 3 | -21.9 to +4.4 | -15.4 to -2.1 | -0.22 | -3.7 to +3.2 | met | yes | +0.78 |
| w5 | workflow mode, kinds named, stop rule v2 | -12.9 (-15.6 to -9.4) | 3 of 3 | -20.7 to -5.0 | -19.3 to -6.4 | +1.56 | -3.3 to +6.4 | met | yes | +2.56 |
| w6 | workflow mode, kinds named, stop rule v2 | -11.4 (-15.3 to -5.9) | 3 of 3 | -23.6 to +0.8 | -17.9 to -4.9 | +1.79 | -2.8 to +6.4 | met | yes | +2.79 |
| w7 | workflow mode, kinds named, stop rule v2 | -9.2 (-10.6 to -7.4) | 3 of 3 | -13.4 to -5.1 | -15.9 to -2.6 | -0.51 | -3.9 to +2.9 | met | yes | +0.49 (within the noise) |
| w8 | workflow mode, kinds named, stop rule v2 | -8.9 (-12.1 to -5.0) | 3 of 3 | -17.9 to 0.0 | -15.6 to -2.3 | -0.17 | -4.1 to +3.7 | met | yes | +0.83 |
| w9 | workflow mode, kinds named, stop rule v2 | -9.3 (-11.8 to -6.2) | 3 of 3 | -16.5 to -2.2 | -16.0 to -2.7 | +2.15 | -2.6 to +6.9 | met | yes | +3.15 |
| b1 | workflow mode, blind, stop rule v1 | -5.1 (-8.3 to -0.6) | 3 of 3 | -15.1 to +4.9 | -11.9 to +1.7 | +0.64 | -5.5 to +6.8 | met | yes | +1.64 |
| b2 | workflow mode, blind, stop rule v1 | -7.2 (-9.1 to -4.7) | 3 of 3 | -12.8 to -1.6 | -13.9 to -0.5 | -0.20 | -5.1 to +4.7 | met | yes | +0.80 |
| b3 | workflow mode, blind, stop rule v1 | +2.9 (-0.9 to +7.7) | 1 of 3 | -8.0 to +13.7 | -4.2 to +9.9 | -2.60 | -5.5 to +0.3 | not met | no | -1.60 |
| b4 | workflow mode, blind, stop rule v1 | -8.0 (-12.1 to -4.1) | 3 of 3 | -17.9 to +1.9 | -14.7 to -1.3 | 0.00 | -8.1 to +8.1 | met | yes | +1.00 |
| b5 | workflow mode, blind, stop rule v1 | -1.4 (-5.6 to +2.7) | 2 of 3 | -11.6 to +8.9 | -8.3 to +5.6 | -1.62 | -7.9 to +4.7 | not met | no | -0.62 |
| b6 | workflow mode, blind, stop rule v2 | -11.2 (-15.9 to -8.0) | 3 of 3 | -21.6 to -0.8 | -17.7 to -4.7 | -0.52 | -5.2 to +4.1 | met | yes | +0.48 (within the noise) |
| b7 | workflow mode, blind, stop rule v2 | -8.6 (-13.0 to -4.4) | 3 of 3 | -19.2 to +2.1 | -15.2 to -1.9 | -1.36 | -10.5 to +7.7 | not met | yes | -0.36 (within the noise) |
| b8 | workflow mode, blind, stop rule v2 | -12.0 (-15.9 to -6.2) | 3 of 3 | -24.7 to +0.7 | -18.5 to -5.5 | -1.30 | -3.7 to +1.1 | not met | yes | -0.30 (within the noise) |
| b9 | workflow mode, blind, stop rule v2 | -5.6 (-8.3 to -0.3) | 3 of 3 | -17.0 to +5.8 | -12.4 to +1.2 | +0.65 | -3.0 to +4.3 | met | yes | +1.65 |
| b10 | workflow mode, blind, stop rule v2 | -8.1 (-9.4 to -7.1) | 3 of 3 | -11.1 to -5.0 | -14.8 to -1.4 | +0.46 | -3.9 to +4.8 | met | yes | +1.46 |

- 22 of the 30 runs met the success rule. 22 of them still pass its false-alarm clause with the margin.
- 8 runs did not meet the rule. 6 of them passed the false-alarm clause and failed on AP; 4 of the 8 pass that clause with the margin too.
- The false-alarm interval over the data seeds lies below zero for 12 of the 30 runs, and the interval from the photo counts for 21. Both do for 12.
- Met the rule with an AP within the training-seed noise of the limit: c2, rounds q2, w3, w7, b6. Did not meet it, with an AP that close below the limit: b7, b8.
- The AP interval over the data seeds lies above the limit of -1 for 3 of the 30 runs, and below it for 0. For the others three data seeds do not settle the AP clause either way.

## Other models

Not agent runs of their own. The look-alikes chosen by hand have no verdict in the reports: the rule is for the agents' runs. a1 and a2 submitted models trained at training seed 1, which their rows above are for; here their image sets are trained again at seed 0, the control's ([improve.md](improve.md#training-seed-check)).

| model | group | false alarms against the control: mean (lowest to highest data seed) | data seeds with fewer | 95% interval over the data seeds | 95% interval from the photo counts | AP against the control | 95% interval over the data seeds | success rule | false-alarm clause with a margin of 2.0 | AP above the rule's limit |
|---|---|---|---|---|---|---|---|---|---|---|
| look-alikes chosen by hand, no agent | - | -11.1 (-12.7 to -8.8) | 3 of 3 | -16.1 to -6.1 | -17.7 to -4.6 | +0.05 | -3.6 to +3.7 | - | yes | +1.05 |
| a1's image sets at training seed 0 | - | -9.4 (-13.9 to -6.2) | 3 of 3 | -19.3 to +0.4 | -16.1 to -2.8 | +1.88 | -1.9 to +5.6 | met | yes | +2.88 |
| a2's image sets at training seed 0 | - | -4.7 (-6.2 to -3.2) | 3 of 3 | -8.4 to -1.1 | -11.5 to +2.1 | +4.10 | +0.9 to +7.3 | met | yes | +5.10 |

## The groups

Each group's runs, by the mean of a run's three data seeds. The interval is over the runs: their mean +/- Student's t x their standard deviation / sqrt(runs). It takes a group's runs as independent draws of that agent or mode. They share the control, the test set and the three draws of training photos.

| group | runs | met the success rule | false-alarm clause with a margin of 2.0 | false alarms against the control: mean (lowest to highest run) | 95% interval over the runs | AP against the control: mean (lowest to highest run) | 95% interval over the runs |
|---|---|---|---|---|---|---|---|
| Opus 5.5 as the agent | a1, a2, c1, c2 | 4 of 4 | 4 of 4 | -8.6 (-9.7 to -5.2) | -12.1 to -5.0 | +2.1 (-0.5 to +3.6) | -0.8 to +5.0 |
| Qwen3.5-9B as the agent, image check v1 | free q1, free q2, rounds q1, rounds q2 | 2 of 4 | 2 of 4 | -3.9 (-8.8 to -0.2) | -9.8 to +2.1 | -0.7 (-2.1 to +2.0) | -3.7 to +2.4 |
| Qwen3.5-9B as the agent, image check v2 | q3, q4, q5 | 1 of 3 | 3 of 3 | -6.3 (-9.7 to -2.3) | -15.7 to +3.1 | -1.2 (-2.5 to +0.4) | -4.9 to +2.4 |
| workflow mode, kinds named, stop rule v1 | w1, w2, w3, w4 | 4 of 4 | 4 of 4 | -10.5 (-12.7 to -8.8) | -13.4 to -7.6 | -0.1 (-1.0 to +0.4) | -1.1 to +0.9 |
| workflow mode, kinds named, stop rule v2 | w5, w6, w7, w8, w9 | 5 of 5 | 5 of 5 | -10.4 (-12.9 to -8.9) | -12.5 to -8.2 | +1.0 (-0.5 to +2.1) | -0.5 to +2.5 |
| workflow mode, blind, stop rule v1 | b1, b2, b3, b4, b5 | 3 of 5 | 3 of 5 | -3.8 (-8.0 to +2.9) | -9.3 to +1.8 | -0.8 (-2.6 to +0.6) | -2.4 to +0.9 |
| workflow mode, blind, stop rule v2 | b6, b7, b8, b9, b10 | 3 of 5 | 5 of 5 | -9.1 (-12.0 to -5.6) | -12.3 to -5.9 | -0.4 (-1.4 to +0.7) | -1.6 to +0.8 |

The groups are not one planned comparison. Image check v2, workflow mode, the blind setup and stop rule v2 were each made after earlier runs had been scored on the same D_test ([README](../README.md#limitations), [blind.md](blind.md)), and these intervals do not correct for that.
