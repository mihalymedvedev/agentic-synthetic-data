# Experiment B at matched recall

Written by `scripts/matched_recall.py` from `reinfer/curves.json` (in `runs/`, or its
copy in `evidence/runs/`), written by `scripts/reinfer_test.py`: every model on D_test
again, at conf 0.01.

**Check:** counted at threshold 0.25, 112 of 115 models give the same false
alarms and misses as their stored results: bears/real50_synth_s2 differs ({'fa': [23.3, 23.3], 'missed': [21.99, 21.65]}); rounds/final/q5_d1 differs ({'fa': [33.33, 33.63], 'missed': [17.18, 17.18]}); rounds/final/w1_t1_d0 differs ({'fa': [19.47, 19.47], 'missed': [23.02, 22.68]}). Not checked: the free-mode Qwen runs' own models, whose files the rounds-mode Qwen runs overwrote (they used the same run names). Qwen run 2's row is its image sets trained again at training seed 0 (`improve/final/q2_t0_d*`). Its own models' stored scores: AP 58.0 (57.0 to 58.6), false alarms at 0.25 22.7 (19.2 to 25.7), recall at 0.25 78.4 (75.9 to 80.4).

**Matched recall:** on each data seed, every model's threshold is moved to the highest
one at which it finds at least as many bears and pandas as the control does at 0.25
(the control's recall on data seeds 0, 1, 2: 82.5%, 79.7%, 78.3%). False alarms: the share of D_test's 339 images without a bear or panda that get
any detection. Mean over data seeds 0 to 2, with the range. On data seed 0 an agent
run's model is its submitted image sets trained again at training seed 1 (a1 and a2: 0),
a model the run did not pick, and the look-alikes chosen by hand are at training seed 1
too; the other models are at training seed 0 throughout. Each model is matched to the
control at its own training seed. The control's row is at training seed 1 on data seed
0. At training seed 0 the control finds 78.0% of the bears and pandas there at 0.25, with 30.7%
false alarms at that recall, and the rows at training seed 0 are matched to it.

| training data | added images | AP | false alarms at 0.25 | recall at 0.25 | false alarms at the control's recall | fewer than the control on |
|---|---|---|---|---|---|---|
| real photos only: 50 per class + 200 look-alike photos | - | 47.9 (45.5 to 50.1) | 23.0 (16.2 to 29.5) | 76.9 (76.6 to 77.3) | 29.3 (23.0 to 39.2) | 2 of 3 seeds |
| start: 50 real photos per class + 396 generated | - | 52.2 (50.9 to 54.6) | 30.8 (23.3 to 34.8) | 77.9 (76.3 to 79.0) | 31.7 (23.3 to 36.6) | 1 of 3 seeds |
| + 136 more generated bears and pandas (control) | 136 | 56.0 (55.3 to 57.1) | 32.4 (30.7 to 34.5) | 80.2 (78.3 to 82.5) | 31.4 (29.8 to 33.6) | - |
| + 136 look-alike animals, chosen by hand | 136 | 56.2 (54.7 to 57.4) | 21.3 (19.2 to 23.0) | 80.0 (78.3 to 81.1) | 22.2 (19.2 to 26.0) | 3 of 3 seeds |
| Claude Code, run 1 (a1) | 98 | 57.9 (57.3 to 58.9) | 22.0 (18.0 to 24.5) | 80.3 (79.4 to 81.1) | 20.3 (15.6 to 25.1) | 3 of 3 seeds |
| Claude Code, run 2 (a2) | 114 | 60.1 (59.8 to 60.4) | 26.7 (25.7 to 27.4) | 82.5 (82.1 to 82.8) | 19.5 (18.6 to 21.2) | 3 of 3 seeds |
| Claude Code in rounds, run 1 (c1) | 76 | 58.9 (58.6 to 59.4) | 21.9 (20.1 to 24.5) | 81.7 (81.1 to 82.5) | 19.8 (16.5 to 21.5) | 3 of 3 seeds |
| Claude Code in rounds, run 2 (c2) | 19 | 55.6 (54.2 to 58.0) | 21.4 (19.2 to 24.8) | 79.8 (78.7 to 81.8) | 25.0 (18.3 to 33.6) | 2 of 3 seeds |
| Qwen3.5-9B, run 2 (q2) | 148 | 57.0 (55.5 to 58.6) | 23.3 (19.2 to 25.7) | 79.3 (78.7 to 80.4) | 24.7 (18.0 to 33.0) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 2 (q2) | 14 | 55.1 (53.1 to 56.6) | 28.1 (25.7 to 30.1) | 80.1 (79.4 to 80.8) | 27.4 (23.9 to 32.1) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 3, check v2 (q3) | 25 | 53.5 (52.1 to 55.6) | 24.5 (19.5 to 29.2) | 78.2 (76.0 to 80.8) | 28.0 (22.1 to 34.2) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 4, check v2 (q4) | 30 | 56.1 (54.0 to 57.3) | 22.0 (20.4 to 25.1) | 79.4 (78.3 to 81.1) | 24.6 (20.6 to 32.5) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 5, check v2 (q5) | 30 | 53.2 (49.6 to 56.4) | 29.5 (26.0 to 33.6) | 79.4 (77.0 to 82.8) | 31.6 (24.8 to 42.2) | 2 of 3 seeds |
| workflow mode, run 1, check v2 (w1) | 59 | 55.6 (54.9 to 56.3) | 18.3 (14.2 to 21.2) | 78.1 (77.3 to 79.4) | 20.8 (14.8 to 26.6) | 3 of 3 seeds |
| workflow mode, run 2, check v2 (w2) | 30 | 55.2 (52.5 to 58.3) | 20.3 (17.4 to 21.8) | 78.2 (75.6 to 79.7) | 23.3 (16.5 to 31.6) | 3 of 3 seeds |
| workflow mode, run 3, check v2 (w3) | 55 | 55.6 (53.9 to 57.9) | 24.1 (23.9 to 24.5) | 79.6 (79.0 to 80.4) | 24.7 (22.4 to 29.2) | 3 of 3 seeds |
| workflow mode, run 4, check v2 (w4) | 60 | 56.4 (55.3 to 57.1) | 21.5 (15.0 to 27.7) | 78.8 (77.3 to 80.8) | 21.9 (18.0 to 26.0) | 3 of 3 seeds |

## At the training pool's mix of look-alikes

D_test has about as many photos of each look-alike kind, on purpose: its photos without a bear or panda were taken from the seven kinds in turn, so the rare kinds count as much as the common ones. A training set's 200 such photos were not. They are a random sample of the pool: the Open Images train photos that show one of the seven kinds and no bear or panda, less those D_test and D_dev took. So a training set has the kinds as often as Open Images does.

| kind | photos in the pool | share of the pool | photos in a training set, on data seeds 0, 1, 2 | photos in D_test | share of D_test's 339 |
|---|---|---|---|---|---|
| teddy bear | 978 | 2.62% | 5, 3, 3 | 43 | 12.7% |
| red panda | 308 | 0.83% | 1, 2, 3 | 65 | 19.2% |
| raccoon | 306 | 0.82% | 2, 2, 0 | 46 | 13.6% |
| skunk | 11 | 0.03% | 1, 0, 0 | 44 | 13.0% |
| cattle | 2915 | 7.81% | 14, 18, 26 | 43 | 12.7% |
| dog | 20529 | 55.01% | 115, 106, 107 | 43 | 12.7% |
| cat | 12273 | 32.89% | 62, 69, 61 | 42 | 12.4% |
| all seven | 37320 | 100% | 200, 200, 200 | 326 | 96.2% |

The other 13 of D_test's 339 photos show none of the seven: Open Images had labelled an animal in them bear or panda, and the label check removed that box. The pool has no such photo.

**False alarms at the pool's mix:** each kind's false alarms at 0.25 on D_test, weighted by the kind's share of the pool. It estimates the false alarms on photos mixed as the pool is. Mean over data seeds 0 to 2, with the range.
- The 13 photos of no kind are left out.
- It is at the fixed threshold 0.25, not at the control's recall: the false alarms by kind were stored at 0.25 only. The table above has each model's recall at 0.25.
- It rests on few photos. The two most common kinds, dog and cat, have 88% of the weight, and D_test has 43 and 42 photos of them: one dog photo is 1.3 points of the estimate, one cat photo 0.8.

| training data | false alarms at 0.25, D_test's mix | false alarms at 0.25, the pool's mix | fewer than the control on |
|---|---|---|---|
| real photos only: 50 per class + 200 look-alike photos | 23.0 (16.2 to 29.5) | 9.6 (7.6 to 11.8) | 2 of 3 seeds |
| start: 50 real photos per class + 396 generated | 30.8 (23.3 to 34.8) | 13.4 (9.6 to 16.3) | 1 of 3 seeds |
| + 136 more generated bears and pandas (control) | 32.4 (30.7 to 34.5) | 15.2 (11.2 to 18.6) | - |
| + 136 look-alike animals, chosen by hand | 21.3 (19.2 to 23.0) | 8.2 (7.6 to 8.5) | 3 of 3 seeds |
| Claude Code, run 1 (a1) | 22.0 (18.0 to 24.5) | 8.8 (6.2 to 10.7) | 3 of 3 seeds |
| Claude Code, run 2 (a2) | 26.7 (25.7 to 27.4) | 13.9 (11.6 to 15.5) | 1 of 3 seeds |
| Claude Code in rounds, run 1 (c1) | 21.9 (20.1 to 24.5) | 13.9 (12.1 to 15.6) | 2 of 3 seeds |
| Claude Code in rounds, run 2 (c2) | 21.4 (19.2 to 24.8) | 10.4 (6.4 to 13.7) | 2 of 3 seeds |
| Qwen3.5-9B, run 2 (q2) | 23.3 (19.2 to 25.7) | 12.2 (11.1 to 13.2) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 2 (q2) | 28.1 (25.7 to 30.1) | 17.5 (15.2 to 20.6) | 1 of 3 seeds |
| Qwen3.5-9B in rounds, run 3, check v2 (q3) | 24.5 (19.5 to 29.2) | 10.0 (8.2 to 11.9) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 4, check v2 (q4) | 22.0 (20.4 to 25.1) | 10.7 (8.3 to 13.7) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 5, check v2 (q5) | 29.5 (26.0 to 33.6) | 12.3 (9.8 to 15.1) | 2 of 3 seeds |
| workflow mode, run 1, check v2 (w1) | 18.3 (14.2 to 21.2) | 9.0 (5.5 to 11.8) | 3 of 3 seeds |
| workflow mode, run 2, check v2 (w2) | 20.3 (17.4 to 21.8) | 11.1 (7.4 to 13.3) | 2 of 3 seeds |
| workflow mode, run 3, check v2 (w3) | 24.1 (23.9 to 24.5) | 12.8 (12.2 to 13.1) | 2 of 3 seeds |
| workflow mode, run 4, check v2 (w4) | 21.5 (15.0 to 27.7) | 11.0 (6.9 to 14.8) | 2 of 3 seeds |

## How much a training seed alone moves each metric

Eight pairs of models trained on the same data at training seeds 0 and 1. The smaller the
difference, the better a metric separates image sets that differ by a few points. The
false alarms at the control's recall are at the recall of the control at training seed 0.

| metric | mean absolute difference | largest | pairs |
|---|---|---|---|
| AP | 0.6 | 1.6 | 6 |
| false alarms at 0.25 | 2.0 | 4.1 | 8 |
| false alarms at 0.25, the pool's mix | 2.8 | 4.5 | 6 |
| false alarms at the control's recall | 2.6 | 8.3 | 8 |

Not included: Qwen q1, free and in rounds, which submitted the start model at training
seed 1, so they have no image set of their own.
