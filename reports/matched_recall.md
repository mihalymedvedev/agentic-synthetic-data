# Experiment B at matched recall

Written by `scripts/matched_recall.py` from `reinfer/curves.json` (in `runs/`, or its
copy in `evidence/runs/`), written by `scripts/reinfer_test.py`: every model on D_test
again, at conf 0.01.

**Check:** counted at threshold 0.25, 77 of 79 models give the same false
alarms and misses as their stored results: bears/real50_synth_s2 differs ({'fa': [23.3, 23.3], 'missed': [21.99, 21.65]}); rounds/final/q5_d1 differs ({'fa': [33.33, 33.63], 'missed': [17.18, 17.18]}). Not checked: the free-mode Qwen runs' own models, whose files the rounds-mode Qwen runs overwrote (they used the same run names). Qwen run 2's row is its image sets trained again at training seed 0 (`improve/final/q2_t0_d*`). Its own models' stored scores: AP 58.0 (57.0 to 58.6), false alarms at 0.25 22.7 (19.2 to 25.7), recall at 0.25 78.4 (75.9 to 80.4).

**Matched recall:** on each data seed, every model's threshold is moved to the highest
one at which it finds at least as many bears and pandas as the control does at 0.25
(the control's recall on data seeds 0, 1, 2: 78.0%, 79.7%, 78.3%). False alarms: the share of D_test's 339 images without a bear or panda that get
any detection. Mean over data seeds 0 to 2, with the range.

| training data | added images | AP | false alarms at 0.25 | recall at 0.25 | false alarms at the control's recall | fewer than the control on |
|---|---|---|---|---|---|---|
| real photos only: 50 per class + 200 look-alike photos | - | 47.9 (45.5 to 50.1) | 23.0 (16.2 to 29.5) | 76.9 (76.6 to 77.3) | 29.3 (23.0 to 39.2) | 2 of 3 seeds |
| start: 50 real photos per class + 396 generated | - | 52.2 (50.9 to 54.6) | 30.8 (23.3 to 34.8) | 77.9 (76.3 to 79.0) | 31.7 (23.3 to 36.6) | 1 of 3 seeds |
| + 136 more generated bears and pandas (control) | 136 | 56.0 (55.2 to 57.1) | 31.5 (30.7 to 31.9) | 78.7 (78.0 to 79.7) | 30.4 (29.8 to 30.7) | - |
| + 136 look-alike animals, chosen by hand | 136 | 56.1 (54.7 to 56.9) | 20.4 (19.2 to 21.8) | 79.5 (78.3 to 81.1) | 20.1 (19.2 to 21.5) | 3 of 3 seeds |
| Claude Code, run 1 (a1) | 98 | 57.9 (57.3 to 58.9) | 22.0 (18.0 to 24.5) | 80.3 (79.4 to 81.1) | 20.3 (15.6 to 25.1) | 3 of 3 seeds |
| Claude Code, run 2 (a2) | 114 | 60.1 (59.8 to 60.4) | 26.7 (25.7 to 27.4) | 82.5 (82.1 to 82.8) | 19.5 (18.6 to 21.2) | 3 of 3 seeds |
| Claude Code in rounds, run 1 (c1) | 76 | 59.2 (58.8 to 59.5) | 21.8 (20.1 to 24.5) | 81.4 (81.1 to 81.8) | 17.2 (13.6 to 21.5) | 3 of 3 seeds |
| Claude Code in rounds, run 2 (c2) | 19 | 55.6 (54.2 to 58.0) | 21.7 (20.1 to 24.8) | 79.8 (78.7 to 81.8) | 20.2 (18.3 to 23.0) | 3 of 3 seeds |
| Qwen3.5-9B, run 2 (q2) | 148 | 57.4 (56.5 to 58.6) | 19.9 (14.8 to 25.7) | 79.1 (78.3 to 80.4) | 18.4 (14.2 to 23.0) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 2 (q2) | 14 | 55.5 (54.3 to 56.6) | 26.8 (21.8 to 30.1) | 79.5 (77.7 to 80.8) | 24.1 (22.1 to 26.2) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 3, check v2 (q3) | 25 | 54.4 (52.7 to 55.6) | 24.6 (19.5 to 29.2) | 78.6 (76.0 to 80.8) | 24.2 (22.1 to 27.7) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 4, check v2 (q4) | 30 | 56.4 (55.2 to 57.3) | 21.7 (19.5 to 25.1) | 79.1 (77.7 to 81.1) | 20.6 (20.4 to 20.6) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 5, check v2 (q5) | 30 | 53.6 (50.7 to 56.4) | 29.3 (26.0 to 33.6) | 79.3 (76.6 to 82.8) | 28.9 (24.8 to 34.2) | 2 of 3 seeds |
| workflow mode, run 1, check v2 (w1) | 59 | 56.4 (55.5 to 57.5) | 18.8 (14.2 to 21.2) | 79.3 (77.7 to 80.8) | 18.0 (14.8 to 21.2) | 3 of 3 seeds |
| workflow mode, run 2, check v2 (w2) | 30 | 56.3 (55.0 to 58.3) | 20.1 (17.4 to 21.8) | 79.0 (78.0 to 79.7) | 19.7 (16.5 to 21.8) | 3 of 3 seeds |
| workflow mode, run 3, check v2 (w3) | 55 | 55.0 (53.4 to 57.9) | 22.1 (18.6 to 23.9) | 78.9 (77.0 to 80.4) | 21.3 (19.2 to 22.4) | 3 of 3 seeds |
| workflow mode, run 4, check v2 (w4) | 60 | 55.8 (55.3 to 56.7) | 22.7 (18.6 to 27.7) | 78.1 (76.3 to 80.8) | 22.3 (19.2 to 26.0) | 3 of 3 seeds |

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
| + 136 more generated bears and pandas (control) | 31.5 (30.7 to 31.9) | 13.5 (10.7 to 18.6) | - |
| + 136 look-alike animals, chosen by hand | 20.4 (19.2 to 21.8) | 8.1 (7.6 to 8.4) | 3 of 3 seeds |
| Claude Code, run 1 (a1) | 22.0 (18.0 to 24.5) | 8.8 (6.2 to 10.7) | 3 of 3 seeds |
| Claude Code, run 2 (a2) | 26.7 (25.7 to 27.4) | 13.9 (11.6 to 15.5) | 1 of 3 seeds |
| Claude Code in rounds, run 1 (c1) | 21.8 (20.1 to 24.5) | 12.9 (12.1 to 14.1) | 1 of 3 seeds |
| Claude Code in rounds, run 2 (c2) | 21.7 (20.1 to 24.8) | 10.5 (6.6 to 13.7) | 2 of 3 seeds |
| Qwen3.5-9B, run 2 (q2) | 19.9 (14.8 to 25.7) | 9.8 (4.0 to 13.2) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 2 (q2) | 26.8 (21.8 to 30.1) | 15.3 (8.5 to 20.6) | 1 of 3 seeds |
| Qwen3.5-9B in rounds, run 3, check v2 (q3) | 24.6 (19.5 to 29.2) | 10.4 (9.2 to 11.9) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 4, check v2 (q4) | 21.7 (19.5 to 25.1) | 10.9 (8.7 to 13.7) | 2 of 3 seeds |
| Qwen3.5-9B in rounds, run 5, check v2 (q5) | 29.3 (26.0 to 33.6) | 12.5 (10.3 to 15.1) | 2 of 3 seeds |
| workflow mode, run 1, check v2 (w1) | 18.8 (14.2 to 21.2) | 7.8 (5.5 to 9.7) | 3 of 3 seeds |
| workflow mode, run 2, check v2 (w2) | 20.1 (17.4 to 21.8) | 10.2 (7.4 to 12.7) | 2 of 3 seeds |
| workflow mode, run 3, check v2 (w3) | 22.1 (18.6 to 23.9) | 10.9 (7.7 to 13.0) | 2 of 3 seeds |
| workflow mode, run 4, check v2 (w4) | 22.7 (18.6 to 27.7) | 11.1 (7.3 to 14.8) | 2 of 3 seeds |

## How much a training seed alone moves each metric

Eight pairs of models trained on the same data at training seeds 0 and 1. The smaller the
difference, the better a metric separates image sets that differ by a few points.

| metric | mean absolute difference | largest | pairs |
|---|---|---|---|
| AP | 0.6 | 1.6 | 6 |
| false alarms at 0.25 | 2.0 | 4.1 | 8 |
| false alarms at 0.25, the pool's mix | 2.8 | 4.5 | 6 |
| false alarms at the control's recall | 2.6 | 8.3 | 8 |

Not included: Qwen q1, free and in rounds, which submitted the start model at training
seed 1, so they have no image set of their own.
