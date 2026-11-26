# Experiment B at matched recall

Written by `scripts/matched_recall.py` from `reinfer/curves.json` (in `runs/`, or its
copy in `evidence/runs/`), written by `scripts/reinfer_test.py`: every model on D_test
again, at conf 0.01.

**Check:** counted at threshold 0.25, 77 of 79 models give the same false
alarms and misses as their stored results: bears/real50_synth_s2 differs ({'fa': [23.3, 23.3], 'missed': [21.99, 21.65]}); rounds/final/q5_d1 differs ({'fa': [33.33, 33.63], 'missed': [17.18, 17.18]}). Not checked: the free-mode Qwen runs' own models, whose files the rounds-mode Qwen runs overwrote (they used the same run names). Qwen run 2's row is its image sets trained again at training seed 0 (`improve/final/q2_t0_d*`). Its own models' stored scores: AP 58.0 (57.0 … 58.6), false alarms at 0.25 22.7 (19.2 … 25.7), recall at 0.25 78.4 (75.9 … 80.4).

**Matched recall:** on each data seed, every model's threshold is moved to the highest
one at which it finds at least as many bears and pandas as the control does at 0.25
(the control's recall on data seeds 0, 1, 2: 78.0%, 79.7%, 78.3%). False alarms: the share of D_test's 339 images without a bear or panda that get
any detection. Mean over data seeds 0–2, with the range.

| training data | added images | AP | false alarms at 0.25 | recall at 0.25 | false alarms at the control's recall | fewer than the control on |
|---|---|---|---|---|---|---|
| real photos only: 50 per class + 200 look-alike photos | – | 47.9 (45.5 … 50.1) | 23.0 (16.2 … 29.5) | 76.9 (76.6 … 77.3) | 29.3 (23.0 … 39.2) | 2 of 3 seeds |
| start: 50 real photos per class + 396 generated | – | 52.2 (50.9 … 54.6) | 30.8 (23.3 … 34.8) | 77.9 (76.3 … 79.0) | 31.7 (23.3 … 36.6) | 1 of 3 seeds |
| + 136 more generated bears and pandas (control) | 136 | 56.0 (55.2 … 57.1) | 31.5 (30.7 … 31.9) | 78.7 (78.0 … 79.7) | 30.4 (29.8 … 30.7) | – |
| + 136 look-alike animals, chosen by hand | 136 | 56.1 (54.7 … 56.9) | 20.4 (19.2 … 21.8) | 79.5 (78.3 … 81.1) | 20.1 (19.2 … 21.5) | 3 of 3 seeds |
| Claude Code, run 1 (a1) | 98 | 57.9 (57.3 … 58.9) | 22.0 (18.0 … 24.5) | 80.3 (79.4 … 81.1) | 20.3 (15.6 … 25.1) | 3 of 3 seeds |
| Claude Code, run 2 (a2) | 114 | 60.1 (59.8 … 60.4) | 26.7 (25.7 … 27.4) | 82.5 (82.1 … 82.8) | 19.5 (18.6 … 21.2) | 3 of 3 seeds |
| Claude Code in rounds, run 1 (c1) | 76 | 59.2 (58.8 … 59.5) | 21.8 (20.1 … 24.5) | 81.4 (81.1 … 81.8) | 17.2 (13.6 … 21.5) | 3 of 3 seeds |
| Claude Code in rounds, run 2 (c2) | 19 | 55.6 (54.2 … 58.0) | 21.7 (20.1 … 24.8) | 79.8 (78.7 … 81.8) | 20.2 (18.3 … 23.0) | 3 of 3 seeds |
| Qwen3.5-9B, run 2 (q2) | 148 | 57.4 (56.5 … 58.6) | 19.9 (14.8 … 25.7) | 79.1 (78.3 … 80.4) | 18.4 (14.2 … 23.0) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 2 (q2) | 14 | 55.5 (54.3 … 56.6) | 26.8 (21.8 … 30.1) | 79.5 (77.7 … 80.8) | 24.1 (22.1 … 26.2) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 3, check v2 (q3) | 25 | 54.4 (52.7 … 55.6) | 24.6 (19.5 … 29.2) | 78.6 (76.0 … 80.8) | 24.2 (22.1 … 27.7) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 4, check v2 (q4) | 30 | 56.4 (55.2 … 57.3) | 21.7 (19.5 … 25.1) | 79.1 (77.7 … 81.1) | 20.6 (20.4 … 20.6) | 3 of 3 seeds |
| Qwen3.5-9B in rounds, run 5, check v2 (q5) | 30 | 53.6 (50.7 … 56.4) | 29.3 (26.0 … 33.6) | 79.3 (76.6 … 82.8) | 28.9 (24.8 … 34.2) | 2 of 3 seeds |
| workflow mode, run 1, check v2 (w1) | 59 | 56.4 (55.5 … 57.5) | 18.8 (14.2 … 21.2) | 79.3 (77.7 … 80.8) | 18.0 (14.8 … 21.2) | 3 of 3 seeds |
| workflow mode, run 2, check v2 (w2) | 30 | 56.3 (55.0 … 58.3) | 20.1 (17.4 … 21.8) | 79.0 (78.0 … 79.7) | 19.7 (16.5 … 21.8) | 3 of 3 seeds |
| workflow mode, run 3, check v2 (w3) | 55 | 55.0 (53.4 … 57.9) | 22.1 (18.6 … 23.9) | 78.9 (77.0 … 80.4) | 21.3 (19.2 … 22.4) | 3 of 3 seeds |
| workflow mode, run 4, check v2 (w4) | 60 | 55.8 (55.3 … 56.7) | 22.7 (18.6 … 27.7) | 78.1 (76.3 … 80.8) | 22.3 (19.2 … 26.0) | 3 of 3 seeds |

## How much a training seed alone moves each metric

Eight pairs of models trained on the same data at training seeds 0 and 1. The smaller the
difference, the better a metric separates image sets that differ by a few points.

| metric | mean absolute difference | largest | pairs |
|---|---|---|---|
| AP | 0.6 | 1.6 | 6 |
| false alarms at 0.25 | 2.0 | 4.1 | 8 |
| false alarms at the control's recall | 2.6 | 8.3 | 8 |

Not included: Qwen q1, free and in rounds, which submitted the start model at training
seed 1, so they have no image set of their own.
