# Training supervisor: an agent tunes the bear/panda recipe

Budget 8000 optimizer steps per tuner; D_dev only while tuning; selection: best D_dev AP with look-alike false alarms at most 14.5% (the default recipe's 11.5% + 3). Data seed 0 while tuning.

## Every run on D_dev

| tuner | run | config (changes from the default) | seed | steps | state | D_dev AP | bear | panda | false alarms % | missed % |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | ref0 | default | 0 | 988/988 | finished | 57.3 | 55.6 | 58.9 | 12.5 | 21.7 |
| reference | ref1 | default | 1 | 988/988 | finished | 58.8 | 59.1 | 58.5 | 10.6 | 24.5 |
| agent | r01 | real_repeat=3 | 0 | 992/992 | finished | 55.5 | 54.6 | 56.3 | 20.2 | 20.8 |
| agent | r02 | steps=1500 | 0 | 1508/1508 | finished | 57.7 | 56.5 | 58.9 | 16.3 | 20.8 |
| agent | r03 | lr0=0.0008 | 0 | 988/988 | finished | 58.4 | 54.1 | 62.7 | 13.5 | 21.7 |
| agent | r04 | lr0=0.0008, close_mosaic_steps=500 | 0 | 988/988 | finished | 60.1 | 56.3 | 63.9 | 9.6 | 24.5 |
| agent | r05 | lr0=0.0008, close_mosaic_steps=750 | 0 | 988/988 | finished | 57.7 | 59.4 | 55.9 | 14.4 | 20.8 |
| agent | r06 | lr0=0.0008, close_mosaic_steps=500 | 1 | 988/988 | finished | 61.2 | 60.5 | 61.9 | 12.5 | 21.7 |
| agent | r07 | close_mosaic_steps=500 | 0 | 988/988 | finished | 58.7 | 57.3 | 60.0 | 18.3 | 22.6 |
| random | r01 | optimizer=SGD, lr0=0.00555, cos_lr=True, steps=730, freeze=8, mosaic=0.49, close_mosaic_steps=940, scale=0.71, mixup=0.15, real_repeat=4 | 0 | 735/735 | finished | 63.1 | 65.9 | 60.2 | 16.3 | 17.0 |
| random | r02 | lr0=0.00145, cos_lr=True, steps=1747, freeze=1, mosaic=0.62, close_mosaic_steps=256, scale=0.89, mixup=0.27, real_repeat=2 | 0 | 1740/1740 | finished | 56.2 | 50.2 | 62.1 | 15.4 | 19.8 |
| random | r03 | optimizer=SGD, lr0=0.00122, cos_lr=True, steps=1089, freeze=5, mosaic=0.61, close_mosaic_steps=934, scale=0.18, mixup=0.28, real_repeat=4, synth_neg=False, synth_pos=True | 0 | 1085/1085 | finished | 55.8 | 60.0 | 51.5 | 40.4 | 16.0 |
| random | r04 | lr0=0.000164, steps=1654, freeze=10, mosaic=0.63, close_mosaic_steps=626, scale=0.44, mixup=0.43, real_repeat=2, synth_neg=False | 0 | 1650/1650 | finished | 55.9 | 58.3 | 53.5 | 36.5 | 17.0 |
| random | r05 | lr0=0.000275, steps=688, freeze=2, mosaic=0.8, close_mosaic_steps=458, scale=0.08, mixup=0.5, real_repeat=4 | 0 | 700/700 | finished | 59.4 | 58.5 | 60.3 | 16.3 | 18.9 |
| random | r06 | lr0=0.00182, steps=1306, freeze=3, mosaic=0.96, close_mosaic_steps=617, scale=0.49, mixup=0.14, synth_neg=False, synth_pos=True | 0 | 1300/1300 | finished | 58.4 | 53.2 | 63.6 | 23.1 | 28.3 |
| random | r07 | lr0=0.000466, cos_lr=True, steps=582, mosaic=0.61, close_mosaic_steps=672, scale=0.23, mixup=0.03, real_repeat=2, synth_neg=False | 0 | 575/575 | finished | 55.2 | 52.2 | 58.3 | 34.6 | 19.8 |
| random | r08 | lr0=0.0117, steps=200, freeze=10, mosaic=0.39, close_mosaic_steps=722, scale=0.47, mixup=0.26, real_repeat=2, synth_neg=False | 0 | 200/200 | finished | 43.3 | 47.4 | 39.3 | 39.4 | 22.6 |

## Picks

- **agent**: r06 (lr0=0.0008, close_mosaic_steps=500); D_dev 61.2, false alarms 12.5%; 7440 steps.
- **random**: ref1 (default); D_dev 58.8, false alarms 10.6%; 7985 steps. 8 of its 8 runs were over the false-alarm limit, so it falls back to a reference run: its pick is the default recipe, and its retrains show how much retraining alone moves the result.

## D_test, data seeds 0, 1, 2 (mean, range)

| recipe | seeds | AP | bear AP | panda AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|---|---|
| default recipe | 3 | 56.1 (54.7 to 56.9) | 58.4 (56.8 to 60.7) | 53.7 (52.4 to 56.1) | 20.4 (19.2 to 21.8) | 20.5 (18.9 to 21.6) |
| agent's pick | 3 | 58.6 (58.4 to 58.9) | 61.4 (58.9 to 63.0) | 55.9 (54.3 to 58.9) | 19.0 (17.1 to 20.9) | 19.9 (18.9 to 21.0) |
| random's pick | 3 | 56.3 (55.5 to 57.2) | 59.4 (56.9 to 60.6) | 53.2 (51.8 to 54.0) | 19.9 (18.6 to 22.4) | 20.3 (17.5 to 22.0) |

Paired change from the default recipe, same data seed:

| recipe | seeds | AP | bear AP | panda AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|---|---|
| agent's pick | 3 | +2.6 (+1.8 to +3.9) | +3.0 (+1.1 to +6.2) | +2.2 (+1.7 to +2.8) | -1.4 (-2.9 to -0.3) | -0.6 (-1.0 to +0.0) |
| random's pick | 3 | +0.2 (-1.5 to +2.5) | +1.0 (-0.8 to +3.7) | -0.5 (-2.1 to +1.3) | -0.5 (-3.2 to +3.2) | -0.2 (-4.1 to +3.1) |

## D_dev, data seeds 0, 1, 2 (mean, range)

| recipe | seeds | AP | bear AP | panda AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|---|---|
| default recipe | 3 | 59.1 (55.8 to 61.1) | 60.4 (57.4 to 63.0) | 57.7 (54.3 to 59.6) | 14.4 (13.5 to 15.4) | 18.2 (15.1 to 20.8) |
| agent's pick | 3 | 62.3 (61.2 to 63.6) | 62.7 (60.5 to 65.5) | 62.0 (59.1 to 65.0) | 13.5 (12.5 to 14.4) | 17.0 (14.2 to 21.7) |
| random's pick | 3 | 60.2 (58.8 to 60.9) | 60.2 (59.1 to 62.4) | 60.2 (58.5 to 62.7) | 9.9 (7.7 to 11.5) | 20.4 (16.0 to 24.5) |

Paired change from the default recipe, same data seed:

| recipe | seeds | AP | bear AP | panda AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|---|---|
| agent's pick | 3 | +3.3 (+1.2 to +5.4) | +2.3 (+1.1 to +3.1) | +4.3 (-0.1 to +7.6) | -1.0 (-1.0 to -1.0) | -1.3 (-4.7 to +0.9) |
| random's pick | 3 | +1.1 (-0.2 to +3.0) | -0.3 (-1.9 to +1.7) | +2.5 (+0.3 to +4.2) | -4.5 (-7.7 to -2.9) | +2.2 (+0.9 to +3.8) |

The agent made 29 tool calls over 2.2 h (0 refused). Its own report: [tune_agent_report.md](tune_agent_report.md).

![every tuning run on D_dev, and the picks on D_test](tune_runs.png)
