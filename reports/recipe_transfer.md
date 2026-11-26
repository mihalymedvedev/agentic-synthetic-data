# The agent's recipe on Experiment A

The bear/panda training supervisor's recipe (lr0 0.0008, mosaic off for the last 500 steps) against Experiment A's (lr0 0.001, mosaic off for the last 100), on the main result: 20 real images per class + 2x replay + the 136 judged pool images, 1000 steps, training seed 0. AP50-95 x 100; mean (range) over data seeds 0, 1, 2. "77 other classes": the base detector's classes, which fine-tuning forgets.

## D_dev

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| Experiment A's recipe | 3 | 37.5 (36.4 … 38.2) | 42.5 (41.2 … 44.4) | 52.0 (50.9 … 52.7) | 17.9 (16.7 … 19.8) | 7.7 (7.4 … 8.1) |
| the agent's recipe | 3 | 37.9 (36.9 … 38.4) | 42.6 (41.2 … 43.4) | 51.4 (50.2 … 52.8) | 19.6 (18.7 … 20.9) | 9.0 (8.5 … 9.6) |

Paired change, same data seed:

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| agent's - A's | 3 | +0.4 (+0.3 … +0.5) | +0.0 (-1.0 … +1.1) | -0.5 (-1.5 … +0.5) | +1.7 (+1.1 … +2.0) | +1.2 (+0.8 … +1.6) |

## D_test

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| Experiment A's recipe | 3 | 31.8 (30.7 … 32.4) | 35.9 (34.5 … 37.2) | 43.0 (42.4 … 44.0) | 16.5 (15.1 … 18.5) | 6.7 (6.5 … 6.9) |
| the agent's recipe | 3 | 34.4 (33.0 … 35.3) | 39.4 (37.3 … 40.6) | 45.7 (45.3 … 46.2) | 18.2 (16.1 … 19.4) | 7.9 (7.8 … 8.1) |

Paired change, same data seed:

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| agent's - A's | 3 | +2.6 (+2.3 … +2.9) | +3.5 (+2.7 … +4.4) | +2.8 (+2.2 … +3.3) | +1.7 (+0.8 … +3.1) | +1.3 (+1.0 … +1.5) |

## D_test2

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| Experiment A's recipe | 3 | 36.6 (36.4 … 37.1) | 42.3 (42.1 … 42.7) | 53.9 (53.3 … 54.2) | 13.6 (13.0 … 14.4) | 6.7 (6.4 … 6.9) |
| the agent's recipe | 3 | 37.5 (37.2 … 37.7) | 43.6 (42.8 … 44.3) | 54.5 (54.2 … 55.0) | 14.3 (13.6 … 15.1) | 7.9 (7.7 … 8.2) |

Paired change, same data seed:

| recipe | seeds | targets | fire hydrant | stop sign | parking meter | 77 other classes |
|---|---|---|---|---|---|---|
| agent's - A's | 3 | +0.8 (+0.6 … +1.1) | +1.2 (+0.8 … +2.0) | +0.6 (+0.3 … +0.8) | +0.6 (+0.5 … +0.8) | +1.2 (+1.0 … +1.4) |
