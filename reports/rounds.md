# The data agent in rounds

Each agent improved the start model (50 real images per class + S) in rounds: look at D_dev's failures, generate at most 30 images, train at training seed 0 (on everything kept so far, unless the agent names the sets). After each round it saw the new model on D_val, a second split it never sees images of, and the stop rule: a round that adds less than +1.5 AP on D_val and cuts its false alarms by less than 3 points is the last. At most 5 rounds (150 images). c1, c2: Claude Code sessions; q1 to q5: Qwen3.5-9B running locally. w1 to w4: workflow mode, in which fixed code ([workflow.py](../src/agentic_synth/improve/workflow.py)) calls the tools in this order and Qwen3.5-9B only writes each round's image sets. c1 to q2 used the image check v1, q3 to q5 and w1 to w4 the check v2 ([check.md](check.md)). q4 and w3 used the same generation seeds, and so did q5 and w4; q3 and w1 did too, both on the default seed base, 900. The submitted image sets were retrained on data seeds 1 and 2 and scored on D_test, as in [improve.md](improve.md).

Data seed 0 scores a model the run did not pick: its submitted image sets trained again at training seed 1, against the control and the hand-made look-alikes at that training seed. A training at the submitted model's own seeds can repeat that model to the last digit, as b6's did. q1 submitted no image set, and its model is the start set's at training seed 1. The start set's row is at training seed 0 on every data seed.

## c1 (Claude Code, Opus 5.5)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03 | 56.5 | 13.5% | 53.9 | 14.5% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06 | 59.7 | 15.4% | 55.9 | 14.0% | not met |
| 3 | t03 | g01, g02, g03, g04, g05, g06, g07, g08, g09 | 61.6 | 12.5% | 57.7 | 8.5% | not met |
| 4 | t04 | g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11 | 64.8 | 16.3% | 58.1 | 10.5% | met |

Submitted t03 (sets: g01, g02, g03, g04, g05, g06, g07, g08, g09); 120 images, 4 rounds. Its report: [rounds_c1_report.md](rounds_c1_report.md).

Image sets (kept of asked for): g01 red panda, no box 11/14; g02 raccoon, no box 9/9; g03 skunk, no box 7/7; g04 bear 12/14; g05 panda 9/9; g06 bear 7/7; g07 bear 8/8; g08 panda 8/8; g09 animal, no box 5/14; g10 bear 16/16; g11 panda 14/14.

## c2 (Claude Code, Opus 5.5)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03, g04 | 54.3 | 12.5% | 55.3 | 13.0% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06 | 62.5 | 12.5% | 54.9 | 15.0% | met |

Submitted t01 (sets: g01, g02, g03, g04); 60 images, 2 rounds. Its report: [rounds_c2_report.md](rounds_c2_report.md).

Image sets (kept of asked for): g01 red panda, no box 6/10; g02 raccoon, no box 7/7; g03 skunk, no box 5/5; g04 animal, no box 1/8; g05 bear 18/18; g06 panda 12/12.

## q1 (Qwen3.5-9B, local)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02 | 54.5 | 22.1% | 53.0 | 19.5% | not met |
| 2 | t02 | g03, g04 | 53.4 | 20.2% | 52.1 | 23.0% | met |

Submitted start1 (sets: none); 60 images, 2 rounds. Its report: [rounds_q1_report.md](rounds_q1_report.md).

Image sets (kept of asked for): g01 bear 15/15; g02 panda 15/15; g03 bear 20/20; g04 panda 10/10.

Model steps: 27; the run took 1.28 h and ended by: submitted.

## q2 (Qwen3.5-9B, local)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02 | 57.4 | 20.2% | 50.9 | 19.5% | not met |
| 2 | t02 | g03 | 57.1 | 16.3% | 54.5 | 16.5% | not met |
| 3 | t03 | g04, g05 | 53.7 | 23.1% | 52.6 | 20.0% | met |

Submitted t02 (sets: g03); 75 images, 3 rounds. Its report: [rounds_q2_report.md](rounds_q2_report.md).

Image sets (kept of asked for): g01 panda 15/15; g02 bear 15/15; g03 red panda, no box 14/15; g04 bear 15/15; g05 bear 15/15.

Model steps: 29; the run took 1.64 h and ended by: submitted.

## q3 (Qwen3.5-9B, local)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02 | 58.1 | 16.3% | 56.0 | 15.5% | not met |
| 2 | t02 | g01, g02, g03 | 59.6 | 23.1% | 55.4 | 20.0% | met |

Submitted t01 (sets: g01, g02); 40 images, 2 rounds. Its report: [rounds_q3_report.md](rounds_q3_report.md).

Image sets (kept of asked for): g01 panda 15/15; g02 raccoon, no box 10/10; g03 bear 15/15.

Model steps: 25; the run took 0.97 h and ended by: submitted.

## q4 (Qwen3.5-9B, local)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01 | 56.2 | 14.4% | 54.1 | 17.5% | not met |
| 2 | t02 | g01, g02 | 56.0 | 11.5% | 53.8 | 17.0% | met |

Submitted t01 (sets: g01); 60 images, 2 rounds. Its report: [rounds_q4_report.md](rounds_q4_report.md).

Image sets (kept of asked for): g01 red panda, no box 30/30; g02 bear 30/30.

Model steps: 23; the run took 1.21 h and ended by: submitted.

## q5 (Qwen3.5-9B, local)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02 | 55.0 | 19.2% | 53.2 | 20.0% | met |

Submitted t01 (sets: g01, g02); 30 images, 1 rounds. Its report: [rounds_q5_report.md](rounds_q5_report.md).

Image sets (kept of asked for): g01 bear 15/15; g02 panda 15/15.

Model steps: 17; the run took 0.71 h and ended by: submitted.

## w1 (workflow mode, Qwen3.5-9B plans)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03, g04, g05, g06, g07 | 53.4 | 16.3% | 54.9 | 13.5% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11, g12, g13 | 59.0 | 12.5% | 57.0 | 11.5% | not met |
| 3 | t03 | g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11, g12, g13, g14, g15, g16, g17, g18, g19, g20, g21 | 57.4 | 17.3% | 54.8 | 13.5% | met |

Submitted t02 (sets: g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11, g12, g13); 83 images, 3 rounds.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 3 rounds. Submitted t02: round 2: the fewest D_val false alarms (11.5%) among the rounds within 1 AP of start0 on D_val (AP 57.0)."

Planner answers: 5 for 3 rounds (2 sent back by the plan check); the run took 1.8 h.

Image sets (kept of asked for): g01 red panda, no box 5/5; g02 raccoon, no box 5/5; g03 bear 5/5; g04 panda 5/5; g05 skunk, no box 3/3; g06 dog, no box 3/3; g07 teddy bear, no box 3/3; g08 red panda, no box 5/5; g09 skunk, no box 5/5; g10 raccoon, no box 5/5; g11 teddy bear, no box 5/5; g12 bear 5/5; g13 panda 5/5; g14 red panda, no box 3/3; g15 raccoon, no box 3/3; g16 skunk, no box 3/3; g17 cattle, no box 3/3; g18 teddy bear, no box 3/3; g19 bear 3/3; g20 panda 3/3; g21 panda 3/3.

## w2 (workflow mode, Qwen3.5-9B plans)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03 | 59.1 | 20.2% | 54.6 | 14.5% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06, g07 | 60.7 | 16.3% | 55.8 | 17.0% | met |

Submitted t01 (sets: g01, g02, g03); 58 images, 2 rounds.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 2 rounds. Submitted t01: round 1: the fewest D_val false alarms (14.5%) among the rounds within 1 AP of start0 on D_val (AP 54.6)."

Planner answers: 2 for 2 rounds (0 sent back by the plan check); the run took 1.1 h.

Image sets (kept of asked for): g01 red panda, no box 10/10; g02 raccoon, no box 10/10; g03 bear 10/10; g04 bear 7/7; g05 panda 7/7; g06 panda 7/7; g07 red panda, no box 7/7.

## w3 (workflow mode, Qwen3.5-9B plans)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03 | 55.0 | 12.5% | 51.3 | 16.5% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06, g07, g08 | 56.4 | 18.3% | 52.3 | 12.5% | not met |
| 3 | t03 | g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11 | 58.6 | 17.3% | 55.4 | 14.0% | not met |
| 4 | t04 | g01, g02, g03, g04, g05, g06, g07, g08, g09, g10, g11, g12, g13, g14, g15, g16 | 56.6 | 11.5% | 55.1 | 15.0% | met |

Submitted t02 (sets: g01, g02, g03, g04, g05, g06, g07, g08); 113 images, 4 rounds.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 4 rounds. Submitted t02: round 2: the fewest D_val false alarms (12.5%) among the rounds within 1 AP of start0 on D_val (AP 52.3)."

Planner answers: 5 for 4 rounds (1 sent back by the plan check); the run took 2.3 h.

Image sets (kept of asked for): g01 red panda/raccoon/skunk/dog/cattle/cat/squirrel/fox/wolf/rabbit/bird/otter/teddy bear, no box 15/15; g02 bear 10/10; g03 panda 5/5; g04 red panda, no box 5/5; g05 skunk, no box 5/5; g06 raccoon, no box 5/5; g07 bear 5/5; g08 panda 5/5; g09 red panda, no box 9/10; g10 skunk, no box 10/10; g11 bear 10/10; g12 bear 8/8; g13 panda 8/8; g14 skunk, no box 4/4; g15 raccoon, no box 4/4; g16 teddy bear, no box 4/4.

## w4 (workflow mode, Qwen3.5-9B plans)

| round | model | image sets | D_dev AP | D_dev false alarms | D_val AP | D_val false alarms | stop rule |
|---|---|---|---|---|---|---|---|
| 0 | start0 | | 53.6 | 25.0% | 52.3 | 22.5% | |
| 1 | t01 | g01, g02, g03 | 56.1 | 14.4% | 54.4 | 16.0% | not met |
| 2 | t02 | g01, g02, g03, g04, g05, g06 | 56.0 | 12.5% | 55.2 | 14.0% | met |

Submitted t02 (sets: g01, g02, g03, g04, g05, g06); 60 images, 2 rounds.

The workflow's note: "Workflow mode: a fixed loop; Qwen3.5-9B wrote each round's image sets. 2 rounds. Submitted t02: round 2: the fewest D_val false alarms (14.0%) among the rounds within 1 AP of start0 on D_val (AP 55.2)."

Planner answers: 3 for 2 rounds (1 sent back by the plan check); the run took 1.2 h.

Image sets (kept of asked for): g01 red panda, no box 10/10; g02 raccoon, no box 10/10; g03 bear 10/10; g04 skunk, no box 10/10; g05 red panda, no box 10/10; g06 bear 10/10.

## D_val against D_test, round by round

Every round's model of c1, c2, q1 and q2 (data seed 0) scored on D_test after the runs ended; the agents never saw these numbers. A change counts as agreeing when D_val and D_test move the same way from the previous round's model.

| agent | round | model | D_val AP | D_test AP | D_val false alarms | D_test false alarms |
|---|---|---|---|---|---|---|
| c1 | 0 | start0 | 52.3 | 50.9 | 22.5% | 34.8% |
| c1 | 1 | t01 | 53.9 | 56.5 | 14.5% | 20.1% |
| c1 | 2 | t02 | 55.9 | 57.5 | 14.0% | 24.5% |
| c1 | 3 | t03 | 57.7 | 59.5 | 8.5% | 20.9% |
| c1 | 4 | t04 | 58.1 | 59.3 | 10.5% | 23.6% |
| c2 | 0 | start0 | 52.3 | 50.9 | 22.5% | 34.8% |
| c2 | 1 | t01 | 55.3 | 54.5 | 13.0% | 20.1% |
| c2 | 2 | t02 | 54.9 | 58.6 | 15.0% | 24.8% |
| q1 | 0 | start0 | 52.3 | 50.9 | 22.5% | 34.8% |
| q1 | 1 | t01 | 53.0 | 52.9 | 19.5% | 29.5% |
| q1 | 2 | t02 | 52.1 | 51.2 | 23.0% | 32.4% |
| q2 | 0 | start0 | 52.3 | 50.9 | 22.5% | 34.8% |
| q2 | 1 | t01 | 50.9 | 53.2 | 19.5% | 31.6% |
| q2 | 2 | t02 | 54.5 | 54.3 | 16.5% | 21.8% |
| q2 | 3 | t03 | 52.6 | 50.8 | 20.0% | 27.1% |

- Round-to-round changes with the same sign on D_val and D_test: AP 8 of 11; false alarms 10 of 11.
- Of the changes at least as large as the stop rule's (D_val AP +/-1.5, false alarms +/-3 points): AP 6 of 6; false alarms 8 of 8.
- c1 submitted t03; its best round on D_test AP: t03.
- c2 submitted t01; its best round on D_test AP: t02.
- q1 submitted start1; its best round on D_test AP: t01.
- q2 submitted t02; its best round on D_test AP: t02.

## D_test, data seeds 0, 1, 2 (mean, range)

| training set | seeds | AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|
| start set (real50 + S) | 3 | 52.2 (50.9 to 54.6) | 30.8 (23.3 to 34.8) | 22.2 (21.0 to 23.7) |
| + 136 more bears and pandas (control) | 3 | 56.0 (55.3 to 57.1) | 32.4 (30.7 to 34.5) | 19.8 (17.5 to 21.6) |
| + 136 hand-made look-alikes | 3 | 56.2 (54.7 to 57.4) | 21.3 (19.2 to 23.0) | 20.0 (18.9 to 21.6) |
| 150 images, free use: a1 (Claude Code, Opus 5.5) | 3 | 58.4 (57.5 to 58.9) | 23.2 (20.1 to 26.0) | 18.7 (16.5 to 19.9) |
| 150 images, free use: a2 (Claude Code, Opus 5.5) | 3 | 60.0 (59.7 to 60.4) | 25.9 (22.4 to 28.0) | 17.8 (16.8 to 19.2) |
| 150 images, free use: q1 (Qwen3.5-9B, local) | 3 | 54.1 (51.9 to 55.4) | 29.6 (26.8 to 33.0) | 21.3 (18.6 to 23.7) |
| 150 images, free use: q2 (Qwen3.5-9B, local) | 3 | 57.0 (55.5 to 58.6) | 23.3 (19.2 to 25.7) | 20.7 (19.6 to 21.3) |
| in rounds: c1 (Claude Code, Opus 5.5) | 3 | 58.9 (58.6 to 59.4) | 21.9 (20.1 to 24.5) | 18.3 (17.5 to 18.9) |
| in rounds: c2 (Claude Code, Opus 5.5) | 3 | 55.6 (54.2 to 58.0) | 21.4 (19.2 to 24.8) | 20.2 (18.2 to 21.3) |
| in rounds: q1 (Qwen3.5-9B, local) | 3 | 53.9 (51.8 to 55.1) | 31.3 (26.8 to 33.6) | 21.0 (18.9 to 22.3) |
| in rounds: q2 (Qwen3.5-9B, local) | 3 | 55.1 (53.1 to 56.6) | 28.1 (25.7 to 30.1) | 19.9 (19.2 to 20.6) |
| in rounds: q3 (Qwen3.5-9B, local, check v2) | 3 | 53.5 (52.1 to 55.6) | 24.5 (19.5 to 29.2) | 21.8 (19.2 to 24.1) |
| in rounds: q4 (Qwen3.5-9B, local, check v2) | 3 | 56.1 (54.0 to 57.3) | 22.0 (20.4 to 25.1) | 20.6 (18.9 to 21.6) |
| in rounds: q5 (Qwen3.5-9B, local, check v2) | 3 | 53.2 (49.6 to 56.4) | 29.4 (26.0 to 33.3) | 20.6 (17.2 to 23.0) |
| in rounds: w1 (workflow mode, Qwen3.5-9B plans, check v2) | 3 | 55.6 (54.9 to 56.3) | 18.3 (14.2 to 21.2) | 22.0 (20.6 to 23.0) |
| in rounds: w2 (workflow mode, Qwen3.5-9B plans, check v2) | 3 | 55.2 (52.5 to 58.3) | 20.3 (17.4 to 21.8) | 21.8 (20.3 to 24.4) |
| in rounds: w3 (workflow mode, Qwen3.5-9B plans, check v2) | 3 | 55.6 (53.9 to 57.9) | 24.1 (23.9 to 24.5) | 20.4 (19.6 to 21.0) |
| in rounds: w4 (workflow mode, Qwen3.5-9B plans, check v2) | 3 | 56.4 (55.3 to 57.1) | 21.5 (15.0 to 27.7) | 21.2 (19.2 to 22.7) |

- **c1: success** by the rule fixed before the runs. Against the control: false alarms -10.4 (-13.3 to -6.2), AP +2.9.
- **c2: success** by the rule fixed before the runs. Against the control: false alarms -10.9 (-15.3 to -5.9), AP -0.4.
- **q1: no success** by the rule fixed before the runs. Against the control: false alarms -1.1 (-5.0 to +2.9), AP -2.1.
- **q2: success** by the rule fixed before the runs. Against the control: false alarms -4.2 (-8.8 to -1.8), AP -1.0.
- **q3: no success** by the rule fixed before the runs. Against the control: false alarms -7.9 (-12.4 to -1.5), AP -2.6.
- **q4: success** by the rule fixed before the runs. Against the control: false alarms -10.3 (-14.2 to -5.6), AP +0.0.
- **q5: no success** by the rule fixed before the runs. Against the control: false alarms -2.9 (-5.9 to +2.7), AP -2.9.
- **w1: success** by the rule fixed before the runs. Against the control: false alarms -14.1 (-17.7 to -9.4), AP -0.5.
- **w2: success** by the rule fixed before the runs. Against the control: false alarms -12.1 (-14.5 to -8.8), AP -0.8.
- **w3: success** by the rule fixed before the runs. Against the control: false alarms -8.3 (-10.0 to -6.8), AP -0.5.
- **w4: success** by the rule fixed before the runs. Against the control: false alarms -10.8 (-19.5 to -2.9), AP +0.3.
