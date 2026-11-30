# The data agent on Experiment B

Each agent (a1, a2: fresh Claude Code sessions; q1, q2: Qwen3.5-9B running locally with the same task, prompt and tools) improved the start model (50 real images per class + the synthetic set S) through the asd-improve MCP tools. It saw D_dev only and had 150 generated images and 4 trainings. Its submitted image sets were then added to the start set of data seeds 1 and 2 and trained again. D_test, AP50-95 x 100; look-alikes: the share of D_test images without a bear or panda that get a detection at confidence 0.25.

## a1 (Claude Code, Opus 5.5)

| job | what | result | note |
|---|---|---|---|
| g01 | generate 60 animal (free) | 21 kept | Broad hard negatives: furry mammals that look like bears or pandas (red panda, raccoon, skunk, mustelids, black-and-white primates, big fluf |
| g02 | generate 45 bear (free) | 45 kept | Bears of all species with many large, frame-filling and partly cut-off views. Most D_dev misses are large bears (close-up heads, bears filli |
| g03 | generate 25 panda (free) | 25 kept | Giant pandas with many large and close views, partly hidden by bamboo, lying, climbing, several pandas. D_dev panda misses are a face close- |
| g04 | generate 20 animal (free) | 7 kept | Negatives aimed at the pattern behind t01's false alarms: black-and-white animals called 'panda' and dark brown furry animals called 'bear'. |
| t01 | train start + g01, g02, g03, seed 0 | D_dev AP 64.2, false alarms 19.2% | Main bet: broad hard negatives (g01, 21 kept) + bears with many large/close views (g02, 45) + pandas likewise (g03, 25). Seed 0, compare wit |
| t02 | train start + g01, g02, g03, g04, seed 0 | D_dev AP 60.5, false alarms 20.2% | Candidate final set: t01's sets + g04 (7 black-and-white / furry negatives). Seed 0, compare with t01 and start0. |
| t03 | train start + g01, g02, g03, g04, seed 1 | D_dev AP 64.1, false alarms 15.4% | Candidate final set (same as t02) on training seed 1, to pair with start1 and check the gain holds across seeds. |
| t04 | train start + g02, g03, seed 1 | D_dev AP 58.5, false alarms 31.7% | Ablation: positives only (g02 bears, g03 pandas), without the negative sets g01/g04. Seed 1 to sit next to t03. Shows whether the 28 kept ne |

Submitted t03 (sets: g01, g02, g03, g04); 150 images and 4 trainings used; 38 tool calls. Its report: [improve_a1_report.md](improve_a1_report.md).

## a2 (Claude Code, Opus 5.5)

| job | what | result | note |
|---|---|---|---|
| g01 | generate 54 look-alike animal (free) | 18 kept | Hard negatives (no box): animals that look like bears or pandas, which start0/start1 fire on (red panda 53-71% FA, raccoon, skunk, lemurs, w |
| g02 | generate 48 bear (free) | 48 kept | Bear positives aimed at the kinds of misses seen on start0/start1 (polar bears, frame-filling close-ups, bears lying/swimming/in water, part |
| g03 | generate 40 panda (free) | 40 kept | Giant panda positives aimed at the kinds of misses seen on start0/start1 (frame-filling close-ups at odd angles, pandas half hidden by bambo |
| g04 | generate 8 bear (free) | 8 kept | Last 8 images: overlapping multi-bear scenes (mother with cubs, pairs touching), which every model so far (start0, start1, t01) misses, main |
| t01 | train start + g01, g02, g03, seed 0 | D_dev AP 61.4, false alarms 21.2% | All sets: g01 hard negatives (18 kept: raccoon, skunk, ring-tailed lemur, wolf, beaver, capybara, red panda from behind) + g02 broad bears ( |
| t02 | train start + g01, g02, g03, seed 1 | D_dev AP 63.3, false alarms 18.3% | Replicate of t01 with training seed 1, to check that t01's +5..8 AP over start0/start1 is not a lucky seed (compare t01 vs start0 and t02 vs |
| t03 | train start + g01, g02, g03, g04, seed 0 | D_dev AP 60.5, false alarms 24.0% | Full candidate: g01+g02+g03 plus g04 (8 overlapping multi-bear images). Seed 0, compare with t01 (same sets minus g04, seed 0) and start0. |
| t04 | train start + g01, g02, g03, g04, seed 1 | D_dev AP 64.1, false alarms 20.2% | Full candidate g01+g02+g03+g04 at seed 1, so both candidate sets ({g01,g02,g03}: t01,t02; +g04: t03,t04) have two seeds; compare with t02 an |

Submitted t04 (sets: g01, g02, g03, g04); 150 images and 4 trainings used; 46 tool calls. Its report: [improve_a2_report.md](improve_a2_report.md).

## q1 (Qwen3.5-9B, local)

| job | what | result | note |
|---|---|---|---|
| g01 | generate 60 red panda (free) | 0 kept | Negative images of red pandas to help distinguish from pandas |
| g02 | generate 60 panda (free) | 0 kept | Diverse panda images with various scenes and poses |
| g03 | generate 30 raccoon (free) | 0 kept | Negative images for red panda - raccoons are in the false alarm list |

Submitted start1 (sets: none); 150 images and 0 trainings used; 18 tool calls. Its report: [improve_q1_report.md](improve_q1_report.md).

Model steps: 19 (0.2 h of the model's own time, 14156 output tokens); the run took 1.1 h and ended by: submitted.

## q2 (Qwen3.5-9B, local)

| job | what | result | note |
|---|---|---|---|
| g01 | generate 60 bear (free) | 60 kept |  |
| g02 | generate 60 panda (free) | 60 kept |  |
| g03 | generate 30 red panda (free) | 28 kept |  |
| t01 | train start + g01, g02, g03, seed 0 | D_dev AP 59.4, false alarms 17.3% | Added 60 bear, 60 panda, and 28 red panda negative examples to reduce false alarms |
| t02 | train start + g01, g02, g03, seed 0 | D_dev AP 60.9, false alarms 16.3% | t02: same data as t01, different seed |
| t03 | train start + g01, g02, g03, seed 0 | D_dev AP 59.7, false alarms 17.3% | t03: same data as t01, seed 1 |

Submitted t02 (sets: g01, g02, g03); 150 images and 3 trainings used; 37 tool calls. Its report: [improve_q2_report.md](improve_q2_report.md).

Model steps: 38 (0.4 h of the model's own time, 20315 output tokens); the run took 2.11 h and ended by: submitted.

## D_test, data seeds 0, 1, 2 (mean, range)

| training set | seeds | AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|
| start set (real50 + S) | 3 | 52.2 (50.9 to 54.6) | 30.8 (23.3 to 34.8) | 22.2 (21.0 to 23.7) |
| + 136 more bears and pandas (control) | 3 | 56.0 (55.2 to 57.1) | 31.5 (30.7 to 31.9) | 21.3 (20.3 to 22.0) |
| + 136 hand-made look-alikes | 3 | 56.1 (54.7 to 56.9) | 20.4 (19.2 to 21.8) | 20.5 (18.9 to 21.6) |
| agent a1 (Claude Code, Opus 5.5) | 3 | 58.2 (56.7 to 58.9) | 21.8 (19.5 to 26.0) | 19.2 (16.5 to 21.3) |
| agent a2 (Claude Code, Opus 5.5) | 3 | 59.6 (59.4 to 59.8) | 26.3 (22.4 to 28.3) | 17.4 (16.2 to 19.2) |
| agent q1 (Qwen3.5-9B, local) | 3 | 54.1 (51.9 to 55.4) | 29.6 (26.8 to 33.0) | 21.3 (18.6 to 23.7) |
| agent q2 (Qwen3.5-9B, local) | 3 | 58.0 (57.0 to 58.6) | 22.7 (19.2 to 25.7) | 21.6 (19.6 to 24.1) |

Pre-registered success: fewer look-alike false alarms than the control on average and on at least 2 of 3 data seeds, with mean AP at most 1 point below the control's.

- **a1: success** by the rule fixed before the runs. Against the control: false alarms -9.6 (-12.4 to -4.7), AP +2.1.
- **a2: success** by the rule fixed before the runs. Against the control: false alarms -5.2 (-9.4 to -2.7), AP +3.6.
- **q1: no success** by the rule fixed before the runs. Against the control: false alarms -1.9 (-5.0 to +2.4), AP -2.0.
- **q2: success** by the rule fixed before the runs. Against the control: false alarms -8.8 (-12.7 to -5.0), AP +2.0.

## Training seed check

The start set and the control were trained at training seed 0. An agent's D_test result uses the training seed of the model it submitted, and so do the verdicts above: a1 and a2 submitted models trained at seed 1. Their sets at seed 0 follow, with the same rule.

- The start set alone at training seed 1 (q1 submitted start1, no sets): AP 54.1 (51.9 to 55.4), against 52.2 (50.9 to 54.6) at seed 0: +1.8 (+0.2 to +4.1) from the training seed alone.
- a1's sets at training seed 0, against the control (seed 0): false alarms -9.4 (-13.9 to -6.2), AP +1.9 (+0.2 to +3.1): success by the rule.
- a2's sets at training seed 0, against the control (seed 0): false alarms -4.7 (-6.2 to -3.2), AP +4.1 (+2.7 to +5.2): success by the rule.

| training set | seeds | AP | look-alikes with a detection, % | missed, % |
|---|---|---|---|---|
| agent a1's sets, training seed 0 | 3 | 57.9 (57.3 to 58.9) | 22.0 (18.0 to 24.5) | 19.7 (18.9 to 20.6) |
| agent a2's sets, training seed 0 | 3 | 60.1 (59.8 to 60.4) | 26.7 (25.7 to 27.4) | 17.5 (17.2 to 17.9) |

Same inputs, different results (D_dev, data seed 0):

- q2: t01, t02, t03 had the same sets and training seed; D_dev AP 59.4, 60.9, 59.7.
