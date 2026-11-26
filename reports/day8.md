# Day 8: D_test2, the targeting test, data seeds and replay

Target-mean AP50-95 gain over the real-only baseline with the same real images, in points; mean (range) over three trainings where there are three. D_test2: 2853 unused train2017 images with a target (fire hydrant 1393, stop sign 1470, parking meter 626 objects) + 10000 without; D_test (val2017) has 101 / 75 / 60.

## 1. Does D_test2 rank the models like the other splits?

Spearman rank correlation of the gains over 38 synthetic-data models (N = 20, 50, 100; every one with D_test numbers), and the mean absolute difference.

| split | vs D_test2: Spearman | mean abs. difference | vs D_test: Spearman |
|---|---|---|---|
| dev (38) | 0.93 | 1.1 | 0.80 |
| dev_neg5000 (36) | 0.85 | 0.9 | 0.82 |
| test (38) | 0.82 | 1.4 | - |

| model | D_test | D_test2 |
|---|---|---|
| untargeted_d1 | +8.8 | +7.7 |
| v3_d1 | +6.7 | +6.8 |
| all_s1 | +6.6 | +6.8 |
| untargeted_t2 | +4.7 | +6.7 |
| v3_t2 | +5.1 | +6.4 |
| v3 | +4.2 | +6.2 |
| untargeted_t0 | +5.4 | +6.2 |
| v3_t1 | +3.3 | +6.0 |
| pool_plus_claude | +5.1 | +6.0 |
| untargeted_d2 | +8.3 | +5.9 |
| all_s0 | +4.7 | +5.9 |
| untargeted_t1 | +6.2 | +5.7 |
| synth_n20_s0_b31c40 | +3.8 | +5.6 |
| unjudged | +5.0 | +5.4 |
| all_s2 | +7.2 | +5.4 |
| static_57_t1 | +3.7 | +5.4 |
| synth_n20_s0_e1eae3 | +4.0 | +5.4 |
| static_57_t2 | +3.3 | +5.3 |
| all_s0_t1 | +5.7 | +5.3 |
| all_s0_t2 | +6.0 | +5.2 |
| v3_d2 | +6.1 | +5.0 |
| static_48 | +4.8 | +4.5 |
| static_57 | +4.8 | +4.3 |
| mode_free | +0.8 | +4.2 |
| static_57_s1 | +3.2 | +4.0 |
| static_57_s2 | +2.5 | +3.8 |
| mode_insert | +1.8 | +3.3 |
| static_32 | +3.0 | +3.3 |
| all_n50 | +1.6 | +2.6 |
| mode_layout | -0.6 | +2.3 |
| synth_n20_s0_6e2668 | +1.0 | +2.0 |
| claude_final_t2 | -0.3 | +2.0 |
| claude_final | -0.1 | +1.7 |
| synth_n20_s0_364b3e | -0.3 | +1.6 |
| claude_final_t1 | -1.0 | +1.2 |
| qwen_1 | -2.5 | +1.1 |
| all_n100 | +0.2 | +1.1 |
| qwen_2 | -1.9 | +0.2 |

Real-only baselines, target mean AP50-95 (%):

| N | seed | D_dev | D_test | D_test2 | fire hydrant | stop sign | parking meter (D_test2) |
|---|---|---|---|---|---|---|---|
| 20 | 0 | 31.7 | 26.0 | 30.5 | 31.3 | 50.1 | 10.1 |
| 20 | 1 | 27.6 | 25.8 | 29.6 | 31.8 | 46.9 | 10.0 |
| 20 | 2 | 31.8 | 25.1 | 31.7 | 33.4 | 49.0 | 12.6 |
| 50 | 0 | 37.7 | 32.8 | 36.2 | 38.9 | 54.3 | 15.5 |
| 50 | 1 | 35.3 | 33.5 | 36.0 | 38.8 | 51.2 | 18.2 |
| 50 | 2 | 36.2 | 33.7 | 36.0 | 38.6 | 54.9 | 14.6 |
| 100 | 0 | 41.9 | 34.5 | 39.7 | 44.9 | 55.8 | 18.3 |
| 100 | 1 | 39.0 | 35.1 | 39.3 | 43.0 | 53.9 | 20.9 |
| 100 | 2 | 39.3 | 36.4 | 39.0 | 43.4 | 55.9 | 17.6 |

## 2. Training seeds: the same images, three trainings

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| static pool (136) | +6.1 (+6.1 to +6.2) | +5.3 (+5.2 to +5.3) | +5.5 (+4.7 to +6.0) | +5.5 (+5.2 to +5.9) |
| pool + v3's 82 (218) | +7.8 (+7.5 to +8.1) | +7.0 (+6.3 to +8.0) | +4.2 (+3.3 to +5.1) | +6.2 (+6.0 to +6.4) |
| pool + 78 template images (214) | +6.4 (+5.6 to +6.9) | +5.6 (+5.3 to +6.0) | +5.4 (+4.7 to +6.2) | +6.2 (+5.7 to +6.7) |
| Claude Code's 57 | +3.6 (+3.4 to +3.8) | +2.7 (+2.6 to +3.0) | -0.5 (-1.0 to -0.1) | +1.6 (+1.2 to +2.0) |
| random 57 of the pool | +5.3 (+4.8 to +5.8) | +5.9 (+5.5 to +6.3) | +4.0 (+3.3 to +4.8) | +5.0 (+4.3 to +5.4) |

Range width (max - min) in points:

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| static pool (136) | 0.2 | 0.1 | 1.4 | 0.7 |
| pool + v3's 82 (218) | 0.6 | 1.8 | 1.8 | 0.4 |
| pool + 78 template images (214) | 1.2 | 0.7 | 1.4 | 0.9 |
| Claude Code's 57 | 0.4 | 0.4 | 0.9 | 0.8 |
| random 57 of the pool | 1.0 | 0.8 | 1.4 | 1.0 |

## 3. The headline comparisons on D_test2

Data seeds 0, 1, 2 (different real images; each against its own baseline):

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| static pool (136) | +7.1 (+6.1 to +8.8) | +6.7 (+5.2 to +8.7) | +6.1 (+4.7 to +7.2) | +6.0 (+5.4 to +6.8) |
| pool + v3's 82 (218) | +7.8 (+6.8 to +9.2) | +7.4 (+6.3 to +9.3) | +5.7 (+4.2 to +6.7) | +6.0 (+5.0 to +6.8) |
| pool + 78 template images (214) | +7.9 (+6.6 to +9.4) | +7.4 (+5.3 to +8.8) | +7.5 (+5.4 to +8.8) | +6.6 (+5.9 to +7.7) |

N = 50 and 100 (data seed 0, the 136 pool images):

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| all_n50 | +2.5 | - | +1.6 | +2.6 |
| all_n100 | +0.8 | - | +0.2 | +1.1 |

Each agent's final images against random samples of the pool of the same size (Claude Code: train seeds 0-2 against samples 0-2):

| agent | split | agent | random sample | difference |
|---|---|---|---|---|
| Qwen3.5-9B | dev | +1.3 | +4.0 | -2.7 |
| Qwen3.5-9B | dev_neg5000 | +0.3 | +4.6 | -4.2 |
| Qwen3.5-9B | test | -2.5 | +4.8 | -7.3 |
| Qwen3.5-9B | test2 | +1.1 | +4.5 | -3.3 |
| Qwen3.5-9B + playbook | dev | +0.7 | +4.8 | -4.2 |
| Qwen3.5-9B + playbook | dev_neg5000 | +0.2 | +5.0 | -4.8 |
| Qwen3.5-9B + playbook | test | -1.9 | +3.0 | -4.9 |
| Qwen3.5-9B + playbook | test2 | +0.2 | +3.3 | -3.2 |
| Claude Code (57) | dev | +3.6 (+3.4 to +3.8) | +4.7 (+3.8 to +5.3) | -1.1 |
| Claude Code (57) | dev_neg5000 | +2.7 (+2.6 to +3.0) | +5.3 (+4.4 to +6.3) | -2.6 |
| Claude Code (57) | test | -0.5 (-1.0 to -0.1) | +3.5 (+2.5 to +4.8) | -4.0 |
| Claude Code (57) | test2 | +1.6 (+1.2 to +2.0) | +4.0 (+3.8 to +4.3) | -2.4 |

Judge on and off, generation modes (N = 20, data seed 0, train seed 0):

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| all_s0 | +6.1 | +5.2 | +4.7 | +5.9 |
| unjudged | +6.5 | +6.2 | +5.0 | +5.4 |
| mode_free | +5.7 | +3.8 | +0.8 | +4.2 |
| mode_layout | +4.0 | +4.0 | -0.6 | +2.3 |
| mode_insert | +3.5 | +4.7 | +1.8 | +3.3 |
| pool_plus_claude | +6.6 | +6.0 | +5.1 | +6.0 |

## 4. The targeting test

v3 aimed its 82 images at the pool model's failures: parking meter 32 and stop sign 26 (free), fire hydrant 24 (layout). The control: template prompts in the same modes, judged, then as many per class as v3 had passed (parking meter had only 28, so 78 images). Per class, mean over train seeds 0-2 (data seed 0):

| class | split | static pool | + v3's 82 | + 78 template |
|---|---|---|---|---|
| fire hydrant | dev | +11.6 (+10.4 to +12.9) | +13.8 (+13.4 to +14.1) | +11.2 (+10.4 to +12.6) |
| fire hydrant | dev_neg5000 | +10.1 (+9.1 to +12.0) | +12.5 (+11.2 to +14.4) | +10.0 (+8.5 to +11.9) |
| fire hydrant | test | +10.3 (+9.8 to +10.8) | +9.0 (+6.0 to +10.8) | +10.8 (+10.1 to +12.1) |
| fire hydrant | test2 | +10.2 (+9.4 to +10.8) | +11.2 (+11.2 to +11.3) | +10.9 (+10.3 to +11.3) |
| stop sign | dev | +5.0 (+3.8 to +5.8) | +4.9 (+3.8 to +5.8) | +4.3 (+3.2 to +4.9) |
| stop sign | dev_neg5000 | +3.4 (+1.3 to +4.5) | +5.3 (+3.7 to +6.2) | +3.8 (+3.0 to +4.6) |
| stop sign | test | +2.0 (+1.4 to +3.3) | +0.5 (+0.2 to +1.0) | +0.9 (-0.1 to +1.7) |
| stop sign | test2 | +4.5 (+4.1 to +4.9) | +4.3 (+3.8 to +5.3) | +4.6 (+4.3 to +4.9) |
| parking meter | dev | +1.9 (+1.5 to +2.6) | +4.8 (+4.3 to +5.4) | +3.6 (+3.3 to +4.0) |
| parking meter | dev_neg5000 | +2.3 (+2.3 to +2.4) | +3.2 (+2.9 to +3.5) | +2.9 (+2.4 to +3.7) |
| parking meter | test | +4.1 (+2.8 to +6.3) | +3.1 (+2.2 to +3.7) | +4.5 (+4.2 to +4.6) |
| parking meter | test2 | +1.8 (+1.1 to +2.8) | +3.1 (+2.9 to +3.4) | +3.0 (+2.5 to +3.9) |

All five trainings of each (train seeds 0-2 and data seeds 1-2):

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| static pool (136) (5) | +6.7 (+6.1 to +8.8) | +6.2 (+5.2 to +8.7) | +6.0 (+4.7 to +7.2) | +5.7 (+5.2 to +6.8) |
| pool + v3's 82 (218) (5) | +7.9 (+6.8 to +9.2) | +7.4 (+6.3 to +9.3) | +5.1 (+3.3 to +6.7) | +6.1 (+5.0 to +6.8) |
| pool + 78 template images (214) (5) | +7.2 (+5.6 to +9.4) | +6.7 (+5.3 to +8.8) | +6.7 (+4.7 to +8.8) | +6.4 (+5.7 to +7.7) |

## 5. Forgetting: more replay

Every training takes 1000 optimizer steps, so more replay means fewer passes over the 60 real images. Other 77 = mean AP50-95 (%) of the 77 non-target classes on D_test (val2017, every class labelled). Target means in %.

Drop = D_dev minus D_dev + 5000 negatives: what the false alarms on images without a target cost.

| replay | model | images | D_dev | D_dev + 5000 neg. | drop | D_test | D_test2 | other 77 (D_test) |
|---|---|---|---|---|---|---|---|---|
| - | base detector (77 classes) | - | - | - | - | - | - | 18.1 |
| 2x | real + 2x replay | 180 | 31.7 | 23.5 | 8.2 | 26.0 | 30.5 | 5.6 |
| 2x | + the 136 pool images | 316 | 37.8 | 28.7 | 9.1 | 30.7 | 36.4 | 6.6 |
| 6x | real + 6x replay | 420 | 31.0 | 24.7 | 6.3 | 26.2 | 30.0 | 9.8 |
| 6x | + the 136 pool images | 556 | 37.0 | 30.8 | 6.2 | 31.8 | 36.3 | 10.0 |
| 15x | real + 15x replay | 960 | 26.9 | 20.1 | 6.8 | 20.7 | 26.6 | 12.6 |
| 15x | + the 136 pool images | 1096 | 36.2 | 30.6 | 5.5 | 31.9 | 34.9 | 12.7 |

Gain of the pool over the baseline with the same replay:

| | D_dev | D_dev + 5000 neg. | D_test | D_test2 |
|---|---|---|---|---|
| 2x replay | +6.1 | +5.2 | +4.7 | +5.9 |
| 6x replay | +6.0 | +6.1 | +5.6 | +6.3 |
| 15x replay | +9.3 | +10.6 | +11.1 | +8.3 |
