# Training noise, and the agent on top of the static pool

Target-mean AP50-95 gain over the real-only baseline (N = 20, data seed 0), in points. dev_neg5000: D_dev + 5000 images without a target. Baseline target mean: dev 31.7, dev_neg5000 23.5, test 26.0, test2 30.5.

## static pool, 136 images (train seeds 0, 1, 2)

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_a2bf57 | +6.1 | +5.2 | +4.7 | +5.9 |
| synth_n20_s0_4e759f | +6.2 | +5.3 | +5.7 | +5.3 |
| synth_n20_s0_eae623 | +6.1 | +5.3 | +6.0 | +5.2 |
| mean (range) | +6.1 (+6.1 to +6.2) | +5.3 (+5.2 to +5.3) | +5.5 (+4.7 to +6.0) | +5.5 (+5.2 to +5.9) |

## Claude Code's 57 images (train seeds 0, 1, 2)

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_e2a6ab | +3.7 | +2.6 | -0.1 | +1.7 |
| synth_n20_s0_94e1ae | +3.8 | +3.0 | -1.0 | +1.2 |
| synth_n20_s0_e9830a | +3.4 | +2.6 | -0.3 | +2.0 |
| mean (range) | +3.6 (+3.4 to +3.8) | +2.7 (+2.6 to +3.0) | -0.5 (-1.0 to -0.1) | +1.6 (+1.2 to +2.0) |

## random 57 of the pool (train seeds 0, 1, 2)

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_ad19aa | +5.3 | +6.3 | +4.8 | +4.3 |
| synth_n20_s0_ffb333 | +4.8 | +5.5 | +3.7 | +5.4 |
| synth_n20_s0_8cd3f2 | +5.8 | +5.9 | +3.3 | +5.3 |
| mean (range) | +5.3 (+4.8 to +5.8) | +5.9 (+5.5 to +6.3) | +4.0 (+3.3 to +4.8) | +5.0 (+4.3 to +5.4) |

## random 57 of the pool (samples 0, 1, 2)

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_ad19aa | +5.3 | +6.3 | +4.8 | +4.3 |
| synth_n20_s0_4eaf6e | +5.0 | +5.2 | +3.2 | +4.0 |
| synth_n20_s0_0bbf44 | +3.8 | +4.4 | +2.5 | +3.8 |
| mean (range) | +4.7 (+3.8 to +5.3) | +5.3 (+4.4 to +6.3) | +3.5 (+2.5 to +4.8) | +4.0 (+3.8 to +4.3) |

## pool + Claude Code's 57 (train seed 0)

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_261060 | +6.6 | +6.0 | +5.1 | +6.0 |
| mean (range) | +6.6 (+6.6 to +6.6) | +6.0 (+6.0 to +6.0) | +5.1 (+5.1 to +5.1) | +6.0 (+6.0 to +6.0) |

## Claude Code on top of the static pool (v3)

Scored by the planner on dev_neg5000 against the static-pool model; the other columns were measured afterwards.

| model | dev | dev_neg5000 | test | test2 |
|---|---|---|---|---|
| synth_n20_s0_b31c40 | +6.4 | +5.9 | +3.8 | +5.6 |
| synth_n20_s0_4a86f0 | +7.5 | +6.3 | +4.2 | +6.2 |
| synth_n20_s0_e1eae3 | +6.4 | +6.0 | +4.0 | +5.4 |
