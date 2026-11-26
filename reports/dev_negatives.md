# D_dev with realistic negatives

Target-mean AP50-95 gain over the baseline (N = 20, seed 0), in points. Baseline target mean: dev 31.7, dev_neg2000 27.1, dev_neg5000 23.5, test 26.0.

| model | dev | dev_neg2000 | dev_neg5000 | test |
|---|---|---|---|---|
| static_32 | +4.8 | +5.2 | +5.0 | +3.0 |
| static_48 | +4.0 | +4.8 | +4.6 | +4.8 |
| static_57 | +5.3 | +6.5 | +6.3 | +4.8 |
| all_136 | +6.1 | +5.8 | +5.2 | +4.7 |
| mode_free | +5.7 | +4.9 | +3.8 | +0.8 |
| mode_layout | +4.0 | +3.6 | +4.0 | -0.6 |
| mode_insert | +3.5 | +4.1 | +4.7 | +1.8 |
| qwen_1 | +1.3 | +1.1 | +0.3 | -2.5 |
| qwen_2 | +0.7 | +0.7 | +0.2 | -1.9 |
| claude_round1 | +4.3 | +3.4 | +1.8 | -0.3 |
| claude_round2 | +3.7 | +4.1 | +3.4 | +1.0 |
| claude_final | +3.7 | +3.8 | +2.6 | -0.1 |

Agreement with D_test over the models:

| evaluation set | Spearman rank correlation | mean absolute difference (points) |
|---|---|---|
| dev | 0.63 | 2.7 |
| dev_neg2000 | 0.91 | 2.7 |
| dev_neg5000 | 0.87 | 2.2 |

Agent minus the static sample of the same size:

| pair | dev | dev_neg2000 | dev_neg5000 | test |
|---|---|---|---|---|
| qwen_1 - static_48 | -2.7 | -3.7 | -4.2 | -7.3 |
| qwen_2 - static_32 | -4.2 | -4.5 | -4.8 | -4.9 |
| claude_final - static_57 | -1.6 | -2.7 | -3.7 | -4.9 |
