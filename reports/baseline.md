# Baseline: few-shot fine-tunes without synthetic data

AP50-95 × 100, mean ± standard deviation over seeds. Recipe: AdamW 1e-3, no bias warmup, 1000 steps, mosaic off for the last ~100 steps. The old-recipe rows (Ultralytics auto, AdamW 1.2e-4) are kept for comparison.

| Model (test) | seeds | fire hydrant | stop sign | parking meter | mean of targets | base classes |
|---|---|---|---|---|---|---|
| base detector (no target images) | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 18.1 |
| baseline N = 20 | 3 | 25.2 ± 0.8 | 39.1 ± 1.9 | 12.6 ± 0.5 | 25.7 ± 0.5 | 5.8 ± 0.2 |
| baseline N = 50 | 3 | 32.7 ± 3.4 | 45.1 ± 1.9 | 22.3 ± 0.8 | 33.4 ± 0.5 | 9.1 ± 0.5 |
| baseline N = 100 | 3 | 36.4 ± 1.2 | 45.8 ± 2.4 | 23.8 ± 4.2 | 35.3 ± 1.0 | 11.5 ± 0.2 |
| old recipe (AdamW 1.2e-4), N = 20 | 3 | 12.7 ± 2.3 | 27.8 ± 2.7 | 9.3 ± 1.9 | 16.6 ± 0.4 | 10.8 ± 0.2 |
| old recipe (AdamW 1.2e-4), N = 50 | 3 | 12.0 ± 1.4 | 24.5 ± 2.7 | 8.9 ± 3.1 | 15.1 ± 1.1 | 13.3 ± 0.2 |
| old recipe (AdamW 1.2e-4), N = 100 | 3 | 12.4 ± 2.1 | 30.7 ± 3.7 | 8.5 ± 3.2 | 17.2 ± 0.7 | 15.4 ± 0.1 |

| Model (dev) | seeds | fire hydrant | stop sign | parking meter | mean of targets | base classes |
|---|---|---|---|---|---|---|
| baseline N = 20 | 3 | 31.3 ± 2.3 | 45.3 ± 4.0 | 14.6 ± 1.3 | 30.4 ± 2.4 | 7.5 ± 0.5 |
| baseline N = 50 | 3 | 38.4 ± 0.3 | 50.6 ± 3.7 | 20.1 ± 0.6 | 36.4 ± 1.2 | 11.0 ± 0.3 |
| baseline N = 100 | 3 | 43.8 ± 2.5 | 52.8 ± 1.3 | 23.6 ± 1.8 | 40.1 ± 1.6 | 13.4 ± 0.9 |
| old recipe (AdamW 1.2e-4), N = 20 | 3 | 19.1 ± 2.1 | 34.5 ± 4.6 | 8.6 ± 1.0 | 20.8 ± 1.5 | 12.6 ± 0.2 |
| old recipe (AdamW 1.2e-4), N = 50 | 3 | 19.6 ± 2.0 | 35.1 ± 3.5 | 8.7 ± 1.2 | 21.1 ± 0.7 | 15.1 ± 0.6 |
| old recipe (AdamW 1.2e-4), N = 100 | 3 | 19.8 ± 2.7 | 38.3 ± 3.4 | 9.0 ± 1.3 | 22.4 ± 1.0 | 17.3 ± 0.5 |
