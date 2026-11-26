# Candidate judge checks: `runs/gen/judge_pool`

187 labelled images: dev 122, held-out test 65 (every 3rd image of each class x mode cell, seed 0). Checks and thresholds are chosen on dev only.

## Single checks, ROC AUC on dev

| check | all | applies to | AUC there |
|---|---|---|---|
| p_present | 0.64 | insert images (32) | 0.70 |
| p_real | 0.44 | insert images (32) | 0.53 |
| p_crop | 0.64 | insert images (32) | 0.64 |
| p_extra | 0.47 | stop signs (45) | 0.56 |
| iou_ground | 0.62 | insert images (32) | 0.52 |
| place_a | 0.64 | insert images (32) | 0.70 |
| place_b | 0.64 | insert images (32) | 0.73 |
| place_c | 0.66 | insert images (32) | 0.68 |
| complete | 0.64 | insert images (32) | 0.59 |
| text_a | 0.46 | stop signs (45) | 0.50 |
| text_b | 0.48 | stop signs (45) | 0.63 |
| crop_extra | 0.63 | images with extra boxes (39) | 0.37 |
| head | 0.65 | parking meters (31) | 0.87 |

Best placement wording on dev: `place_c`; best text wording: `text_b`.

## Combinations: score = product of the checks

Threshold picked on dev (best kappa); the test columns use that threshold.

| checks | box rule | dev kappa | threshold | test precision | test recall | test kappa | test accuracy |
|---|---|---|---|---|---|---|---|
| v1 (day 3) | ground_ok | 0.15 | 0.85 | 70% | 78% | 0.03 | 62% |
| v1 (day 3) | ground_strict | 0.22 | 0.85 | 72% | 76% | 0.11 | 63% |
| v1 (day 3) | none | 0.15 | 0.85 | 69% | 78% | -0.02 | 60% |
| v1, text_b for p_extra | ground_ok | 0.12 | 0.85 | 75% | 73% | 0.18 | 65% |
| v1, text_b for p_extra | ground_strict | 0.20 | 0.85 | 78% | 71% | 0.25 | 66% |
| v1, text_b for p_extra | none | 0.12 | 0.85 | 73% | 73% | 0.13 | 63% |
| + place_c | ground_ok | 0.26 | 0.15 | 76% | 93% | 0.33 | 75% |
| + place_c | ground_strict | 0.34 | 0.15 | 79% | 91% | 0.40 | 77% |
| + place_c | none | 0.29 | 0.15 | 75% | 93% | 0.28 | 74% |
| + head | ground_ok | 0.29 | 0.15 | 77% | 91% | 0.35 | 75% |
| + head | ground_strict | 0.37 | 0.15 | 80% | 89% | 0.42 | 77% |
| + head | none | 0.33 | 0.15 | 76% | 91% | 0.30 | 74% |
| + head, no p_real | ground_ok | 0.29 | 0.15 | 77% | 91% | 0.35 | 75% |
| + head, no p_real | ground_strict | 0.37 | 0.15 | 80% | 89% | 0.42 | 77% |
| + head, no p_real | none | 0.33 | 0.15 | 76% | 91% | 0.30 | 74% |
| + head + crop_extra (image fails) | ground_ok | 0.36 | 0.15 | 83% | 76% | 0.38 | 72% |
| + head + crop_extra (image fails) | ground_strict | 0.39 | 0.15 | 87% | 76% | 0.47 | 75% |
| + head + crop_extra (image fails) | none | 0.38 | 0.15 | 81% | 76% | 0.34 | 71% |
| + head + complete | ground_ok | 0.41 | 0.15 | 83% | 89% | 0.51 | 80% |
| + head + complete | ground_strict | 0.42 | 0.15 | 87% | 87% | 0.57 | 82% |
| + head + complete | none | 0.43 | 0.15 | 83% | 89% | 0.51 | 80% |
