# Experiment B: detection metrics

Written by `scripts/val_report.py` from `val_metrics/summary.json` (in `runs/`, or its
copy in `evidence/runs/`), written by `scripts/val_metrics.py`.

- **P, R, mAP50, mAP50-95:** Ultralytics' validation on D_test (581 images: 138 bears,
  153 pandas, 339 photos without either). P and R are its summary values, the mean over
  bear and panda at the confidence that maximizes F1. Each value is the mean over data
  seeds 0 to 2, with the range, x 100.
- **Data seed 0:** an agent run's model there is its submitted image sets trained again
  at training seed 1 (a1 and a2: 0, as their submitted models are of seed 1), a model the
  run did not pick. The control and the look-alikes chosen by hand are at training seed 1
  there too; every other model is at training seed 0.
- **Training set:** every arm has the real photos of its data seed: 92 to 96 photos with
  a bear or panda (50 to 64 boxes per class) and 200 photos with neither. The generated
  images below come on top.
- **Qwen3.5-9B, run 2:** its own model files were overwritten by a later run with the
  same name, so its image sets were trained again at training seed 0
  ([docs/experiment_b.md](../docs/experiment_b.md#limitations-in-detail)). Not here:
  Qwen's free-mode run 1, which submitted the start model.

| arm | generated bears and pandas, boxed | generated look-alikes, no box | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| real photos only | 0 | 0 | 74.3 (69.1 to 78.6) | 67.5 (65.8 to 69.9) | 71.6 (70.0 to 74.1) | 47.9 (45.5 to 50.1) |
| start: + 396 generated bears and pandas | 396 | 0 | 69.6 (64.9 to 76.0) | 71.7 (70.6 to 73.2) | 71.8 (69.5 to 74.6) | 52.2 (50.9 to 54.6) |
| control: + 136 more generated bears and pandas | 532 | 0 | 72.7 (71.1 to 75.4) | 70.6 (68.6 to 74.4) | 74.7 (74.3 to 75.2) | 56.0 (55.3 to 57.1) |
| + 136 look-alikes chosen by hand | 396 | 136 | 76.3 (73.9 to 79.2) | 72.7 (71.5 to 75.1) | 76.8 (75.2 to 78.3) | 56.2 (54.7 to 57.4) |
| + Claude Code, run 1 | 466 | 28 | 75.3 (71.9 to 78.0) | 75.6 (71.4 to 79.3) | 77.7 (76.8 to 78.5) | 57.9 (57.3 to 58.9) |
| + Claude Code, run 2 | 492 | 18 | 76.5 (74.8 to 77.5) | 75.1 (73.6 to 76.2) | 79.0 (78.0 to 79.7) | 60.1 (59.8 to 60.4) |
| + Claude Code in rounds, run 1 | 440 | 32 | 75.6 (72.4 to 77.5) | 76.4 (74.6 to 79.0) | 79.6 (77.5 to 81.6) | 58.9 (58.6 to 59.4) |
| + Claude Code in rounds, run 2 | 396 | 19 | 76.5 (73.6 to 78.3) | 70.8 (68.2 to 72.7) | 75.5 (74.0 to 77.3) | 55.6 (54.2 to 58.0) |
| + Qwen3.5-9B, run 2 (sets trained again) | 516 | 28 | 76.9 (74.3 to 81.5) | 72.8 (71.0 to 74.7) | 75.7 (74.8 to 76.8) | 57.0 (55.5 to 58.6) |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 396 | 0 | 73.1 (66.1 to 79.6) | 69.5 (68.6 to 71.2) | 73.9 (71.4 to 75.9) | 53.9 (51.8 to 55.1) |
| + Qwen3.5-9B in rounds, run 2 | 396 | 14 | 75.3 (72.9 to 76.8) | 71.6 (69.3 to 74.8) | 75.4 (73.6 to 77.8) | 55.1 (53.1 to 56.6) |
| + Qwen3.5-9B in rounds, run 3, check v2 | 411 | 10 | 74.2 (70.1 to 76.5) | 69.5 (67.8 to 71.5) | 73.6 (71.8 to 75.6) | 53.5 (52.1 to 55.6) |
| + Qwen3.5-9B in rounds, run 4, check v2 | 396 | 30 | 73.3 (69.8 to 77.9) | 74.8 (72.7 to 77.5) | 76.7 (74.5 to 78.2) | 56.1 (54.0 to 57.3) |
| + Qwen3.5-9B in rounds, run 5, check v2 | 426 | 0 | 73.3 (68.7 to 77.9) | 71.0 (67.8 to 75.1) | 73.4 (70.7 to 76.8) | 53.2 (49.6 to 56.4) |
| + workflow mode, run 1, check v2 | 416 | 39 | 77.2 (71.0 to 81.5) | 71.2 (69.7 to 72.8) | 76.3 (75.0 to 77.5) | 55.6 (54.9 to 56.3) |
| + workflow mode, run 2, check v2 | 406 | 20 | 73.7 (70.6 to 77.3) | 72.0 (69.9 to 75.3) | 75.9 (75.0 to 77.2) | 55.2 (52.5 to 58.3) |
| + workflow mode, run 3, check v2 | 421 | 30 | 74.8 (68.7 to 78.7) | 71.2 (68.8 to 75.8) | 76.3 (75.3 to 77.1) | 55.6 (53.9 to 57.9) |
| + workflow mode, run 4, check v2 | 416 | 40 | 77.7 (75.7 to 80.3) | 73.1 (69.5 to 77.9) | 76.8 (75.5 to 79.1) | 56.4 (55.3 to 57.1) |

## Per class (mean over data seeds 0 to 2, x 100)

| arm | bear P | bear R | bear mAP50-95 | panda P | panda R | panda mAP50-95 |
|---|---|---|---|---|---|---|
| real photos only | 71.0 | 66.4 | 49.4 | 77.5 | 68.6 | 46.5 |
| start: + 396 generated bears and pandas | 68.0 | 68.4 | 54.1 | 71.3 | 75.0 | 50.4 |
| control: + 136 more generated bears and pandas | 69.1 | 68.3 | 57.7 | 76.2 | 73.0 | 54.4 |
| + 136 look-alikes chosen by hand | 72.5 | 71.0 | 58.7 | 80.1 | 74.5 | 53.7 |
| + Claude Code, run 1 | 71.3 | 72.7 | 59.6 | 79.2 | 78.4 | 56.2 |
| + Claude Code, run 2 | 74.9 | 75.6 | 63.9 | 78.1 | 74.7 | 56.4 |
| + Claude Code in rounds, run 1 | 71.1 | 75.1 | 61.7 | 80.2 | 77.8 | 56.2 |
| + Claude Code in rounds, run 2 | 72.9 | 67.2 | 57.9 | 80.1 | 74.4 | 53.4 |
| + Qwen3.5-9B, run 2 (sets trained again) | 73.8 | 70.2 | 59.1 | 80.0 | 75.4 | 55.0 |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 70.0 | 67.6 | 55.4 | 76.1 | 71.4 | 52.4 |
| + Qwen3.5-9B in rounds, run 2 | 70.9 | 68.6 | 58.2 | 79.8 | 74.6 | 52.0 |
| + Qwen3.5-9B in rounds, run 3, check v2 | 73.0 | 65.9 | 55.5 | 75.5 | 73.1 | 51.5 |
| + Qwen3.5-9B in rounds, run 4, check v2 | 69.4 | 72.8 | 58.4 | 77.1 | 76.7 | 53.7 |
| + Qwen3.5-9B in rounds, run 5, check v2 | 68.7 | 68.7 | 54.1 | 77.9 | 73.4 | 52.3 |
| + workflow mode, run 1, check v2 | 76.7 | 69.0 | 58.6 | 77.8 | 73.4 | 52.5 |
| + workflow mode, run 2, check v2 | 70.8 | 68.1 | 56.9 | 76.6 | 75.8 | 53.5 |
| + workflow mode, run 3, check v2 | 72.5 | 67.5 | 58.6 | 77.0 | 74.9 | 52.5 |
| + workflow mode, run 4, check v2 | 76.1 | 72.1 | 58.7 | 79.4 | 74.1 | 54.1 |

## Confusion at conf 0.25, summed over data seeds 0 to 2

Counted from the detections `scripts/reinfer_test.py` stored, with Ultralytics' matching
(one-to-one, IoU at least 0.45). Each data seed's D_test holds 138 bears and 153 pandas,
so a row's true counts add up to 414 bears and 459 pandas. *Boxes on nothing*: boxes
that match no bear or panda, on any image.

| arm | bear → bear | bear → panda | bear missed | panda → panda | panda → bear | panda missed | boxes on nothing (as bear / as panda) |
|---|---|---|---|---|---|---|---|
| real photos only | 306 | 10 | 98 | 351 | 12 | 96 | 391 (232 / 159) |
| start: + 396 generated bears and pandas | 309 | 7 | 98 | 365 | 6 | 88 | 441 (240 / 201) |
| control: + 136 more generated bears and pandas | 321 | 7 | 86 | 367 | 5 | 87 | 426 (249 / 177) |
| + 136 look-alikes chosen by hand | 319 | 7 | 88 | 368 | 10 | 81 | 318 (188 / 130) |
| + Claude Code, run 1 | 317 | 7 | 90 | 377 | 3 | 79 | 325 (177 / 148) |
| + Claude Code, run 2 | 342 | 4 | 68 | 380 | 1 | 78 | 379 (212 / 167) |
| + Claude Code in rounds, run 1 | 325 | 8 | 81 | 375 | 5 | 79 | 319 (201 / 118) |
| + Claude Code in rounds, run 2 | 313 | 9 | 92 | 372 | 2 | 85 | 314 (174 / 140) |
| + Qwen3.5-9B, run 2 (sets trained again) | 320 | 4 | 90 | 372 | 3 | 84 | 315 (184 / 131) |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 314 | 7 | 93 | 368 | 6 | 85 | 432 (246 / 186) |
| + Qwen3.5-9B in rounds, run 2 | 319 | 11 | 84 | 368 | 2 | 89 | 378 (217 / 161) |
| + Qwen3.5-9B in rounds, run 3, check v2 | 299 | 12 | 103 | 372 | 5 | 82 | 347 (188 / 159) |
| + Qwen3.5-9B in rounds, run 4, check v2 | 318 | 4 | 92 | 372 | 6 | 81 | 310 (190 / 120) |
| + Qwen3.5-9B in rounds, run 5, check v2 | 310 | 8 | 96 | 375 | 4 | 80 | 394 (242 / 152) |
| + workflow mode, run 1, check v2 | 301 | 8 | 105 | 370 | 6 | 83 | 275 (154 / 121) |
| + workflow mode, run 2, check v2 | 302 | 7 | 105 | 372 | 4 | 83 | 288 (156 / 132) |
| + workflow mode, run 3, check v2 | 307 | 12 | 95 | 374 | 4 | 81 | 338 (186 / 152) |
| + workflow mode, run 4, check v2 | 310 | 11 | 93 | 366 | 4 | 89 | 319 (180 / 139) |
