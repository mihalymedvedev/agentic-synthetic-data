# Experiment B: detection metrics

Written by `scripts/val_report.py` from `val_metrics/summary.json` (in `runs/`, or its
copy in `evidence/runs/`), written by `scripts/val_metrics.py`.

- **P, R, mAP50, mAP50-95:** Ultralytics' validation on D_test (581 images: 138 bears,
  153 pandas, 339 photos without either). P and R are its summary values, the mean over
  bear and panda at the confidence that maximises F1. Each value is the mean over data
  seeds 0–2, with the range, × 100.
- **Training set:** every arm has the real photos of its data seed: 92–96 photos with a
  bear or panda (50–64 boxes per class) and 200 photos with neither. The generated images
  below come on top.
- **Qwen3.5-9B, run 2:** its own model files were overwritten by a later run with the
  same name, so its image sets were trained again at training seed 0 (README,
  Limitations). Not here: Qwen's free-mode run 1, which submitted the start model.

| arm | generated bears and pandas, boxed | generated look-alikes, no box | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| real photos only | 0 | 0 | 74.3 (69.1 … 78.6) | 67.5 (65.8 … 69.9) | 71.6 (70.0 … 74.1) | 47.9 (45.5 … 50.1) |
| start: + 396 generated bears and pandas | 396 | 0 | 69.6 (64.9 … 76.0) | 71.7 (70.6 … 73.2) | 71.8 (69.5 … 74.6) | 52.2 (50.9 … 54.6) |
| control: + 136 more generated bears and pandas | 532 | 0 | 73.5 (71.4 … 75.4) | 68.3 (67.4 … 68.9) | 74.6 (74.0 … 75.2) | 56.0 (55.2 … 57.1) |
| + 136 look-alikes chosen by hand | 396 | 136 | 77.6 (75.7 … 79.2) | 71.9 (71.5 … 72.6) | 76.9 (75.2 … 78.3) | 56.1 (54.7 … 56.9) |
| + Claude Code, run 1 | 466 | 28 | 75.3 (71.9 … 78.0) | 75.6 (71.4 … 79.3) | 77.7 (76.8 … 78.5) | 57.9 (57.3 … 58.9) |
| + Claude Code, run 2 | 492 | 18 | 76.5 (74.8 … 77.5) | 75.1 (73.6 … 76.2) | 79.0 (78.0 … 79.7) | 60.1 (59.8 … 60.4) |
| + Claude Code in rounds, run 1 | 440 | 32 | 75.9 (72.4 … 78.3) | 75.0 (74.6 … 75.6) | 79.4 (77.5 … 81.2) | 59.2 (58.8 … 59.5) |
| + Claude Code in rounds, run 2 | 396 | 19 | 74.5 (71.7 … 78.3) | 73.1 (71.4 … 75.3) | 75.6 (74.0 … 77.3) | 55.6 (54.2 … 58.0) |
| + Qwen3.5-9B, run 2 (sets trained again) | 516 | 28 | 78.1 (75.0 … 81.5) | 71.1 (69.6 … 72.7) | 76.3 (75.3 … 76.8) | 57.4 (56.5 … 58.6) |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 396 | 0 | 73.1 (66.1 … 79.6) | 69.5 (68.6 … 71.2) | 73.9 (71.4 … 75.9) | 53.9 (51.8 … 55.1) |
| + Qwen3.5-9B in rounds, run 2 | 396 | 14 | 74.2 (72.9 … 76.3) | 72.6 (70.6 … 74.8) | 75.2 (73.6 … 77.8) | 55.5 (54.3 … 56.6) |
| + Qwen3.5-9B in rounds, run 3, check v2 | 411 | 10 | 71.7 (68.4 … 76.5) | 72.1 (69.1 … 75.6) | 74.4 (71.8 … 75.6) | 54.4 (52.7 … 55.6) |
| + Qwen3.5-9B in rounds, run 4, check v2 | 396 | 30 | 75.2 (72.1 … 77.9) | 72.1 (69.5 … 74.1) | 77.2 (76.1 … 78.2) | 56.4 (55.2 … 57.3) |
| + Qwen3.5-9B in rounds, run 5, check v2 | 426 | 0 | 72.0 (68.7 … 77.9) | 72.3 (70.3 … 75.1) | 73.6 (71.1 … 76.8) | 53.6 (50.7 … 56.4) |
| + workflow mode, run 1, check v2 | 416 | 39 | 77.2 (71.0 … 81.5) | 71.3 (70.0 … 72.8) | 77.3 (75.0 … 79.4) | 56.4 (55.5 … 57.5) |
| + workflow mode, run 2, check v2 | 406 | 20 | 74.9 (70.6 … 77.3) | 72.0 (69.9 … 75.3) | 76.7 (75.6 … 77.2) | 56.3 (55.0 … 58.3) |
| + workflow mode, run 3, check v2 | 421 | 30 | 72.4 (68.7 … 78.7) | 73.4 (68.8 … 75.8) | 75.2 (73.2 … 77.1) | 55.0 (53.4 … 57.9) |
| + workflow mode, run 4, check v2 | 416 | 40 | 78.0 (76.5 … 80.3) | 71.0 (69.5 … 71.9) | 75.8 (75.5 … 76.0) | 55.8 (55.3 … 56.7) |

## Per class (mean over data seeds 0–2, × 100)

| arm | bear P | bear R | bear mAP50-95 | panda P | panda R | panda mAP50-95 |
|---|---|---|---|---|---|---|
| real photos only | 71.0 | 66.4 | 49.4 | 77.5 | 68.6 | 46.5 |
| start: + 396 generated bears and pandas | 68.0 | 68.4 | 54.1 | 71.3 | 75.0 | 50.4 |
| control: + 136 more generated bears and pandas | 68.5 | 65.6 | 57.2 | 78.5 | 71.0 | 54.8 |
| + 136 look-alikes chosen by hand | 73.6 | 69.6 | 58.4 | 81.7 | 74.3 | 53.7 |
| + Claude Code, run 1 | 71.3 | 72.7 | 59.6 | 79.2 | 78.4 | 56.2 |
| + Claude Code, run 2 | 74.9 | 75.6 | 63.9 | 78.1 | 74.7 | 56.4 |
| + Claude Code in rounds, run 1 | 72.1 | 72.4 | 62.0 | 79.7 | 77.6 | 56.4 |
| + Claude Code in rounds, run 2 | 70.5 | 69.3 | 57.2 | 78.5 | 76.9 | 53.9 |
| + Qwen3.5-9B, run 2 (sets trained again) | 75.1 | 66.4 | 59.1 | 81.1 | 75.8 | 55.6 |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 70.0 | 67.6 | 55.4 | 76.1 | 71.4 | 52.4 |
| + Qwen3.5-9B in rounds, run 2 | 69.3 | 69.6 | 58.3 | 79.2 | 75.7 | 52.7 |
| + Qwen3.5-9B in rounds, run 3, check v2 | 68.4 | 68.9 | 55.5 | 74.9 | 75.3 | 53.2 |
| + Qwen3.5-9B in rounds, run 4, check v2 | 72.4 | 69.2 | 58.9 | 78.0 | 75.0 | 54.0 |
| + Qwen3.5-9B in rounds, run 5, check v2 | 67.2 | 70.4 | 53.8 | 76.9 | 74.2 | 53.3 |
| + workflow mode, run 1, check v2 | 76.0 | 69.3 | 59.2 | 78.3 | 73.3 | 53.6 |
| + workflow mode, run 2, check v2 | 72.0 | 68.7 | 58.6 | 77.8 | 75.2 | 54.0 |
| + workflow mode, run 3, check v2 | 70.7 | 70.5 | 57.2 | 74.1 | 76.3 | 52.9 |
| + workflow mode, run 4, check v2 | 73.8 | 69.0 | 57.7 | 82.2 | 72.9 | 53.9 |

## Confusion at conf 0.25, summed over data seeds 0–2

Counted from the detections `scripts/reinfer_test.py` stored, with Ultralytics' matching
(one-to-one, IoU at least 0.45). Each data seed's D_test holds 138 bears and 153 pandas,
so a row's true counts add up to 414 bears and 459 pandas. *Boxes on nothing*: boxes
that match no bear or panda, on any image.

| arm | bear → bear | bear → panda | bear missed | panda → panda | panda → bear | panda missed | boxes on nothing (as bear / as panda) |
|---|---|---|---|---|---|---|---|
| real photos only | 306 | 10 | 98 | 351 | 12 | 96 | 391 (232 / 159) |
| start: + 396 generated bears and pandas | 309 | 7 | 98 | 365 | 6 | 88 | 441 (240 / 201) |
| control: + 136 more generated bears and pandas | 314 | 5 | 95 | 367 | 4 | 88 | 427 (244 / 183) |
| + 136 look-alikes chosen by hand | 314 | 6 | 94 | 368 | 10 | 81 | 309 (178 / 131) |
| + Claude Code, run 1 | 317 | 7 | 90 | 377 | 3 | 79 | 325 (177 / 148) |
| + Claude Code, run 2 | 342 | 4 | 68 | 380 | 1 | 78 | 379 (212 / 167) |
| + Claude Code in rounds, run 1 | 321 | 7 | 86 | 375 | 8 | 76 | 310 (187 / 123) |
| + Claude Code in rounds, run 2 | 311 | 7 | 96 | 376 | 2 | 81 | 307 (168 / 139) |
| + Qwen3.5-9B, run 2 (sets trained again) | 311 | 6 | 97 | 378 | 4 | 77 | 282 (158 / 124) |
| + Qwen3.5-9B in rounds, run 1 (start model, seed 1) | 314 | 7 | 93 | 368 | 6 | 85 | 432 (246 / 186) |
| + Qwen3.5-9B in rounds, run 2 | 318 | 8 | 88 | 371 | 3 | 85 | 360 (205 / 155) |
| + Qwen3.5-9B in rounds, run 3, check v2 | 306 | 11 | 97 | 369 | 6 | 84 | 344 (199 / 145) |
| + Qwen3.5-9B in rounds, run 4, check v2 | 314 | 6 | 94 | 370 | 5 | 84 | 311 (185 / 126) |
| + Qwen3.5-9B in rounds, run 5, check v2 | 310 | 7 | 97 | 375 | 5 | 79 | 395 (232 / 163) |
| + workflow mode, run 1, check v2 | 305 | 10 | 99 | 371 | 7 | 81 | 283 (148 / 135) |
| + workflow mode, run 2, check v2 | 307 | 9 | 98 | 376 | 3 | 80 | 289 (160 / 129) |
| + workflow mode, run 3, check v2 | 303 | 10 | 101 | 370 | 5 | 84 | 321 (173 / 148) |
| + workflow mode, run 4, check v2 | 308 | 9 | 97 | 362 | 7 | 90 | 337 (198 / 139) |
