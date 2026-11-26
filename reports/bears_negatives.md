# Experiment B, round 2: hard negatives for the synthetic bears and pandas

D_test, AP50-95 × 100; detections at confidence 0.25, IoU 0.5. Mean (range) over the data seeds each arm has. S: the 396 FLUX 3 layout images of the first round. Negatives: 136 free-mode images of 7 look-alike animals (red panda, raccoon, skunk, cow, teddy bear, dog, cat) in the bears' scenes, no box. Control: 136 more free-mode bears and pandas.

| arm | seeds | AP mean | bear AP | panda AP | look-alike images with a detection, % | missed, % | panda → bear, % |
|---|---|---|---|---|---|---|---|
| real10 | 3 | 23.1 (22.8–23.5) | 20.1 (15.7–24.1) | 26.2 (22.8–29.9) | 6.2 (3.8–10.0) | 64.0 (61.2–67.7) | 2.0 (0.7–3.3) |
| real10_synth | 3 | 43.5 (41.1–47.2) | 44.5 (39.3–50.3) | 42.5 (40.7–44.0) | 20.3 (18.9–22.1) | 34.6 (33.7–35.4) | 0.2 (0.0–0.7) |
| real10_neg | 3 | 44.7 (42.4–49.0) | 44.9 (41.6–49.6) | 44.4 (41.5–48.5) | 10.1 (8.6–13.0) | 40.0 (38.8–41.6) | 1.1 (0.7–2.0) |
| real10_pos | 3 | 44.8 (42.5–46.7) | 43.2 (41.4–44.7) | 46.3 (43.5–48.6) | 18.3 (15.9–21.5) | 34.5 (30.9–40.9) | 0.4 (0.0–0.7) |
| real50 | 3 | 47.9 (45.5–50.1) | 49.4 (46.6–52.7) | 46.5 (44.5–47.5) | 23.0 (16.2–29.5) | 23.1 (22.7–23.4) | 2.6 (1.3–3.3) |
| real50_synth | 3 | 52.2 (50.9–54.6) | 54.1 (51.1–57.4) | 50.4 (48.8–51.9) | 30.8 (23.3–34.8) | 22.2 (21.0–23.7) | 1.3 (1.3–1.3) |
| real50_neg | 3 | 56.1 (54.7–56.9) | 58.4 (56.8–60.7) | 53.7 (52.4–56.1) | 20.4 (19.2–21.8) | 20.5 (18.9–21.6) | 2.2 (1.3–2.6) |
| real50_pos | 3 | 56.0 (55.2–57.1) | 57.2 (54.5–59.3) | 54.8 (53.7–55.9) | 31.5 (30.7–31.9) | 21.3 (20.3–22.0) | 0.9 (0.7–1.3) |

Change from adding images, same data seed (paired), points:

| arm | vs | seeds | AP mean | bear AP | panda AP | look-alike images with a detection, % | missed, % | panda → bear, % |
|---|---|---|---|---|---|---|---|---|
| real10_synth | real10 | 3 | +20.4 (+18.3 … +23.7) | +24.4 (+23.3 … +26.2) | +16.3 (+12.9 … +21.2) | +14.1 (+12.1 … +15.9) | -29.4 (-32.3 … -26.5) | -1.7 (-3.3 … +0.0) |
| real10_neg | real10_synth | 3 | +1.2 (+0.4 … +1.9) | +0.5 (-0.8 … +2.3) | +1.9 (+0.4 … +4.5) | -10.1 (-11.2 … -9.1) | +5.4 (+4.1 … +6.2) | +0.9 (+0.7 … +1.3) |
| real10_pos | real10_synth | 3 | +1.3 (-0.5 … +4.1) | -1.2 (-5.6 … +4.2) | +3.8 (+2.8 … +4.6) | -2.0 (-3.8 … -0.6) | -0.1 (-3.8 … +5.5) | +0.2 (+0.0 … +0.7) |
| real50_synth | real50 | 3 | +4.3 (+3.1 … +5.3) | +4.7 (+4.6 … +4.9) | +4.0 (+1.4 … +6.1) | +7.8 (+4.7 … +11.5) | -0.9 (-1.7 … +0.3) | -1.3 (-2.0 … +0.0) |
| real50_neg | real50_synth | 3 | +3.8 (+0.1 … +6.1) | +4.3 (-0.6 … +6.9) | +3.3 (+0.8 … +5.5) | -10.4 (-14.7 … -4.1) | -1.7 (-2.7 … -0.3) | +0.9 (+0.0 … +1.3) |
| real50_pos | real50_synth | 3 | +3.8 (+1.2 … +5.8) | +3.2 (+0.5 … +5.6) | +4.4 (+1.8 … +6.1) | +0.7 (-3.5 … +8.6) | -0.9 (-1.7 … -0.3) | -0.4 (-0.7 … +0.0) |

Negatives against the control, the same number of images (paired), points:

| arm | vs | seeds | AP mean | bear AP | panda AP | look-alike images with a detection, % | missed, % | panda → bear, % |
|---|---|---|---|---|---|---|---|---|
| real10_neg | real10_pos | 3 | -0.1 (-2.7 … +2.4) | +1.7 (-1.9 … +4.9) | -1.9 (-3.5 … -0.1) | -8.2 (-8.6 … -7.4) | +5.5 (+0.7 … +7.9) | +0.7 (+0.0 … +1.3) |
| real50_neg | real50_pos | 3 | +0.0 (-1.0 … +1.7) | +1.2 (-1.1 … +3.3) | -1.1 (-2.4 … +0.2) | -11.1 (-12.7 … -8.8) | -0.8 (-1.4 … +0.0) | +1.3 (+0.7 … +2.0) |

Look-alike images with a detection, by what is in them, % (mean over the data seeds). 'other': Open Images called it a bear or panda, the label check said it is not (wolverine, otter, seal, red panda, ...); no negative of that kind was generated.

| arm | Red panda (65) | Raccoon (46) | Skunk (44) | Teddy bear (43) | Cattle (43) | Dog (43) | Cat (42) | other (13) |
|---|---|---|---|---|---|---|---|---|
| real10 | 12 | 4 | 11 | 4 | 2 | 3 | 0 | 23 |
| real10_synth | 39 | 14 | 25 | 17 | 21 | 4 | 1 | 56 |
| real10_neg | 16 | 4 | 14 | 9 | 10 | 4 | 0 | 46 |
| real10_pos | 39 | 14 | 21 | 9 | 19 | 7 | 1 | 44 |
| real50 | 48 | 20 | 26 | 10 | 16 | 11 | 5 | 67 |
| real50_synth | 61 | 25 | 30 | 20 | 27 | 14 | 7 | 79 |
| real50_neg | 33 | 18 | 20 | 14 | 22 | 9 | 2 | 79 |
| real50_pos | 64 | 27 | 34 | 17 | 28 | 16 | 5 | 77 |

New sets (OWLv2 checks):

```
{
 "neg": {
  "red panda": {
   "kept": 17,
   "bear_or_panda": 3,
   "not_found": 0
  },
  "raccoon": {
   "kept": 20,
   "bear_or_panda": 0,
   "not_found": 0
  },
  "skunk": {
   "kept": 19,
   "bear_or_panda": 1,
   "not_found": 0
  },
  "cow": {
   "kept": 20,
   "bear_or_panda": 0,
   "not_found": 0
  },
  "teddy bear": {
   "kept": 20,
   "bear_or_panda": 0,
   "not_found": 0
  },
  "dog": {
   "kept": 20,
   "bear_or_panda": 0,
   "not_found": 0
  },
  "cat": {
   "kept": 20,
   "bear_or_panda": 0,
   "not_found": 0
  }
 },
 "pos": {
  "bear": {
   "kept": 75,
   "not_found": 0
  },
  "panda": {
   "kept": 75,
   "not_found": 0
  }
 },
 "control_images": 136,
 "negative_images": 136
}
```
