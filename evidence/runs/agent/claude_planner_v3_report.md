# Claude planner v3: report

**Final model: `synth_n20_s0_4a86f0`.** It was trained on the real images, the static pool and all 82 judged images from my 11 generation runs. Its target-mean AP50-95 on D_dev + 5000 negatives is **0.2977**, against **0.2873** for the baseline (`synth_n20_s0_a2bf57`, real + pool). That is **+1.0 point**. No single class moves by more than its baseline seed spread, so the gain is within noise.

| class | final AP50-95 | baseline AP50-95 | delta | baseline seed spread | final AP50 | baseline AP50 |
|---|---|---|---|---|---|---|
| fire hydrant | 0.3546 | 0.3556 | -0.0010 | 0.0614 | 0.4765 | 0.4828 |
| stop sign | 0.4233 | 0.3992 | +0.0241 | 0.0595 | 0.4999 | 0.4758 |
| parking meter | 0.1153 | 0.1070 | +0.0083 | 0.0106 | 0.1534 | 0.1650 |
| **target mean** | **0.2977** | **0.2873** | **+0.0104** | | | |
| other 77 classes (mAP) | 0.0713 | 0.0694 | +0.0019 | | | |

Setup check before planning: `evaluate("baseline")` reported model_id `synth_n20_s0_a2bf57` and split `dev_neg5000`, as required.

Budget used: 120 of 120 images and 3 of 3 trainings. About 151 of 210 minutes were used; about 59 were left.

## All three trainings

All three include the real images and the 136-image static pool. The model mean adds up the class APs in the table and divides by three.

| model | targeted images (passed) | runs | FH | SS | PM | mean | delta vs baseline |
|---|---|---|---|---|---|---|---|
| baseline `synth_n20_s0_a2bf57` | 0 | - | 0.3556 | 0.3992 | 0.1070 | 0.2873 | - |
| T1 `synth_n20_s0_b31c40` | 46 (round 1) | runs 1-7 | 0.3563 | 0.4148 | 0.1129 | 0.2947 | +0.0074 |
| **T2 `synth_n20_s0_4a86f0`** | 82 (rounds 1+2) | runs 1-11 | 0.3546 | 0.4233 | 0.1153 | **0.2977** | **+0.0104** |
| T3 `synth_n20_s0_e1eae3` | 36 (round 2 only) | runs 8-11 | 0.3390 | 0.4442 | 0.1033 | 0.2955 | +0.0082 |

T1 and T3 use disjoint image sets, so T3 is an independent repeat of T1. T2 is the final model because it uses all the data and has the best mean. T3 did not beat it by more than the noise: its higher stop-sign score is offset by lower hydrant and parking-meter scores.

## Generation runs

Kept means kept by `pseudo_label` (the object was found, and in layout mode found at the requested box). Passed means passed `judge_images`.

| # | run id | class | mode / size | target conditions (scenes) | generated | kept | passed |
|---|---|---|---|---|---|---|---|
| 1 | gen-20261114-001105-8bb300 | parking meter | layout / no size (medium boxes, ~30x40-85 px) | single meter: weathered + blur, behind car hood, digital seen from side, rainy evening, seen from behind, pedestrian + snow, rusty cracked dome, motion blur | 8 | 4 | 1 |
| 2 | gen-20261114-001605-8acbee | stop sign | free | stickers/graffiti, faded/peeling, sharp side angle, behind branches, night sodium light, person in front + blur | 6 | 6 | 5 |
| 3 | gen-20261114-001918-7d0d9a | fire hydrant | layout / no size | phone-snapshot blur, behind car bumper, behind bush, snow, rain + blur, person's legs in front | 6 | 5 | 4 |
| 4 | gen-20261114-002235-9f9fc0 | parking meter | free | one meter: weathered, digital side view, car behind + blur, rain at dusk, rusty seen from behind, snow | 6 | 6 | 5 |
| 5 | gen-20261114-002613-686a64 | parking meter | free | one meter: digital side view, cut off by edge, pedestrian occluding + blur, stickers, night, snow, from behind, pay-and-display kiosk, expired flag, car mirror occluding, fog, low angle, double-headed, wet + blur | 14 | 13 | 11 |
| 6 | gen-20261114-003346-6dc4cc | stop sign | free | sticker, graffiti, faded pink, steep side angle, behind van, cut off by edge, snow, blur from moving car, bent/tilted, dusk + pedestrian, rusty in rain, school crossing | 12 | 12 | 11 |
| 7 | gen-20261114-004015-ee313e | fire hydrant | layout / no size | out of focus, behind car wheel, night, man's legs in front, side view, rain + motion blur, snowbank, rusty, fog, dog + pedestrians | 10 | 9 | 9 |
| 8 | gen-20261114-011300-0b4313 | parking meter | free | 10 scenes with "exactly two meters side by side" (sun, side view, broken, blur, snow, night, behind, car hood, digital, rain), plus double-headed meters, meter across street behind passing car, man beside it, violation flag, graffiti, fog, tree shade, bus-window motion blur, pay kiosk | 20 | 19 | 7 |
| 9 | gen-20261114-012703-607dda | stop sign | free | bumper stickers, hand-written sticker, behind pickup, cyclist in front at angle, branch, rusty on wooden post, through rainy windshield, night, cut off by edge, snowfall, low angle, people crossing in front, faded peeling film, fog | 14 | 14 | 10 |
| 10 | gen-20261114-013502-d1b2cc | fire hydrant | layout / no size | blur, behind bicycle, woman's coat in front, night, rain + motion blur, snow, behind trash can, side view, cut off by edge, out of focus, chrome, fog, child in front, weathered orange | 14 | 12 | 11 |
| 11 | gen-20261114-014329-904ed2 | parking meter | free | one meter: scratched dome, side view + car + blur, digital cut off by edge, pedestrian occluding, rainy evening, from behind, faded yellow + stickers, snow, bicycle occluding, night | 10 | 10 | 8 |
| | **total** | | | | **120** | **110** | **82** |

Passed by class: parking meter 32, stop sign 26, fire hydrant 24. The pool's 136 images plus these 82 make 218 synthetic images in T2 (synthetic share 0.784).

Pass rate by setting:
- Parking meter, free, one meter per scene: 24 of 30 (80%).
- Stop sign, free: 26 of 32 (81%).
- Fire hydrant, layout without a size: 24 of 30 (80%).
- Parking meter, free, "exactly two meters": 2 of 10.
- Parking meter, layout with condition scenes: 1 of 8.

## What I tried

1. **Failure analysis of the baseline.** Small objects make up most of the misses, but no model finds them, and earlier experiments showed that a narrow small-object set loses large-object AP. So I aimed at the medium and large slices that are still missed:
   - Parking meter: medium recall 0.27, blurry 0.05, partly hidden 0.07, crowd 0.25 (160 of 215 meters stand in groups).
   - Stop sign: unusual design 0.22, partly hidden 0.24, side angle 0.32, medium 0.46.
   - Fire hydrant: blurry 0.03, partly hidden 0.30. Large recall was already 0.77.
2. **Pilots of 6-8 images per class.** Stop sign in free mode, hydrant in layout without a size, and parking meter in free mode all passed at about 80% or more. Parking meter in layout mode with my condition scenes failed (1 of 8). Half the images were not at the requested medium box. The kept ones failed "every meter has a box" and the judge's own box disagreed with the label, which suggests extra meters were drawn.
3. **Round 1 at scale (46 images passed), trained as T1.** The mean was +0.7 points. The targeted slices moved in the right direction:
   - Stop sign: unusual 0.22 → 0.30, partly hidden 0.24 → 0.32, angle 0.32 → 0.41, medium 0.46 → 0.56.
   - Parking meter medium: 0.27 → 0.32.
   - Hydrant blurry: 0.03 → 0.10.
4. **Round 2 (36 images passed).** Since most parking meters stand in groups, I tried scenes with exactly two meters. They kept a box (19 of 20 kept), but 8 of the 10 pair scenes failed the judge's box check (`ground_ok` false, judge-box IoU 0.42-0.48): the judge draws its own box around a different meter or both. Single-meter free scenes again passed at 80%. The other round-2 batches were more stop-sign conditions in free mode and more hydrant layouts.
5. **T2 on all 82 images** became the final model.
6. **T3 on round 2 only (36 images).** This repeated T1 with disjoint images. It gave +0.8 points mean, with stop signs higher (+0.045) and hydrants (-0.017) and parking meters (-0.004) lower.

## What the numbers showed

- **Small and within noise.** Every training is +0.7 to +1.0 points above the baseline in target mean. No class change exceeds its seed spread (0.061 / 0.060 / 0.011). Stop sign is positive in all three trainings (+0.016, +0.024, +0.045), which is the most consistent signal. Parking meter is +0.006 / +0.008 / -0.004, below its spread of 0.011 every time. Fire hydrant is flat or slightly down (+0.001 / -0.001 / -0.017); the targeted hydrant images did nothing measurable.
- **The gain comes from fewer false alarms, not more targeted finds.** Recall in the targeted slices moved by one to three objects and partly fell back in T2. T2's slices were:
  - Stop sign: unusual 0.24, angle 0.32.
  - Parking meter: medium 0.27, blurry 0.07, partly hidden 0.07.
  - Fire hydrant: blurry 0.10, partly hidden 0.30.

  False alarms on D_dev + 5000 negatives fell steadily with more images:

  | class | baseline | T1 | T2 | T3 |
  |---|---|---|---|---|
  | fire hydrant | 39 | 34 | 28 | not analyzed |
  | parking meter | 68 | 60 | 58 | not analyzed |
  | stop sign | 35 | 41 | 34 | 32 |

  The targeted images seem to help mainly through more varied backgrounds, which teach the model what is *not* a target. They don't seem to teach it the hard conditions.
- **AP50 and AP50-95 split.** Parking meter AP50 fell slightly (0.165 → 0.153) while AP50-95 rose. Large free-mode close-ups seem to tighten boxes on meters that are already found, but don't find new medium ones.
- **No forgetting.** The other 77 classes: 0.0694 → 0.0713.
- **Judge behavior worth knowing:**
  - Two or more meters in one scene fail the judge's box check or the completeness check.
  - Stop signs behind branches fail the crop check (2 of 2).
  - A bent or tilted sign fails the placement check.
  - A hand-written sticker on the face fails the lettering check.
  - Very wide (~580 px) and very small (~27-40 px) layout boxes for hydrants usually end up "not at the requested box".

## What I would try next

1. **Medium-size parking meters with a label pipeline that accepts groups.** That is the largest findable gap (44 medium objects, recall about 0.3). Most parking meters stand in groups, and the current judge cannot pass pairs. Options: layout mode with plain template scenes, where 10 of 18 passed before, instead of my condition-heavy scenes; or a judge variant whose box check matches the VLM box to *any* labeled meter.
2. **Measure whether the stop-sign gain is real.** It is positive in 3 of 3 trainings but under the spread. The overnight noise-check trainings should show it. If it holds, spend the next budget on stop-sign free-mode condition images (cheap, 81% pass) rather than hydrants.
3. **Test the false-alarm mechanism directly.** Compare a training that adds the same number of *ordinary* free-mode images with varied backgrounds against one that adds condition-targeted images. That would show whether targeting matters or only background diversity does.
4. **Drop hydrant targeting.** It gave nothing in two trainings, and large-hydrant recall dipped in T2 (0.77 → 0.73).
5. **Don't use T3-style subsets as the final model.** Selecting among dev results inside the noise band only overfits to dev. Repeat the T2 configuration over several data seeds before believing a +1-point difference.
