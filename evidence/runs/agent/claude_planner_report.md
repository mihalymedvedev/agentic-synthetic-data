# Claude Code as planner: run report (2026-11-13)

Same task, prompt (`prompts/claude_planner.md`), MCP server (`asd-mcp --n-shot 20 --data-seed 0`) and budget as the local planner. I worked only through the `agentic-synth` tools and used only D_dev. I started after `[ag2] all done` (15:37) and made the first tool call at about 16:42. I used 155 of 210 minutes, 120 of 120 images and 3 of 3 trainings. The image budget ran out first, and 55 minutes were left unused.

## Result on D_dev (AP50-95)

| model | synthetic images | fire hydrant | stop sign | parking meter | mean of 3 | other 77 classes mAP |
|---|---|---|---|---|---|---|
| baseline (`baseline_r2_n20_s0`) | 0 | 0.316 | 0.485 | 0.152 | 0.317 | 0.071 |
| baseline seed spread | | 0.047 | 0.077 | 0.024 | | |
| `synth_n20_s0_364b3e` (round 1) | 34 | 0.400 (+0.085) | 0.506 (+0.021) | 0.174 (+0.022) | 0.360 | 0.068 |
| `synth_n20_s0_6e2668` (round 2) | 48 | 0.389 (+0.074) | 0.492 (+0.007) | 0.184 (+0.032) | 0.355 | 0.054 |
| **`synth_n20_s0_e2a6ab` (final, all runs)** | **57** | **0.394 (+0.078)** | **0.493 (+0.008)** | **0.177 (+0.025)** | **0.354** | **0.075** |

**Final model: `synth_n20_s0_e2a6ab`.** It was trained on all 57 judged images, the whole image budget. Model 1 is 0.005 higher in mean AP on D_dev. However, the three models differ by at most 0.011 per class, well below the seed spread, so D_dev cannot tell them apart. I chose the model with all images (the playbook found that more judged images helped) and with no forgetting.

- **Fire hydrant: +0.078**, above the spread (0.047) in all three models.
  - Recall rose from 0.437 to 0.513.
  - Small: 0.04 → 0.15. Blurry: 0.07 → 0.17. Partly hidden: 0.17 → 0.23. Medium: 0.41 → 0.55.
- **Parking meter: +0.025**, right at the spread (0.0235); model 2's +0.032 was just above it.
  - The gain comes from fewer false alarms in model 2 (61, against 77 for the baseline and 97 for model 1); the final model has 83.
  - Recall did not improve: 0.298 → 0.265.
  - Small (105 of 215 objects) stays at about 0.01, and large dropped from 0.74 to 0.64.
- **Stop sign: +0.008**, which is noise.
  - Recall moved only from 0.572 to 0.579.
  - Small (0.24 → 0.35) and blurry (0.30 → 0.38) improved.
  - Unusual look (0.22 → 0.22), partly hidden (0.27 → 0.27) and side view (0.30 → 0.32) did not move, even with 23 images aimed at them.
- **Other 77 classes:** 0.071 → 0.075 in the final model. Model 2's 0.054 did not persist when 9 images were added, so it is not systematic forgetting.

## What I tried: 14 generation runs, 120 images, 57 passed

| run id | class | mode / size | target conditions | generated | kept by pseudo_label | passed judge |
|---|---|---|---|---|---|---|
| gen-20261113-154336-537407 | parking meter | layout small | distant, rows of meters, blurry, partly hidden | 15 | 7 | **0** |
| gen-20261113-155320-e9e1f5 | parking meter | layout medium | one meter, pole hidden by car, rain, night, side view | 8 | 6 | 1 |
| gen-20261113-155727-db9b88 | fire hydrant | layout small | distant, rain, snow, dusk, partly hidden | 8 | 8 | 4 |
| gen-20261113-160208-6ded1e | stop sign | layout small | distant, rain, night, snow, side view | 8 | 7 | 1 |
| gen-20261113-161037-a03548 | fire hydrant | layout small | distant, fog, snow, blurry, partly hidden | 10 | 10 | 6 |
| gen-20261113-161519-44e5f3 | fire hydrant | layout medium | partly hidden (car, bush), night, snow, side view, blurry | 8 | 7 | 7 |
| gen-20261113-162008-662f9c | stop sign | layout medium | graffiti/stickers, faded, side view, branches, night, behind truck | 10 | 10 | 6 |
| gen-20261113-162509-b49307 | stop sign | free | graffiti, faded, side view, branches, night, snow, crossing guard | 8 | 8 | 6 |
| gen-20261113-162822-63fe08 | parking meter | layout medium | "only one meter", partly hidden, rain, night, snow | 9 | 6 | 3 |
| gen-20261113-170503-6dfd2a | parking meter | layout, no size (real-like boxes) | partly hidden, rain, night, from behind, snow, motion blur | 8 | 7 | 5 |
| gen-20261113-170853-46257e | fire hydrant | layout small | heavy rain, fog, snow, behind legs, night, behind hedge | 6 | 6 | 3 |
| gen-20261113-171144-ab0d22 | stop sign | layout medium | behind van, steep angle, leaves, graffiti, snow, faded | 6 | 6 | 6 |
| gen-20261113-174135-ebca9b | parking meter | layout, no size | weathered, digital, broken, painted, from behind, rain, dusk, behind taxi | 10 | 8 | 5 |
| gen-20261113-174728-e95453 | stop sign | free | large stickered/graffiti, from below, cut off by edge, orange night light, school bus | 6 | 6 | 4 |

Pass rate (passed / generated) by class and setting:
- Fire hydrant: 20/32 overall; layout small 13/24, layout medium 7/8.
- Stop sign: 23/38 overall; layout small 1/8, layout medium 12/16, free 10/14.
- Parking meter: 14/50 overall; layout small 0/15, layout medium 4/17, layout without size 10/18.

## How the run went

1. **Baseline analysis (all three classes).** The weakest slices were the same for every class: small or distant, blurry, partly hidden. Stop signs also missed unusual looks and side views. Parking meter had the most objects (215), half of them small (recall 0.03), and 160 of them in groups.
2. **Round 1 (84 images).**
   - First run: small parking meters in layout mode, in group scenes, 15 images. All 15 failed, mostly on the check that every meter in the image has a box.
   - Then an 8-image pilot per class with one object per scene, and more of what passed: small and medium fire hydrants, medium stop signs, free-mode unusual stop signs, and a second batch of single medium parking meters.
   - Trained on all runs with passing images → model 1 (24 min).
3. **Analysis of model 1.**
   - Parking meter recall had not moved, its false alarms rose from 77 to 97, and hydrants and parking meters were mistaken for each other.
   - Round 2a (20 images): parking meters at real-like box sizes (no size set; 5/8 passed), small hydrants in bad weather or at night, medium stop signs partly hidden or seen from the side.
   - Trained on all runs → model 2 (22 min).
4. **Analysis of model 2.**
   - The largest missed parking meters are close-up weathered, broken, two-headed or digital meters.
   - The largest missed stop signs are large signs covered in stickers or graffiti, seen from the side, cut off by the edge, or in orange night light.
   - Round 2b (16 images): 10 parking meters without a size, with unusual designs; 6 free-mode stop signs aimed at those large misses.
   - Trained on all 13 runs that have passing images → final model (23 min).

## Lessons

- **Group scenes cannot pass the judge.** The judge requires every object of the class to have a box, so scenes with rows of meters fail. In COCO, 160 of the 215 parking meters on D_dev are in groups and half are small. The largest weak slice therefore could not be produced at all. The 15 images of the first batch were the most expensive mistake; a 4–5 image pilot would have shown this.
- **Small stop signs fail the crop and lettering checks** (1/8 passed). Small fire hydrants work (13/24 passed) and gave the clearest gain: small recall 0.04 → 0.15.
- **Parking meters pass best at real-like box sizes.** Layout without a size passed 10/18, against 4/17 for medium and 0/15 for small.
- **Rounds 2a and 2b did not improve D_dev.** Going from 34 to 57 images left all three classes within noise of model 1. Parking-meter precision improved, but recall did not, and the stop-sign slices aimed at did not move.

## What I would try next

1. **Small parking meters, one meter per scene.** In layout small mode, write scenes with exactly one meter. I only tried small meters in group scenes. Alternatively, check whether the judge's crop and every-object-has-a-box checks are reliable on boxes under 32 px; at that size they may reject usable images.
2. **A group-aware layout.** Request several meter boxes in a row in one image, so that group scenes can pass the every-object check. This matches how most COCO parking meters appear.
3. **Hard stop-sign looks.** The misses are heavily stickered, black-and-white, school-bus, orange-lit and cut-off signs. Write prompts closer to these, or give them a larger share. Fewer clean medium signs; they did not move the slices.
4. **Hydrant and parking meter confusion.** 8 missed hydrants are still detected as parking meters. Try scenes that contain both objects, if pseudo_label boxes both reliably.
5. **Evaluation.** Evaluate models 1–3 on D_test, or with more training seeds, before reading anything into their differences. On D_dev only fire hydrant clearly improved; parking meter is at the edge of the spread.
