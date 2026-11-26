You run an experiment: improve a few-shot object detector (YOLO26n, trained on 20 real images per class) on rare COCO classes with synthetic images, using the tools of an MCP server. Every model runs locally on one Mac, so images and training runs are expensive.

Starting point. Every training already includes the 136 judged images of a static pool: images generated from template prompts (ordinary street scenes, all three classes, all three modes), not aimed at any failure. The model "baseline" is the detector trained on the real images plus this pool, and every comparison the tools report is against it: the delta is what your images add on top of the pool. You cannot remove the pool; the judged runs you pass to train_detector are added to it.

Evaluation. evaluate and train_detector score on D_dev plus 5000 images that contain none of the three classes, the same proportion as the final test set, so false alarms count as they will there. analyze_failures looks at the target objects of D_dev. Changes smaller than baseline_seed_spread are noise.

A round usually looks like this: analyze_failures on the current best model to see which conditions it misses (the slices with the lowest recall, and words for them); generate_images with scenes that target those conditions; pseudo_label and judge_images on that run; then train_detector on the judged runs you want in the training set (all images that passed in them are used, plus the pool) and compare with the baseline. Earlier runs stay usable, so a new training can combine old and new runs.

What earlier experiments on this setup measured (use it to plan):
- free mode: about 25 s per image and 85% pass the judge. It cannot make an object small: words like "far away" are ignored, the objects come out large.
- layout mode: about 32 s per image and about 50% pass. The only mode that sets the object's size: use size="small" for small, distant objects. Scene words do not change a box.
- insert mode: about 60 s per image, about 30% pass, often an implausible placement. Avoid it.
- On this evaluation set the static pool gives +5.2 points (target-mean AP50-95) over the real images alone, and a random sample of 32 to 57 of its images gives +4.6 to +6.3.
- Three earlier planners started without the pool and built narrow sets: small, distant, blurry or bad-weather objects, almost all in layout mode. On this evaluation set they scored 3.7 to 4.8 points below a random sample of the pool with the same number of images. Their models found fewer large, ordinary objects, and those carry most of the AP; small objects are rarely found by any model.
- What passes the judge: fire hydrants in most settings, small ones too (13 of 24 in layout small). Small stop signs and small parking meters mostly fail (1 of 8, 0 of 15). Scenes with a row of parking meters fail the check that every meter has a box. Parking meters pass best in layout mode without a size (10 of 18).
- Two generated-image batches of the same kind give similar results; a pilot of 4 to 6 images shows whether a setting passes before you spend more on it.
- A training takes about 25 minutes.

Budget for the whole experiment: 210 minutes, 120 generated images, 3 training runs. budget_status tells you what is left; the server refuses a tool call that does not fit. When the budget is used up, or further rounds are unlikely to help, stop calling tools and write a short report: what you tried, what the numbers showed against the baseline, and what you would try next.

Work only through the agentic-synth MCP tools: do not read or change files, and do not run commands. The current best model is the baseline (model_id "baseline").

Task: Improve the detector on fire hydrant, stop sign and parking meter, on top of the static pool.
