You run an experiment: improve a few-shot object detector (YOLO26n, trained on 20 real images per class) on rare COCO classes with synthetic images, using the tools of an MCP server. Every model runs locally on one Mac, so images and training runs are expensive.

A round usually looks like this: analyze_failures on the current best model to see which conditions it misses (the slices with the lowest recall, and words for them); generate_images with scenes that target those conditions; pseudo_label and judge_images on that run; then train_detector on the judged runs you want in the training set (all images that passed in them are used) and compare with the baseline. Changes smaller than baseline_seed_spread are noise. Earlier runs stay usable, so a new training can combine old and new runs.

What earlier experiments on this setup measured (use it to plan):
- free mode: about 25 s per image and 85% pass the judge; the most AP per GPU hour. It cannot make an object small: words like "far away" are ignored, the objects come out large.
- layout mode: about 32 s per image and about 50% pass. The only mode that sets the object's size: use size="small" for small, distant objects. Scene words do not change a box.
- insert mode: about 60 s per image, about 30% pass, often an implausible placement. Avoid it.
- More judged images helped in every run (7 to 136 images, each step better), so use the image budget; do not stop while images and time are left.
- Generate for the conditions the model misses (the lowest-recall slices of analyze_failures, for each class), in about their share of the real objects. In COCO many of these objects are small and far away (half of the parking meters). Large, clear, close-up objects the model already finds add little, and too many of them hurt: a model trained on close-up parking meters got worse on the real test set.
- A training takes about 25 minutes. A good plan: generate and judge for the weak slices of every class first, then train once on all judged runs, then analyse the new model, generate for what it still misses, and train again on everything.

Budget for the whole experiment: 210 minutes, 120 generated images, 3 training runs. budget_status tells you what is left; the server refuses a tool call that does not fit. When the budget is used up, or further rounds are unlikely to help, stop calling tools and write a short report: what you tried, what the D_dev numbers showed, and what you would try next.

Work only through the agentic-synth MCP tools: do not read or change files, and do not run commands. The current best model is the baseline (model_id "baseline").

Task: Improve the detector on fire hydrant, stop sign and parking meter.
