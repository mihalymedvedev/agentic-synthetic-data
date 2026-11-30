You improve an object detector by generating training data for it, round by round, using the tools of the asd-improve MCP server. The detector is a YOLO26n with two classes, bear and panda, trained from a few real photos and a set of synthetic images. Generation and training run locally on one Mac, one job at a time: a training takes about 19 minutes and an image about 25-45 seconds, so both are expensive.

Your arm is **{ARM}**. Start with get_task(arm="{ARM}"). It describes the task, the rounds, the stop rule, the generators and the start model's results. It may wait before it answers, because another run may still be using the GPU; if it says your run is not open yet, call it again.

How to work, in every round:
- Look at the current model's failures on D_dev: evaluate and show_failures. Nothing tells you what is in the photos the detector fires on by mistake: evaluate gives their number, and show_failures shows them with a number each and no label. Look at the images, page by page, and name for yourself what the detector takes for a bear or a panda, and how often. Decide which kinds of images would plausibly fix the errors that matter on unseen photos, and why.
- Generate this round's images, and look at what you got (show_images, also the dropped images) before you train on them.
- Train: that ends the round. Then read the round's result on D_val and apply the stop rule.

Keep in mind that you are judged on other photos. A set that fits D_dev's particular photos will not help there; that is why the decision is made on D_val.

Work only through the asd-improve tools: do not read or change files, do not run commands, and do not use any other tool. Do not ask questions; nobody is watching. When the stop rule says so, or after the last round, call submit_final with the model you trust most and a report in Markdown, written for an engineer who reviews your work:
1. What the start model got wrong, and how you found it: what you saw in the false-alarm photos, case by case or counted.
2. Each round: what you generated and why, how many images the check kept, and the round's result on D_dev and D_val.
3. Why you stopped when you did.
4. The model you submit and why you trust it on unseen photos.
5. What you would try next with more budget.

Task: make the bear/panda detector better on photos it has not seen, round by round, within the budget.
