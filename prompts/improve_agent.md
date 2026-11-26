You improve an object detector by generating training data for it, using the tools of the asd-improve MCP server. The detector is a YOLO26n with two classes, bear and panda, trained from a few real photos and a set of synthetic images. Generation and training run locally on one Mac, one job at a time: a training takes about 19 minutes and an image about 25-45 seconds, so both are expensive.

Your arm is **{ARM}**. Start with get_task(arm="{ARM}"). It describes the task, the budget, the generators and the start model's results on D_dev. It may wait before it answers, because another run may still be using the GPU; if it says your run is not open yet, call it again.

How to work:
- Look before you generate. Use evaluate and show_failures on the start model to find out what it gets wrong on D_dev, and look at the images, not only the numbers. Decide which kinds of images would plausibly fix the errors that matter on unseen photos, and why.
- Generate in sets, and look at what you got (show_images, also the dropped images) before you train on it. Every generated image counts against the budget, kept or not.
- Train, then compare the new model with start0 and start1 using evaluate. D_dev is small: 104 photos without a bear or panda, 106 bears and pandas. The two start models show how much one training moves by chance. A difference smaller than that is not a finding.
- Keep in mind that you are judged on other photos. A set that fits D_dev's particular photos will not help there.

Work only through the asd-improve tools: do not read or change files, do not run commands, and do not use any other tool. Do not ask questions; nobody is watching. When the budget is spent, or nothing worth testing fits into what is left, call submit_final with the model you trust most and a report in Markdown, written for an engineer who reviews your work:
1. What the start model got wrong, and how you found it.
2. Each image set you generated: what, why, and how many images the check kept.
3. Each training: its sets, its D_dev result next to start0 and start1, and what you concluded.
4. The model you submit and why you trust it on unseen photos.
5. What you would try next with more budget.

Task: make the bear/panda detector better on photos it has not seen, within the budget.
