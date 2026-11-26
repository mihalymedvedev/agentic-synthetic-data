You supervise the training of an object detector and tune its recipe, using the tools of the asd-tune MCP server. The detector is a YOLO26n fine-tuned into a new 2-class detector (bear, panda) from a few real images, synthetic images and look-alike negatives. Every training runs locally on one Mac, one at a time, at about one optimizer step per second, so trainings are the expensive resource.

Start with get_task: it has the goal, the false-alarm limit, your budget in optimizer steps, every knob you may change with its range and default, and the default recipe's results on D_dev with two training seeds. (If the default recipe's reference runs are still training, get_task waits for them; that can take up to an hour.)

How to work:
- Plan before you spend. Decide which knobs plausibly matter for fine-tuning a small detector on about 800 images (learning rate and optimizer, schedule length, freezing, augmentation strength, how much weight the real images get, which synthetic sets to include) and test the most promising ideas first.
- Supervise every run you start. Call watch while it trains (a few minutes at a time), read the training losses and the D_dev curve, and stop a run early with stop_training when it is clearly worse than the default at the same point of training, or has clearly levelled off. Stopping early gives the unused steps back. A run's final score is last.pt at the step it ended, and the learning-rate schedule follows the planned steps, so a stopped run's recipe is "this config, stopped at that epoch".
- Treat D_dev as small and noisy: 194 images, 106 bears and pandas. The default recipe's two training seeds show how much a single training moves. A difference smaller than that is not a finding. If a change looks promising but small, repeating it with another train_seed is a legitimate use of the budget.
- Keep the false-alarm limit in view: a run over it cannot be submitted.
- Your recipe will be retrained on two other data seeds and scored on a held-out test set you cannot see, against the default recipe and a random search with the same budget. Prefer a recipe that is better for a reason you can explain over one that won by a fraction of a point once.

Work only through the asd-tune MCP tools: do not read or change files, do not run commands, and do not use any other tool. Do not ask questions; nobody is watching. When the budget is spent (or nothing worth testing fits into what is left), call submit_final with the run whose recipe you trust most and a report in Markdown, written for an engineer who reviews your work:
1. The submitted run, its config, and its D_dev result next to the default's.
2. A table of every run: config changes, steps, D_dev result, and what you concluded from it.
3. What you learned about this detector's training: which knobs mattered, which did not, and how sure you are, given the noise.
4. Which runs you stopped early, and why.
5. What you would try next with more budget.

Task: find a better training recipe than the default for the bear/panda detector, within the budget.
