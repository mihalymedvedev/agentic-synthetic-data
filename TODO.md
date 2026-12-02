# TODO

What is still open, from an outside review of the repo and from the experiments so far.

The plan is to make the code changes first, then validate several of them in one long queue. In
that queue each arm differs from a shared baseline in one thing only, so that each effect can be
told apart. The shared baseline is the stored runs with stop rule v2: b6 to b10 blind, and w5 to w9
with the kinds named. [docs/experiment_b.md](docs/experiment_b.md#next) has the next steps as they
were planned before.

## Code changes first

- **Blindness enforced by the server.**
  - Now: in a blind run the server writes each shown photo's true kind to `shown.jsonl`, and the
    workflow, the client, removes it before the planner sees the names.
  - Change: add a tool that returns only the photo and its detection, and keep the true kinds
    where only the scorer reads them.
- **A check on the bear and panda sets.**
  - Now: the plan check tests only the look-alike sets' captions. The image check keeps a bear or
    panda image when OWLv2 finds a bear or panda, which it also does for red pandas. So 32
    look-alike images, such as "a red panda in a tree", were trained on with a bear or panda label
    in five blind runs' submitted models.
  - Change: check those captions for other species, and ask the vision-language model which
    animal the image shows.
- **One typed plan tool,** shared by agent mode and workflow mode.
- **The task in a config file,** in place of the class and look-alike names in
  `src/agentic_synth/data/bears.py`, so that another task needs no code change.
- **A sandbox for hosted agents.**
  - Now: the task text alone kept the Opus 5.5 runs to the MCP tools.
  - Change: turn off the client's own shell and file tools, or run the client where the test
    photos are not mounted.
- **Separate roles.**
  - Now: Qwen3.5-9B checked D_test's labels, names the false alarms, plans and checks images, so
    its mistakes are correlated: a red panda taken for a giant panda in one role can pass in
    another.
  - Change: use another model at least for the test labels.

## Then one long queue

Each arm is compared with the stored runs with stop rule v2.

- **Blind runs on the new code,** with the two checks above: 5 runs.
- **Open loop:** Qwen3.5-9B lists the look-alikes once, without seeing the detector's mistakes. The
  images are generated with the same budget and trained on once. If this matches the loop, the
  loop adds nothing here over what the model already knows. 3 to 5 runs.
- **Real photos where they exist.** This measures how close generated images come to real ones.
  Skunks show the case with no real option: the pool has 11. It needs pool photos downloaded.
  - (a) Hard-negative mining: run the start model on unused pool photos and add the 136 it fires on
    most.
  - (b) Real photos of the same kinds, in the same counts, as the 136 look-alikes chosen by hand.
- **A blind run with an agent that runs the loop itself,** Qwen3.5-9B, in place of the fixed
  workflow.
- **Replicates of the 136 chosen by hand** at training seed 2, as the control already has
  (`scripts/seed_queue.sh`).

## Scoring and statistics, no training

- **Equal recall for the 15 later runs,** with `scripts/reinfer_test.py`, about 5 s per model.
- **Per-photo predictions in `evidence/`,** for a paired bootstrap over the test photos and a group
  comparison that accounts for the data seeds.
- **A minimum effect for the success rule,** fixed before the next runs.
  - Now: any drop in false alarms counts, against one control model per data seed. At training
    seeds 0, 1 and 2 the control's false alarms have an sd of 2.2 points per model (26.0 to 35.4%;
    31.0% over the nine). So a verdict can turn on one model's draw: with their submitted
    models on data seed 0, w1 to w4 met the rule 4 of 4 times against the control's
    training-seed-0 model there, and 3 of 4 against its training-seed-1 model. Against the mean
    of the control's three models on each data seed, 25 of the 30 runs meet the rule, not 24:
    b5 too
    ([reports/uncertainty.md](reports/uncertainty.md#against-the-controls-mean-over-its-training-seeds)).
  - Change: compare with the control's mean over its three training seeds, and fix a minimum
    effect.
- **More training-seed pairs for the noise estimate.** The 2.0 points in `reports/uncertainty.md`
  come from 8 pairs (`scripts/matched_recall.py`: `PAIRS`). The control's and the hand-chosen
  look-alikes' trainings at seeds 1 and 2 (`scripts/seed_queue.sh`) would add 9.
- **Fresh test sets, scored by inference only on every stored model:**
  - unused pool photos, at a balanced mix and at the pool's own mix;
  - look-alikes of kinds no run has seen, from other Open Images animal classes.

  The current D_test informed later design choices, and it holds the same seven kinds as D_dev.

## Presentation

- **README terms and tables:** standard terms (hard negatives, image-level false-positive rate,
  operating point), fewer tables, and one figure of false alarms against mAP50-95 for every run.
- **Related work:** active learning with synthesized queries, generated data for detection,
  hard-negative mining, failure-driven generation, and agents for ML workflows.
- **The opening figure:** a measured number in place of its illustrative 20%.

## Ideas

- **A personalized generator for objects it cannot draw from text:** a DreamBooth-style LoRA
  trained on a few real examples, for example rare aircraft in RarePlanes.
  - Worth it only where text-only generation fails and the objects are at least about 64 px.
- **A CUDA path for generation and the vision-language model** (diffusers, transformers), so that
  the repo also runs off a Mac.
  - Distributing the base detector's weights would save rebuilding it.
