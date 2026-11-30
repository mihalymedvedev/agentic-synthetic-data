# How it works

The README's example in detail: the photo sets, what the agent decides and what the repo does,
one run step by step with its images, and how each agent was run. The numbers are in the
README's [Result](../README.md#result) and in [experiment_b.md](experiment_b.md).

## The detector and the photo sets

The detector is YOLO26n, a small YOLO model. Every detector starts from the same base detector,
which this repo trained for 30 epochs on 10,000 COCO photos of 77 classes, all but Experiment
A's three, from ImageNet classification weights. COCO's "bear" is one of them, "panda" is not,
so a little data is enough. Every detector trains with the same fixed recipe, 1000 steps with
Ultralytics' default settings, on real Open Images V7 photos: 92 to 96 with a bear or panda and
200 without, each showing a look-alike (on data seed 2, 202 without). Generated images come on
top. Three more photo sets share no photo with these or with each other:

| set | photos | with a bear or panda | who sees it |
|---|---|---|---|
| D_dev, the dev set | 194 | 90 | the agent: numbers, and image sheets of the mistakes |
| D_val, the validation set | 380 | 180 | the agent, in rounds: numbers only, to decide when to stop |
| D_test, the test set | 581 | 242 | no agent: no MCP tool reaches it. It scores every run: the README's [Result](../README.md#result) |

The photos without a bear or panda show look-alike animals: teddy bears, red pandas, raccoons,
skunks, cattle, dogs and cats. The two kinds of set have them in different mixes, and that is
the experiment's premise:
- **The training photos are skewed.** The 200 are a random sample of Open Images' look-alike
  photos, which are 55% dogs and 33% cats: a training set has 168 to 177 dogs and cats, 1 to 3
  red pandas, 0 to 2 raccoons and at most one skunk.
- **D_dev, D_val and D_test are balanced on purpose.** Their photos were taken from the seven
  kinds in turn, so a rare kind has about as many photos as a common one: D_test has 42 to 46 of
  each kind, and 65 red pandas.
- **The agent's job is to fill the gaps** that this leaves in the training set, with generated
  images. With a training set that is not skewed, or with plenty of real photos of the rare
  kinds, there would be no gap to fill; that case was not run.

More in [experiment_b.md](experiment_b.md#the-premise-a-skewed-training-set).

## What the agent decides, and what the repo does

No code picks the agent's next step: the server only answers tool calls, and the local Qwen loop
passes messages between the model and the server. Workflow mode is the exception: there fixed
code runs the loop ([How the agents were run](#how-the-agents-were-run)).
- **The agent decides:**
  - what the mistakes are, from the numbers and the image sheets;
  - what to generate: every caption (the text an image is drawn from), the animal it shows, a
    box (a bear or panda) or none (a look-alike), and how many images;
  - which image sets each training uses, when to train and, in free mode, at which training
    seed: the training's own randomness, such as batch order and augmentation;
  - when to stop, which model to submit, and what its report says.
- **The repo does the rest:** it turns each caption into an image with a text-to-image model
  (Z-Image-Turbo, or FLUX 3 Klein when a bear's or panda's box is given too), checks every
  image, trains with the fixed recipe, scores D_dev and, in rounds, D_val, keeps the budget,
  and logs every tool call. After the run it scores D_test.
- **In rounds,** the server also reports after each training whether the stop rule is met: a
  round that adds less than 1.5 points of mAP50-95 on D_val and cuts its false alarms by less
  than 3 points should be the last. Stopping is up to the agent.

## One run, step by step

The images are from Opus 5.5's first free run, taken from its logs. Each column follows one of
the start model's mistakes: the photo, the images the agent generated for it, and the photo
again after retraining. Boxes: red is the detector's *bear*, orange its *panda*, green the box
OWLv2 drew on a generated image. A detector box counts from confidence 0.25, the detector's
score for it, from 0 to 1.

**1. Find the mistakes.** `evaluate` gives the start model's numbers on D_dev, and
`show_failures` the photos it gets wrong, with each animal's species.

<table><tr>
<td width="33%"><img src="../reports/figures/loop/1_raccoon.jpg" width="240" alt="A raccoon photo in a red box"><br>A raccoon, boxed as a <b>bear</b> at 0.83: a false alarm.</td>
<td width="33%"><img src="../reports/figures/loop/1_skunk.jpg" width="240" alt="A skunk photo in an orange box"><br>A skunk, boxed as a <b>panda</b> at 0.68: a false alarm.</td>
<td width="33%"><img src="../reports/figures/loop/1_panda.jpg" width="240" alt="A giant panda photo with no box"><br>A giant panda with no box: a miss.</td>
</tr></table>

**2. Generate images.** `generate_images` takes one caption per image, and Z-Image-Turbo draws
it. The agent asked for a set of 60 look-alike animals first, then for a set of bears and one of
pandas. Look-alikes get no box: they teach the detector where there is nothing to find.

<table><tr>
<td width="33%"><img src="../reports/figures/loop/2_raccoon.jpg" width="240" alt="A generated raccoon in a trash can"><br><i>"A raccoon sitting inside a metal trash can in a city alley"</i></td>
<td width="33%"><img src="../reports/figures/loop/2_skunk.jpg" width="240" alt="A generated skunk among wildflowers"><br><i>"A skunk with its bushy tail raised among wildflowers"</i></td>
<td width="33%"><img src="../reports/figures/loop/2_panda.jpg" width="240" alt="A generated giant panda's face"><br><i>"Close-up of a giant panda's face filling the whole frame"</i></td>
</tr></table>

**3. Check them.** Every image is checked before it can be trained on, and `show_images` shows
the agent what was kept and what was dropped, with the reason. The first eight runs used the
check's first version, v1: OWLv2 alone, asked about bear, giant panda and the one subject the
agent gave the whole set, here "animal". An image without a box was dropped if OWLv2 scored a
box higher as a bear or giant panda than as the subject, or did not find the subject.

<table><tr>
<td width="33%"><img src="../reports/figures/loop/3_panda_kept.jpg" width="240" alt="The generated giant panda in a green box"><br><b>Kept.</b> OWLv2 finds the giant panda; its box (green) becomes the training label.</td>
<td width="33%"><img src="../reports/figures/loop/3_devil_kept.jpg" width="240" alt="A generated Tasmanian devil with no box"><br><b>Kept</b>, with no box: OWLv2 finds an animal, and no bear or panda.</td>
<td width="33%"><img src="../reports/figures/loop/3_red_panda_dropped.jpg" width="240" alt="A generated red panda's face with no box"><br><b>Dropped</b>, though it is a red panda: OWLv2 scored it 0.46 as a giant panda and 0.37 as an animal. Asked for a red panda, it scores 0.96, so the current check (below) keeps it.</td>
</tr></table>

**4. Retrain.** `train` trains the detector again on the real photos, the start set and the
chosen image sets, with the fixed recipe, and gives its new numbers on D_dev. Here the agent's
first training, on the photos of step 1:

<table><tr>
<td width="33%"><img src="../reports/figures/loop/4_raccoon.jpg" width="240" alt="The raccoon photo with no box"><br>No box now (before: <b>bear</b>, 0.83).</td>
<td width="33%"><img src="../reports/figures/loop/4_skunk.jpg" width="240" alt="The skunk photo with no box"><br>No box now (before: <b>panda</b>, 0.68).</td>
<td width="33%"><img src="../reports/figures/loop/4_panda.jpg" width="240" alt="The giant panda photo in an orange box"><br>Found: a <b>panda</b> box at 0.78.</td>
</tr></table>

**Then it repeats, or submits.** The agent generated one more image set and trained three more
times, then submitted one model with `submit_final`. Outside its tools, the image sets behind
that model were trained again on three data seeds, at training seed 0 like the control, and
scored on D_test: the README's [Result](../README.md#result).

**The check's second version, v2,** gives each look-alike the animal its caption shows. It drops
the image only if OWLv2 does not find that animal, or if OWLv2 and a local vision-language model
both see a bear or giant panda in it, so it keeps the red panda above. Qwen's seven later runs
used it ([improve/check.py](../src/agentic_synth/improve/check.py),
[reports/check.md](../reports/check.md)). With it they also got a reworded task, which speaks
of "a look-alike animal" and gives a raccoon caption as its example, and one more argument of
`generate_images`, `animals` ([experiment_b.md](experiment_b.md#in-rounds-workflow-mode)).
The code now has one more rule, added on 2026-11-26, after all the runs: `generate_images`
refuses an image with no box whose animal is a bear or a panda. None of the 114
`generate_images` calls in the runs named one.

## How the agents were run

The task prompts are in [prompts/](../prompts/), the server settings in [configs/](../configs/).
- **Opus 5.5 in Claude Code:** one desktop app session per run, with
  [configs/improve_agent.mcp.json](../configs/improve_agent.mcp.json) (free) or
  [configs/rounds_agent.mcp.json](../configs/rounds_agent.mcp.json) (rounds), in `auto`
  permission mode: its tool calls ran without a person approving each one. Claude Code did not
  block its own tools, such as its shell and its file tools, which can read files on the Mac,
  the test set among them; only the task did. The runs called only the MCP tools, plus Claude
  Code's tool for loading their definitions: each session's manifest in
  [evidence/](../evidence/README.md) lists the tools it called.
- **Qwen3.5-9B in this repo's own loop**
  ([qwen_agent.py](../src/agentic_synth/improve/qwen_agent.py)): an MCP client that starts the
  same server, with the same tools, task and budget. It sees the image sheets through mlx-vlm,
  which runs vision-language models on Apple's MLX.
- **Workflow mode** ([workflow.py](../src/agentic_synth/improve/workflow.py)): fixed code drives
  the same server in rounds. Each round it gives Qwen3.5-9B the numbers and the failure sheets,
  gets back the round's image sets, generates them and trains. It stops by the stop rule and
  submits by a rule fixed before the runs; the git history shows that only for runs 3 and 4
  ([experiment_b.md](experiment_b.md#in-rounds-workflow-mode)). In a blind run the tools do
  not say what is in the false-alarm photos: the workflow shows each photo to Qwen3.5-9B,
  asks what the detector's box holds, and gives the planner the names
  ([experiment_b.md](experiment_b.md#blind-discovery-and-stop-rule-v2)).
- **The server enforces the budget,** from the files each generation and training leaves on
  disk. Every generated image counts, kept or not. A queue gave the GPU to one run at a time.
- **The rules for failed jobs were tightened on 2026-11-26, after the first 15 runs.** As they
  are now, the images a generation made before it failed count too, and a failed training,
  which gave no model, counts neither as a training nor, in rounds, as the end of its round.
  This changes nothing for those runs. They had 0 failed jobs and 0 unexpected tool errors, and
  the code as it is now counts each run's images and trainings as its submission recorded
  them ([evidence/](../evidence/README.md)). The 15 later workflow runs, made with the rules
  as they are now, had 0 failed jobs and 0 tool errors too.
  - In workflow mode the server refused none of the image sets it was asked for. Before that,
    the workflow's own plan check had sent 2, 0, 1 and 1 of the planner's answers back, in
    runs 1 to 4 ([reports/agent_cost.md](../reports/agent_cost.md)).
  - One attempt is not among the 15: Qwen's first try at its run 1 in rounds, on 2026-11-17.
    The harness had started the server with a relative jobs folder, which doubled the path in
    each training's data file, so all four of its trainings failed, and it submitted nothing.
    It was started again as rounds q1. Its 109 tool calls and its jobs are in
    [evidence/](../evidence/runs/rounds_invalid/q1_relative_root/manifest.json), in no report.
  - An id that is no job now gets the answer "no job <id>". In the runs it got the bare id
    back, in quotes, twice: free q2's call 12 and rounds q1's call 6.
- **Cost:** a run took 0.7 to 2.3 hours, mostly waiting for trainings. Opus 5.5's model ran 4.7
  to 6.8 minutes per run, $1.76 to 2.77 at API prices, on a Claude subscription. Qwen needed at
  most 8.9 GB of memory ([reports/agent_cost.md](../reports/agent_cost.md)).
