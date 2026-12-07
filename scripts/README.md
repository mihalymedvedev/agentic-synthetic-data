# Scripts

Every script in this folder and in [archive/](archive/), grouped by experiment.
[docs/reproduce.md](../docs/reproduce.md) and the [Makefile](../Makefile) list the commands that
are still meant to be run, and [reports/README.md](../reports/README.md) lists the reports the
scripts wrote. Paths under `runs/` and `models/`, and most of `data/`, are local and not in git.

- **Status:** *in docs/reproduce.md*: listed there, directly or through `make`. *Helper*: run
  by one of those commands, or a tool used on its own. *One-off probe*: a check or a dated
  queue that ran once; its reports are the record.
- **[archive/](archive/)** holds the one-off probes, and day8_report.py, the report of one
  dated queue. They run from the repo root like the others: `zsh scripts/archive/night.sh`.
- **Writes:** as the docstrings, header comments and docs say. "See the script" where they do
  not say.
- **Manual gate:** a wait that needs a person: a file made by hand, or a Claude Code session
  that a person starts. Waits for other jobs are in parentheses.

## Experiment A: three rare COCO classes

Fire hydrant, stop sign and parking meter from 20 real photos per class, generated images, the
VLM judge and the planning agent ([docs/experiment_a.md](../docs/experiment_a.md)).

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [ablation_report.py](ablation_report.py) | The ablation report, from DuckDB (SQL): every generated-data training next to its baseline, with charts. | in docs/reproduce.md | [reports/ablations.md](../reports/ablations.md) and four charts, `reports/ablation_*.png` | no |
| [agent2_queue.sh](archive/agent2_queue.sh) | Planner run 2: the local planner with the measured playbook in its prompt, same task and budget as run 1. | one-off probe | see the script | no |
| [baseline_r2_queue.sh](archive/baseline_r2_queue.sh) | The 9 baselines again, with the new fine-tuning recipe. | one-off probe | see the script | no |
| [box_source_check.py](archive/box_source_check.py) | Which box should label a layout-mode image: the one asked of FLUX 3, or the one OWLv2 finds? | one-off probe | [reports/box_source.md](../reports/box_source.md) for fire hydrant, `reports/box_source_<class>.md` for the others | no |
| [claude_planner_prompt.py](claude_planner_prompt.py) | Prints the task for Claude Code as the planner, for a session with [configs/claude_planner.mcp.json](../configs/claude_planner.mcp.json). | helper | [prompts/claude_planner.md](../prompts/claude_planner.md), by redirect | no |
| [compare_queue.sh](archive/compare_queue.sh) | Planners against the static recipe: D_test for the planners' models, then random samples of 32 and 57 pool images. | one-off probe | see the script | no |
| [day3_queue.sh](archive/day3_queue.sh) | Day-3 GPU checks: the box source for stop sign and parking meter, then the labeller for the 77 other classes. | one-off probe | see the script | no |
| [day4_queue.sh](archive/day4_queue.sh) | Day 4: generates the 243-image pool, then pseudo-labels and judges it. | one-off probe | see the script | no |
| [day8_report.py](archive/day8_report.py) | The day-8 report: D_test2, the targeting test, data seeds and replay. | in docs/reproduce.md | [reports/day8.md](../reports/day8.md) | no |
| [dev_negatives.py](dev_negatives.py) | D_dev with realistic negatives: adds up to 5000 train2017 images without a target class. | helper | `data/yolo/dev_neg2000.yaml` and `dev_neg5000.yaml`, with the downloaded images and their labels | no |
| [dev_tags.py](dev_tags.py) | Tags every target object in D_dev once, with the VLM. The planner's `analyze_failures` tool refuses to run without the tags. | helper | `runs/dev_tags.json` | no |
| [ft_curve.py](archive/ft_curve.py) | Fine-tuning curve on D_dev: after how many steps does a few-shot fine-tune level off? | one-off probe | see the script | no |
| [gen_smoke.py](archive/gen_smoke.py) | Day-2 smoke test of `generate_images`: every class in every mode, a few images each. | one-off probe | a contact sheet per mode and a timing table; see the script | no |
| [judge_agreement.py](archive/judge_agreement.py) | How well does the judge agree with a person, and where should its threshold be? | one-off probe | [reports/judge_agreement.md](../reports/judge_agreement.md), and a sheet of the disagreements (not published) | no; needs `human.json` from judge_review.py |
| [judge_pool.py](judge_pool.py) | Day 4: 243 generated images (27 per class and mode, template prompts) to check the judge against a person. Later trainings use it as the static pool. | helper | `runs/gen/judge_pool` | no |
| [judge_probe.py](archive/judge_probe.py) | Candidate judge checks, measured against the person's labels before any goes into the judge. | one-off probe | [reports/judge_probe.md](../reports/judge_probe.md) | no; needs `human.json` from judge_review.py |
| [judge_review.py](judge_review.py) | A local page where a person labels each generated image good or bad, one at a time. | helper | `<folder>/human.json` | no; it is the page the person uses |
| [label_judge.py](label_judge.py) | Runs `pseudo_label` and `judge_images` on a folder of generated images, with a summary and a review sheet. | helper | `<folder>/labels.json` and `judge.json`, `reports/label_judge_<folder>.md` and `.jpg` (sheets not published) | no |
| [labeler_check.py](archive/labeler_check.py) | Which labeller should box the 77 other classes on generated images, and at what threshold? | one-off probe | predictions cached in `runs/labeler_check`; see the script | no |
| [layout_probe.py](archive/layout_probe.py) | Day-0 probe: does FLUX 3 Klein put the object where the box in the prompt says? Also `make layout-probe`. | one-off probe | see the script | no |
| [lr_probe2_queue.sh](archive/lr_probe2_queue.sh) | Second learning-rate probe: the same curve with `warmup_bias_lr = 0`, to separate the two effects. | one-off probe | see the script | no (waits for bears_queue.sh to end) |
| [modes_test_queue.sh](archive/modes_test_queue.sh) | D_test for the three single-mode runs (26 judged images each). | one-off probe | see the script | no (waits for compare_queue.sh to end) |
| [night.sh](archive/night.sh) | The first overnight queue: baselines, their report, the generation smoke test, the fine-tuning curve. | one-off probe | see the script | no (waits until no other training runs) |
| [night2_queue.sh](archive/night2_queue.sh) | Night of 2026-11-13: one local planner run, then the day-7 ablations on the judged day-4 pool. | one-off probe | see the script | yes: a line starting with `EXIT` in `runs/size_check.log`; no script here writes it |
| [night3_queue.sh](archive/night3_queue.sh) | Night 3: waits for Claude Code planner v3 (run 4), scores its models, retrains for training noise, then the reports. | one-off probe | the ablation, split-agreement and noise reports: [ablations.md](../reports/ablations.md), [dev_negatives.md](../reports/dev_negatives.md), [noise.md](../reports/noise.md) | yes: a Claude Code session; waits up to 5 h for its report, `runs/agent/claude_planner_v3_report.md` |
| [night4_queue.sh](archive/night4_queue.sh) | Day-8 queue: D_test2, the targeting test, data seeds 1 and 2, and the replay baselines. | one-off probe | see the script | no |
| [noise_report.py](archive/noise_report.py) | How noisy is one training, and does planner run 4 beat the static pool it builds on? | one-off probe | [reports/noise.md](../reports/noise.md) | no |
| [pr_report.py](archive/pr_report.py) | Precision, recall and false alarms of trained models on D_dev and D_test, beyond AP. | one-off probe | [reports/pr_dev_test.md](../reports/pr_dev_test.md), and sheets of false alarms in `runs/pr/` | no |
| [rejudge.py](archive/rejudge.py) | Judges a pseudo-labelled folder again with the current judge, keeping its labels: judge v2 on the pool the person labelled. | one-off probe | see the script | no |
| [replay_baseline.py](archive/replay_baseline.py) | Forgetting: a baseline with 6 or 15 times the replay images, the same 60 real images and 1000 steps. | one-off probe | `data/yolo/ft_n20_s0_rp<F>.txt`; then it trains and scores that baseline | no |
| [size_check.py](archive/size_check.py) | Day 6: can the generators draw a small target object, and do the labeller and the judge keep it? | one-off probe | `reports/size_check_<class>_<size>.md` and `.jpg` (sheet not published) | no |
| [split_agreement.py](archive/split_agreement.py) | Does D_dev with realistic negatives rank models like D_test, better than D_dev alone? | one-off probe | [reports/dev_negatives.md](../reports/dev_negatives.md) | no |
| [test2_build.py](test2_build.py) | D_test2: a second, untouched test set from train2017, with 6 to 20 times D_test's objects per class. | helper | `data/yolo/test2.txt`, `test2.yaml` and `test2.json`, with the downloaded images and their labels | no |
| [test_eval.py](test_eval.py) | The final measurement: chosen models on D_test (or another split), once, outside the agent. | in docs/reproduce.md | per-class AP in DuckDB (`det_ap`) | no |
| [train_synth.py](train_synth.py) | Fine-tunes on real, replay and judged generated images, outside the agent, and compares with the baseline on D_dev. | in docs/reproduce.md | see the script | no |
| [untargeted_pool.py](archive/untargeted_pool.py) | The targeting test's control: template-prompt images in the same number and mix as planner run 4's. | one-off probe | `runs/gen/untargeted` and `runs/gen/untargeted_82` | no |

## Experiment B: generated images and look-alikes

The bear/panda detector and its hand-made arms: the start set, the control and the generated
look-alikes ([docs/experiment_b.md](../docs/experiment_b.md)).

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [bears2_queue.sh](archive/bears2_queue.sh) | Round 2: generated look-alikes with no box against a control of more bears and pandas, on data seeds 0 to 2. | one-off probe | [reports/bears_negatives.md](../reports/bears_negatives.md) | yes: `runs/bears2_ready`; no script creates it |
| [bears_label_check.py](archive/bears_label_check.py) | Checks the Open Images bear and panda boxes with the VLM; the disagreements go on review sheets. | one-off probe | `runs/bears_check/verdicts.csv`, [reports/bears_label_check.md](../reports/bears_label_check.md), `runs/bears_check/review_*.jpg` | no; the decisions on its sheets go to [label_fixes.json](../data/yolo_bears/label_fixes.json) |
| [bears_queue.sh](archive/bears_queue.sh) | Round 1, after the night queue: generates, labels, trains and reports. | one-off probe | see the script | yes: the reviewed labels ([label_fixes.json](../data/yolo_bears/label_fixes.json), applied by the data builder); before that, an `lr_probe exit=` line in `runs/night.log` that no script here writes |
| [bears_run.py](bears_run.py) | Experiment B end to end, in resumable steps: generate, label, train the arms, report; then the round-2 steps and the figures. | in docs/reproduce.md | [reports/bears.md](../reports/bears.md) (round 1), [reports/bears_negatives.md](../reports/bears_negatives.md) (`report2`), the example sheet and the trade-off chart (`figures`) | no |
| [oi_subset.py](oi_subset.py) | Cuts the rows of the 11 classes the bear and panda sets are built from out of Open Images' train box annotations, a file of about 2 GB, and says whether the result is the file the experiments used. | in docs/reproduce.md | `data/oi/csv/train-annotations-bbox-subset.csv` | no; needs the downloaded annotation file |

## Experiment B: data agent

Claude Code and a local Qwen3.5-9B improve the detector, free and in rounds; in workflow mode,
fixed code runs the rounds and Qwen3.5-9B writes the image sets
([docs/experiment_b.md](../docs/experiment_b.md#an-agent-generates-the-training-images)).

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [build_val.py](build_val.py) | D_val, a second dev split for the rounds: the agent gets its numbers, never its images. Built from its published list of image ids; `--draw` draws it anew. | in docs/reproduce.md | `data/yolo_bears/val.txt` and `val.yaml`; with `--draw`, [data/yolo_bears/ids/val.txt](../data/yolo_bears/ids/val.txt) | no |
| [improve_queue.sh](improve_queue.sh) | The data agent with Claude Code: the start models, then agents a1 and a2 one after the other, their retrains, the report. | in docs/reproduce.md | [reports/improve.md](../reports/improve.md) | yes: a Claude Code session per agent; waits up to 6 h for each one's `final.json` |
| [improve_qwen_queue.sh](improve_qwen_queue.sh) | The same task with the local Qwen3.5-9B agent: runs q1 and q2. | in docs/reproduce.md | [reports/improve.md](../reports/improve.md) | no; it opens the gates and runs the agent itself |
| [agent_loop_figure.py](agent_loop_figure.py) | The tiles of the step-by-step figure in docs/how_it_works.md: images from run a1's logs, with boxes and no text; it checks that each shows what its step says. | in docs/reproduce.md (`make replay`) | [reports/figures/loop/](../reports/figures/loop/) | no |
| [flow_svg.py](flow_svg.py) | The README's opening figure: the agent's loop as an SVG, CSS only and whole in its first frame (only the agent's icon moves), with the start model's false alarms at equal recall and, marked as illustrative, about 20% after the loop. | helper | [reports/figures/agent_flow.svg](../reports/figures/agent_flow.svg) | no |
| [how_svg.py](how_svg.py) | The README's two "How it works" figures, one run in agent mode and one in workflow mode, as animated SVGs, CSS only: who calls the tools, step by step, with the neural networks each step runs. | helper | [reports/figures/how_it_works.svg](../reports/figures/how_it_works.svg), [how_workflow.svg](../reports/figures/how_workflow.svg) | no |
| [improve_run.py](improve_run.py) | The data agent's steps outside the agent: `reference`, `final`, `seed0` and `report`. | in docs/reproduce.md (`seed0`), and in `make verify` (`report`) | [reports/improve.md](../reports/improve.md) | no |
| [rounds_queue.sh](rounds_queue.sh) | The data agent in rounds: Claude Code c1 and c2, then Qwen q1 and q2. | in docs/reproduce.md | [reports/rounds.md](../reports/rounds.md) | yes: a Claude Code session for c1 and for c2; waits up to 7 h for each one's `final.json` (and first for improve_qwen_queue.sh to end) |
| [rounds_run.py](rounds_run.py) | The rounds' steps outside the agent: `reference`, `final`, `roundtest` and `report`. | in docs/reproduce.md (`final`, `report`), and in `make verify` (`report`) | [reports/rounds.md](../reports/rounds.md) | no |
| [workflow_queue.sh](workflow_queue.sh) | One run in workflow mode ([improve/workflow.py](../src/agentic_synth/improve/workflow.py)): fixed code calls the tools round by round and Qwen3.5-9B writes each round's image sets; then the run's scoring, as for the agents. | in docs/reproduce.md | `runs/rounds/<run>/`; [reports/rounds.md](../reports/rounds.md) after `rounds_run.py report` | no |
| [rounds_v2_queue.sh](rounds_v2_queue.sh) | Four more Qwen3.5-9B runs in rounds with the image check v2, one after the other: agent q4, workflow w3, agent q5, workflow w4, each scored as above. q4 and w3 share their generation seeds, and so do q5 and w4. | in docs/reproduce.md | `runs/rounds/<run>/`; [reports/rounds.md](../reports/rounds.md) after `rounds_run.py report` | no |
| [blind_queue.sh](blind_queue.sh) | Blind-discovery runs in workflow mode, the runs given, one after the other (b1 to b5): no tool says what is in the false-alarm photos, and Qwen3.5-9B names them from the photos. Each run is scored as above. | in docs/reproduce.md | `runs/rounds/<run>/`; [reports/blind.md](../reports/blind.md) after `blind_report.py` | no |
| [stop2_queue.sh](stop2_queue.sh) | Workflow-mode runs with stop rule v2, blind or not, the runs given, one after the other (b6 to b10, w5 to w9), each scored as above. It shares the blind queue's lock, so one queue runs at a time. | in docs/reproduce.md | `runs/rounds/<run>/`; [reports/blind.md](../reports/blind.md) after `blind_report.py` | no |
| [next_queue.sh](next_queue.sh) | The next queue's runs, the runs given, one after the other: open-loop runs (o1 to o3, mode "open") and blind runs with the server's photo tool and image check v3 (b11 to b13). Each is scored as above; a blind run's kinds go into its naming log first (`blind_kinds.py`). It shares the blind queue's lock. | in docs/reproduce.md | `runs/rounds/<run>/`, `runs/next_queue.log`; [reports/blind.md](../reports/blind.md) after `blind_report.py` | no |
| [blind_kinds.py](blind_kinds.py) | After a blind run from b11 on: each named photo's kind, from the server's log of the photos it showed, into the workflow's naming log, for the report. The workflow itself never reads the kinds. | run by `next_queue.sh` | `runs/rounds/<run>/blind/naming_r<k>.json` | no |
| [blind_report.py](blind_report.py) | The report on those 21 runs, from stored results only: the groups and every run on D_test with the success rule's verdicts, the look step's names next to Open Images' kinds, the look-alikes asked for as bears or pandas, and each run's rounds. | in docs/reproduce.md, and in `make verify` | [reports/blind.md](../reports/blind.md) | no |
| [uncertainty_report.py](uncertainty_report.py) | Intervals next to Experiment B's verdicts, from stored results only: for every scored run the false-alarm and AP differences from the control with a 95% interval over the three data seeds, an interval from the photo counts, the false-alarm clause with a margin of the training-seed noise, and the same per group of runs. It changes no verdict. | in docs/reproduce.md, and in `make verify` | [reports/uncertainty.md](../reports/uncertainty.md) | no |
| [seedcheck_queue.sh](seedcheck_queue.sh) | Trains a1's and a2's image sets again at training seed 0, the control's seed. | in docs/reproduce.md | [reports/improve.md](../reports/improve.md), again | no (waits for rounds_queue.sh to end) |
| [check_eval.py](check_eval.py) | The look-alike check, v1 (the first eight runs) against v2 (every later run, and the code now), on stored images: OWLv2's and the VLM's scores for 1489 of them (`score`), then the report, which uses 1425 (`report`). | in docs/reproduce.md | [reports/check.md](../reports/check.md) | no |
| [check_queue.sh](check_queue.sh) | The four Claude Code runs' image sets with the look-alikes v2 keeps, trained again on data seeds 0-2, then the report. | in docs/reproduce.md | [reports/check.md](../reports/check.md) | no (waits for `check_eval.py score`) |
| [check_retrain.py](check_retrain.py) | check_queue.sh's steps: `lists`, `train`, `val`, `curves` and `summary`. | helper | `runs/checkv2/` | no |

## Experiment B: training supervisor

Claude Code tunes the training recipe; the recipe is then tried on Experiment A
([docs/experiment_b.md](../docs/experiment_b.md#training-supervisor-an-agent-tunes-the-detector)).

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [recipe_transfer.py](recipe_transfer.py) | Does the supervisor's recipe carry over to Experiment A? Steps `eval` and `report`. | helper | [reports/recipe_transfer.md](../reports/recipe_transfer.md) | no |
| [transfer_queue.sh](transfer_queue.sh) | The supervisor's recipe on Experiment A: three trainings, D_test and D_test2, then the report. | in docs/reproduce.md | [reports/recipe_transfer.md](../reports/recipe_transfer.md) | no |
| [tune_queue.sh](tune_queue.sh) | Training supervisor: reference runs, the agent, a random search with the same budget, retrains, the report. | in docs/reproduce.md | [reports/tune.md](../reports/tune.md) | yes: a Claude Code session; waits, with no time limit, for `runs/tune/agent/final.json` |
| [tune_replay.py](tune_replay.py) | A GIF of the supervisor's session, drawn from its logs. | in docs/reproduce.md (`make replay`) | [reports/tune_replay.gif](../reports/tune_replay.gif) | no |
| [tune_run.py](tune_run.py) | The supervisor experiment's steps: `reference`, `random`, `final` and `report`. `report --no-chart` runs on a clone from evidence/ (`make verify`). | in docs/reproduce.md (`make verify`: `report`) | [reports/tune.md](../reports/tune.md) and [reports/tune_runs.png](../reports/tune_runs.png) | no |

## Edge export

The bear/panda detector as ONNX FP32 and INT8 ([docs/edge.md](../docs/edge.md)).

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [demo.py](demo.py) | Runs the bear/panda detector, by default the INT8 edge model, on a few images and draws the boxes. | in docs/reproduce.md (`make demo`) | `runs/demo/demo.jpg` | no |
| [edge_export.py](edge_export.py) | Exports the detector to ONNX FP32 and INT8, and measures accuracy and latency on this Mac. | in docs/reproduce.md (`make edge`) | [reports/edge.md](../reports/edge.md); the ONNX files go to `runs/edge/` | no |

## Shared tools and evidence

| script | what it does | status | writes | manual gate |
|---|---|---|---|---|
| [agent_cost.py](agent_cost.py) | What each agent run cost in time and tokens, from the manifests in evidence/, so it runs on a clone. | in docs/reproduce.md, and in `make verify` | [reports/agent_cost.md](../reports/agent_cost.md) | no |
| [export_evidence.py](export_evidence.py) | Copies the agents' logs from `runs/` into evidence/, with local paths made relative. Meant for the machine that ran the experiments. | in docs/reproduce.md | [evidence/runs/](../evidence/runs/) | no |
| [matched_recall.py](matched_recall.py) | Experiment B at matched recall: false alarms when every model finds as many bears and pandas as the control; the false alarms at 0.25 weighted to the training pool's mix of look-alike kinds; and how much a training seed alone moves each metric. Runs on a clone from evidence/ and the sets' manifest. | in docs/reproduce.md, and in `make verify` | [reports/matched_recall.md](../reports/matched_recall.md) | no |
| [reinfer_test.py](reinfer_test.py) | Experiment B's models on D_test again at conf 0.01: false alarms and misses at every threshold, checked against the stored results at 0.25. | in docs/reproduce.md | `runs/reinfer/` (curves exported to evidence/) | no |
| [val_metrics.py](val_metrics.py) | Experiment B's models with Ultralytics' validation on D_test (P, R, mAP50, mAP50-95), and a confusion matrix at conf 0.25 from the stored detections. | in docs/reproduce.md | `runs/val_metrics/` (summary exported to evidence/) | no |
| [val_report.py](val_report.py) | The detection metrics per arm, with each arm's generated images, from the validation summary. Runs on a clone from evidence/. | in docs/reproduce.md, and in `make verify` | [reports/val_metrics.md](../reports/val_metrics.md) | no |
| [save_models.sh](save_models.sh) | Quantizes the generators to 8 bits once and saves them. FLUX 3 Klein is gated: `hf auth login` first. | in docs/reproduce.md (`make save-models`) | `models/` | no |
| [smoke_models.py](archive/smoke_models.py) | Day-0 smoke test: the VLM judge and the open-vocabulary labeller load and answer on one image. | one-off probe | see the script | no |
