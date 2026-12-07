# Reports

Every file in this folder and in `figures/`, by experiment: what it shows, what wrote it, and
which pages link to it. [README.md](../README.md) and the pages in [docs/](../docs/) tell the
story; these files hold the numbers.

Reports that an agent wrote itself are marked in the *agent-written* column. They are kept
unedited as evidence, and match the copies in [evidence/](../evidence/README.md).

Fourteen image sheets and one figure are kept locally, not published. They are large
intermediate images, or they show dataset photos whose licences do not allow redistribution.

- **Not published:**
  - `box_source.jpg`, `box_source_parking_meter.jpg`, `box_source_stop_sign.jpg`;
  - `gen_smoke_free.jpg`, `gen_smoke_insert.jpg`, `gen_smoke_layout.jpg`;
  - `judge_agreement.jpg`;
  - `label_judge_gen-20261112-234053-61c617.jpg`, `label_judge_gen-20261112-234453-43be30.jpg`,
    `label_judge_judge_pool.jpg`, `label_judge_smoke.jpg`, `label_judge_untargeted.jpg`;
  - `layout_probe.jpg`, `size_check_fire_hydrant_small.jpg`;
  - `figures/misplaced.jpg`: insert-mode images, which edit COCO photos.

  The reports that go with them stay here.
- **Written by:** the script that writes the file, and the step of the script where it has
  steps. "By hand" where no script writes it. The scripts are listed in
  [scripts/README.md](../scripts/README.md).
- **Cited in:** [README.md](../README.md) and the pages in [docs/](../docs/) that link to the
  file.
- **Agent-written:** an agent's report is its own claim.
  [docs/agent_problem.md](../docs/agent_problem.md) shows where such a report and the agent's
  log disagree.

## Experiment A: three rare COCO classes

| report | what it shows | written by | cited in | agent-written |
|---|---|---|---|---|
| [ablations.md](ablations.md) | Every generated-data training next to its baseline: seeds, judge on or off, share, mode, N, planners against static samples; D_dev, D_test, D_test2, and the SQL. | [ablation_report.py](../scripts/ablation_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ablation_agents.png](ablation_agents.png) | Chart: the planners' image sets against static images of the same size, on D_dev, D_dev + negatives, D_test and D_test2. | [ablation_report.py](../scripts/ablation_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ablation_mode.png](ablation_mode.png) | Chart: AP gain per generation mode, and AP gain per GPU hour of generation. | [ablation_report.py](../scripts/ablation_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ablation_n.png](ablation_n.png) | Chart: D_dev AP against the number of real images, real only and real + 136 generated. | [ablation_report.py](../scripts/ablation_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ablation_share.png](ablation_share.png) | Chart: AP gain against the share of generated images. | [ablation_report.py](../scripts/ablation_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [agent_claude_code.md](agent_claude_code.md) | Claude Code's own report as the planner, run 3: 120 images, 57 passed the judge, 3 trainings. | the Claude Code planner (run 3); copied here by hand | [docs/experiment_a.md](../docs/experiment_a.md) | yes: Claude Code |
| [agent_claude_code_v3.md](agent_claude_code_v3.md) | Claude Code's own report as the planner, run 4, on top of the static pool: 82 images added. | the Claude Code planner (run 4); copied here by hand | [docs/experiment_a.md](../docs/experiment_a.md) | yes: Claude Code |
| [baseline.md](baseline.md) | Real-only fine-tunes at N = 20, 50 and 100, three seeds each, on D_test and D_dev; the old recipe for comparison. | `asd-report-baseline` ([detector/report.py](../src/agentic_synth/detector/report.py)) | not cited | no |
| [box_source.md](box_source.md) | Fire hydrant: how close the requested box and the OWLv2 and Qwen3.5 boxes are, on real images and on FLUX 3 twins. Its sheet is not published. | [box_source_check.py](../scripts/archive/box_source_check.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [box_source_parking_meter.md](box_source_parking_meter.md) | The same for parking meter. Its sheet is not published. | [box_source_check.py](../scripts/archive/box_source_check.py) | not cited | no |
| [box_source_stop_sign.md](box_source_stop_sign.md) | The same for stop sign. Its sheet is not published. | [box_source_check.py](../scripts/archive/box_source_check.py) | not cited | no |
| [day8.md](day8.md) | D_test2 against the other splits, training-seed ranges, the main comparisons on D_test2, the targeting test, more replay. | [day8_report.py](../scripts/archive/day8_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [dev_negatives.md](dev_negatives.md) | How well D_dev, D_dev + 2000 and D_dev + 5000 negatives rank 12 models like D_test. | [split_agreement.py](../scripts/archive/split_agreement.py); dev_negatives.py only builds the split | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ft_curve.md](ft_curve.md) | Learning curve on D_dev with the default optimizer: 2000 steps, N = 20, 50 and 100, and where it levels off. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve.csv](ft_curve.csv) | The per-checkpoint numbers behind ft_curve.md. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve.png](ft_curve.png) | Chart: target AP per class and base-class mAP against the steps. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve_adamw1e-3.md](ft_curve_adamw1e-3.md) | The same curve with AdamW, lr0 0.001: 1000 steps, N = 20 and 100. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve_adamw1e-3.csv](ft_curve_adamw1e-3.csv) | Its per-checkpoint numbers. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve_adamw1e-3.png](ft_curve_adamw1e-3.png) | Its chart. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve_adamw1e-3_wb0.md](ft_curve_adamw1e-3_wb0.md) | The same with no bias warmup: the recipe Experiment A uses. | [ft_curve.py](../scripts/archive/ft_curve.py), from [lr_probe2_queue.sh](../scripts/archive/lr_probe2_queue.sh) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [ft_curve_adamw1e-3_wb0.csv](ft_curve_adamw1e-3_wb0.csv) | Its per-checkpoint numbers. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [ft_curve_adamw1e-3_wb0.png](ft_curve_adamw1e-3_wb0.png) | Its chart. | [ft_curve.py](../scripts/archive/ft_curve.py) | not cited | no |
| [gen_smoke.md](gen_smoke.md) | Generation smoke test: images and median seconds per image in each mode. Its three sheets are not published. | [gen_smoke.py](../scripts/archive/gen_smoke.py) | not cited | no |
| [judge_agreement.md](judge_agreement.md) | The judge against a person on 187 images: precision, recall, Cohen's kappa, both judge versions and the 65 images judge_probe.py held out, a threshold sweep, each class and mode. Its sheet is not published. | [judge_agreement.py](../scripts/archive/judge_agreement.py) | [README.md](../README.md), [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [judge_probe.md](judge_probe.md) | Candidate judge checks against the person's labels: chosen on 122 dev images, scored on 65 held out. | [judge_probe.py](../scripts/archive/judge_probe.py) `eval` | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [label_judge_gen-20261112-234053-61c617.md](label_judge_gen-20261112-234053-61c617.md) | Labeller and judge on the size check's 8 small layout-mode hydrants: 8 kept, 8 passed. Its sheet is not published. | [label_judge.py](../scripts/label_judge.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [label_judge_gen-20261112-234453-43be30.md](label_judge_gen-20261112-234453-43be30.md) | The same on the 8 small insert-mode hydrants: 6 kept, 2 passed. Its sheet is not published. | [label_judge.py](../scripts/label_judge.py) | not cited | no |
| [label_judge_judge_pool.md](label_judge_judge_pool.md) | Labeller and judge on the 243-image day-4 pool, for each class and mode. Its sheet is not published. | [label_judge.py](../scripts/label_judge.py) | not cited | no |
| [label_judge_smoke.md](label_judge_smoke.md) | Labeller and judge on the smoke-test images, 4 per class and mode. Its sheet is not published. | [label_judge.py](../scripts/label_judge.py) | not cited | no |
| [label_judge_untargeted.md](label_judge_untargeted.md) | Labeller and judge on the targeting test's template-prompt images. Its sheet is not published. | [label_judge.py](../scripts/label_judge.py) | not cited | no |
| [labeler_check.md](labeler_check.md) | The base detector against OWLv2 as the labeller of the 77 other classes: precision, recall and F1 per threshold. | [labeler_check.py](../scripts/archive/labeler_check.py) | not cited | no |
| [noise.md](noise.md) | Training noise: the same images at three training seeds or as three samples, and planner run 4 on top of the pool. | [noise_report.py](../scripts/archive/noise_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [pr_dev_test.md](pr_dev_test.md) | Precision, recall and false alarms per model and class, on D_dev, D_dev + 5000 negatives and D_test. | [pr_report.py](../scripts/archive/pr_report.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [size_check_fire_hydrant_small.md](size_check_fire_hydrant_small.md) | Small fire hydrants in each mode: kept, passed, requested and labelled size. Layout mode: 0 of 8 kept. Its sheet is not published. | [size_check.py](../scripts/archive/size_check.py) | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [figures/extra_boxes.jpg](figures/extra_boxes.jpg) | Crops of extra boxes with the judge's score: blobs and other signs score near 0, real parking meters near 1. | by hand | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [figures/modes.jpg](figures/modes.jpg) | Generated images that passed the judge: rows free and layout, one column per class. The insert-mode row is not published. | by hand | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [figures/pm_fix.jpg](figures/pm_fix.jpg) | Parking meters: the head + pole box in red, the head box in green. | by hand | [docs/experiment_a.md](../docs/experiment_a.md) | no |
| [figures/small.jpg](figures/small.jpg) | Small fire hydrants in layout mode, with their pseudo-labels. | by hand | [docs/experiment_a.md](../docs/experiment_a.md) | no |

## Experiment B: bear and panda, and the agents

| report | what it shows | written by | cited in | agent-written |
|---|---|---|---|---|
| [bears.md](bears.md) | Round 1 on D_test, data seed 0: real, generated and mixed arms; AP, bear/panda confusion, false alarms on look-alikes. | [bears_run.py](../scripts/bears_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [bears_label_check.md](bears_label_check.md) | Qwen3.5's answer against the Open Images label on 801 bear and panda box crops: 94 disagreements. | [bears_label_check.py](../scripts/archive/bears_label_check.py) | not cited | no |
| [bears_negatives.md](bears_negatives.md) | Round 2: generated look-alikes with no box against a control of more bears and pandas, on three data seeds; false alarms by look-alike. | [bears_run.py](../scripts/bears_run.py) `report2` | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [bears_tradeoff.png](bears_tradeoff.png) | Chart: AP against the share of look-alike images with a detection, per arm, at 10 and 50 real images per class. | [bears_run.py](../scripts/bears_run.py) `figures` | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [check.md](check.md) | The look-alike check: v1 (the first eight runs) against v2 (every later run, and the code now) on 1425 stored images, and the Claude Code runs' image sets retrained with the look-alikes v2 keeps. | [check_eval.py](../scripts/check_eval.py) `report` | [README.md](../README.md), [docs/agent_problem.md](../docs/agent_problem.md), [docs/experiment_b.md](../docs/experiment_b.md), [docs/how_it_works.md](../docs/how_it_works.md) | no |
| [improve.md](improve.md) | The data agent, free: what a1 and a2 (Claude Code) and q1 and q2 (Qwen) did, their D_test results, and the training-seed check. | [improve_run.py](../scripts/improve_run.py) `report` | [README.md](../README.md), [docs/agent_problem.md](../docs/agent_problem.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [improve_a1_report.md](improve_a1_report.md) | Agent a1's own report on its run. | the agent; copied by [improve_run.py](../scripts/improve_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Claude Code |
| [improve_a2_report.md](improve_a2_report.md) | Agent a2's own report on its run. | the agent; copied by [improve_run.py](../scripts/improve_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Claude Code |
| [improve_q1_report.md](improve_q1_report.md) | Run q1's own report. | the agent; copied by [improve_run.py](../scripts/improve_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [improve_q2_report.md](improve_q2_report.md) | Run q2's own report. | the agent; copied by [improve_run.py](../scripts/improve_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [figures/loop/](figures/loop/) | The tiles of the step-by-step figure in docs/how_it_works.md, with no text on them: images from run a1's logs for each step of the loop (two false alarms and a miss, the images generated for them, the check, the retrained model). Three are Open Images photos ([ATTRIBUTION.md](ATTRIBUTION.md)). | [agent_loop_figure.py](../scripts/agent_loop_figure.py) | [docs/how_it_works.md](../docs/how_it_works.md), [README.md](../README.md) | no |
| [figures/bearning/](figures/bearning/) | The tiles of the README's Active bearning table, one generated image each, 400 × 300: two bears and two giant pandas from the start set with their OWLv2 boxes, and a red panda, a raccoon, a skunk and a dog from the 136 look-alikes, picked by eye. | [bears_run.py](../scripts/bears_run.py) `tiles` | [README.md](../README.md) | no |
| [figures/agent_flow.svg](figures/agent_flow.svg) | The README's opening figure: the agent's loop as an SVG that is whole in its first frame (only the agent's icon moves, CSS only), with the start model's false alarms at equal recall and, marked as illustrative, about 20% after the loop. | [flow_svg.py](../scripts/flow_svg.py) | [README.md](../README.md) | no |
| [figures/how_it_works.svg](figures/how_it_works.svg) | The README's "How it works" figure: one run as an animated SVG, the agent's tool calls step by step and the neural networks each step runs. | [how_svg.py](../scripts/how_svg.py) | [README.md](../README.md) | no |
| [figures/how_workflow.svg](figures/how_workflow.svg) | The README's workflow-mode figure: fixed code calls the tools in the same order every round, and Qwen3.5-9B only writes each round's image sets. | [how_svg.py](../scripts/how_svg.py) | [README.md](../README.md) | no |
| [recipe_transfer.md](recipe_transfer.md) | The supervisor's recipe on Experiment A against A's own recipe, on D_dev, D_test and D_test2, three data seeds. | [recipe_transfer.py](../scripts/recipe_transfer.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [rounds.md](rounds.md) | The data agent in rounds: each run's rounds on D_dev and D_val with the stop rule, D_val against D_test round by round, the D_test results. | [rounds_run.py](../scripts/rounds_run.py) `report` | [README.md](../README.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [rounds_c1_report.md](rounds_c1_report.md) | Run c1's own report. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Claude Code |
| [rounds_c2_report.md](rounds_c2_report.md) | Run c2's own report. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Claude Code |
| [rounds_q1_report.md](rounds_q1_report.md) | Run q1's own report, in rounds. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [rounds_q2_report.md](rounds_q2_report.md) | Run q2's own report, in rounds. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [rounds_q3_report.md](rounds_q3_report.md) | Run q3's own report, in rounds, with the image check v2. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [rounds_q4_report.md](rounds_q4_report.md) | Run q4's own report, in rounds, with the image check v2. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [rounds_q5_report.md](rounds_q5_report.md) | Run q5's own report, in rounds, with the image check v2. | the agent; copied by [rounds_run.py](../scripts/rounds_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Qwen3.5-9B |
| [blind.md](blind.md) | Workflow mode's 21 later runs: blind discovery (b1 to b13), stop rule v2 (b6 to b13, w5 to w9), the server's photo tool and image check v3 (b11 to b13), and the open loop (o1 to o3). The groups on D_test with the verdicts of the success rule and of the rule with a minimum effect, what the look step called the false-alarm photos next to Open Images' kinds, the look-alikes asked for as bears or pandas, and each run's rounds on D_dev and D_val. | [blind_report.py](../scripts/blind_report.py) | [README.md](../README.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [uncertainty.md](uncertainty.md) | Uncertainty next to the verdicts of all 36 runs. For each run, the false-alarm and AP differences from the control with a 95% interval over the three data seeds, an interval from the counts of D_test photos with a detection (unpaired: evidence/ has no detections per photo), whether the rule's false-alarm clause holds with a margin of the training-seed noise, and how far AP is from the rule's limit; the same per group of runs. Last, the rule read against the mean of the control's models at training seeds 0, 1 and 2, in place of one model, and the rule with a minimum effect fixed for b11 to b13 and o1 to o3. The rule and the verdicts are the other reports'. | [uncertainty_report.py](../scripts/uncertainty_report.py) | [README.md](../README.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [tune.md](tune.md) | Training supervisor: every tuning run on D_dev, both tuners' picks, and the picks on D_test and D_dev over three data seeds. | [tune_run.py](../scripts/tune_run.py) `report` | [README.md](../README.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [tune_agent_report.md](tune_agent_report.md) | The supervisor agent's own report. | the agent; copied by [tune_run.py](../scripts/tune_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | yes: Claude Code |
| [tune_replay.gif](tune_replay.gif) | Animation of the supervisor's session, drawn from its logs, ending with the held-out result. | [tune_replay.py](../scripts/tune_replay.py) | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [tune_runs.png](tune_runs.png) | Chart: every tuning run on D_dev, and the picks on D_test. | [tune_run.py](../scripts/tune_run.py) `report` | [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [figures/bears_examples.jpg](figures/bears_examples.jpg) | Generated training images: the set S with its OWLv2 boxes, and look-alikes with no box. | [bears_run.py](../scripts/bears_run.py) `figures` | [docs/experiment_b.md](../docs/experiment_b.md) | no |

## Edge export

| report | what it shows | written by | cited in | agent-written |
|---|---|---|---|---|
| [edge.md](edge.md) | PyTorch, ONNX FP32 and ONNX INT8 side by side: file size, D_test AP, false alarms, misses and latency on the M3 Max. | [edge_export.py](../scripts/edge_export.py) | [docs/edge.md](../docs/edge.md) | no |

## Both experiments

| report | what it shows | written by | cited in | agent-written |
|---|---|---|---|---|
| [agent_cost.md](agent_cost.md) | Time and tokens of every agent run, Claude Code and Qwen, and the planner's time in workflow mode, from the manifests in evidence/. | [agent_cost.py](../scripts/agent_cost.py) | [docs/how_it_works.md](../docs/how_it_works.md), [docs/reproduce.md](../docs/reproduce.md) | no |
| [matched_recall.md](matched_recall.md) | Experiment B at the control's recall: false alarms of every arm on each data seed. The look-alike kinds in the pool, the training sets and D_test, and every arm's false alarms at 0.25 weighted to the pool's mix. The training-seed noise of AP and the three false-alarm metrics. | [matched_recall.py](../scripts/matched_recall.py), from [reinfer_test.py](../scripts/reinfer_test.py) | [README.md](../README.md), [docs/experiment_b.md](../docs/experiment_b.md) | no |
| [val_metrics.md](val_metrics.md) | Experiment B per arm: generated images, Ultralytics' P, R, mAP50 and mAP50-95 overall and per class, and the confusion matrix at conf 0.25, matched one-to-one at IoU 0.45 as Ultralytics does (the misses in the other reports use IoU 0.5). | [val_report.py](../scripts/val_report.py), from [val_metrics.py](../scripts/val_metrics.py) | [README.md](../README.md), [docs/agent_problem.md](../docs/agent_problem.md) | no |
| [ATTRIBUTION.md](ATTRIBUTION.md) | Licences and credits for the dataset photos in the published images, and which images have none. | by hand | [README.md](../README.md) | no |
| [gen_speed.md](gen_speed.md) | Seconds per image, load time and peak memory of both generators at 512 and 768 px, on the M3 Max. | `asd-bench-gen`, `make bench-gen` ([bench/gen_speed.py](../src/agentic_synth/bench/gen_speed.py)) | [docs/reproduce.md](../docs/reproduce.md) | no |
