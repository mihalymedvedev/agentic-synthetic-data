# Architecture

Where things are in the code, what a run's files mean, and how to add a run or rebuild a report.
[README.md](README.md) has the results and [docs/reproduce.md](docs/reproduce.md) the commands.

## The parts

An agent, or fixed code, calls the tools of an MCP server. The server starts each generation and
training as a job in a process of its own, and reads the budget and the round verdicts back from
the job folders. Scripts outside the agent score what it submitted on D_test and write the reports
from the stored results.

```
MCP client (Claude Code, improve/qwen_agent.py, or improve/workflow.py)
   | tool calls over stdio
improve/server.py --- improve/jobs.py + jobrunner.py --> improve/worker.py  (one job at a time)
   | calls.jsonl, final.json          spec.json                result.json
runs/<improve|rounds>/<run>/...  --> scripts/*_run.py (D_test) --> reports/*.md
   | scripts/export_evidence.py
evidence/runs/...                --> make verify: the reports again, with no model
```

## Modules of `src/agentic_synth`

| module | what it does |
|---|---|
| `config.py` | Paths, the device, the model registry ([configs/models.toml](configs/models.toml)) and the run registry ([configs/runs.toml](configs/runs.toml)). `ASD_RUNS_DIR` puts another folder in the place of `runs/`. |
| `jobrunner.py` | A job as its folder (`Run`), the lock that allows one job at a time, the start of a worker process, and the atomic write of a result. Shared by `improve/` and `tune/`. |
| `tool_log.py` | Wraps a server's tools so that every call leaves a line in `calls.jsonl`. |
| `boxes.py`, `metrics.py`, `db.py` | Box formats and IoU; judge-against-person agreement; the DuckDB store of Experiment A and of every training (local, not in git). |
| `improve/` | Experiment B, the data agent. Listed below. |
| `tune/` | The training supervisor: `server.py` (MCP server `asd-tune`), `runner.py` (tuning runs on disk), `worker.py` (one training), `space.py` (the recipe's knobs and ranges). |
| `mcp_server.py`, `agent/`, `tools/` | Experiment A: the MCP server `asd-mcp`, the planner loop with its budget (`agent/loop.py`, `budget.py`, `planners.py`), and the tools (`generate`, `label`, `judge`, `train`, `failures`, `prompts`). `improve/worker.py` reuses `tools/generate.py` to draw images. |
| `data/` | The photo sets: COCO for Experiment A (`coco.py`, `splits.py`, `build.py`), Open Images bears and pandas for Experiment B (`bears.py`). |
| `models/` | Wrappers for OWLv2 (`owlv2.py`) and Qwen3.5-9B (`vlm.py`): load once, work on a batch, free. |
| `detector/` | YOLO26n training and evaluation (`yolo.py`), Experiment B's counts at confidence 0.25 (`bears_eval.py`), the baseline report (`report.py`). |
| `bench/` | Generator speed and memory on this Mac. |

`improve/`:

| module | what it does |
|---|---|
| `server.py` | MCP server `asd-improve`: the nine tools, the task text, the budget, the round reports. `Session` is a normal run, `BlindSession` a blind one. Imports the MCP library. |
| `rules.py` | The stop rules (v1, v2), the best model on D_val and the submit rule, as pure functions of D_val results. No MCP import, no file access. |
| `jobs.py` | `Arm`: a run's jobs on disk, what counts against the budget, the start of a job. |
| `worker.py` | One job in its own process: `generate` (draw, then the image check), `train` (the start set plus chosen sets, then scoring), `analyze` (score existing weights). |
| `check.py` | The look-alike image check, v1 and v2, and the plan check of a set's captions. |
| `analysis.py` | A model's mistakes on a split image by image, the failure sheets, the curves behind equal recall, and `success`, the success rule on D_test. |
| `qwen_agent.py` | The local agent: Qwen3.5-9B drives the same tools as a Claude Code session. |
| `workflow.py` | Workflow mode: fixed code calls the tools round by round, Qwen3.5-9B writes each round's image sets. In a blind run it also asks the model what each false-alarm photo shows. |

## A run's files

`runs/improve/<run>/` holds a free-mode run, `runs/rounds/<run>/` a run in rounds or in workflow
mode. `runs/` is local; [evidence/runs/](evidence/README.md) is its published copy, same layout,
without images, predictions, worker logs and weights.

| file | written by | read by |
|---|---|---|
| `<job>/spec.json` | `Arm.start` (`jobs.py`, through `jobrunner.spawn`), once, before the worker starts: `kind` (generate, train, analyze), `arm`, `job_id`, `charged`, `started`, and the tool call's arguments (subject, n, mode and captions of a set; set ids, data seed, training seed and splits of a training). | The worker; the server (budget, `status`, round verdicts); the report scripts. |
| `<job>/result.json` | The worker, once, when the job ends (`jobrunner.write_json`, whole file or none): `state` (finished, failed) and `minutes`; for a set `n_generated`, `n_kept`, the drop reasons; for a model `weights` and one block per scored split (`dev`, `val`, `test`: AP, false alarms with their counts overall and by kind, misses). If the worker died, `jobs.result_of` writes a failed result. | The server (`wait`, `evaluate`, the budget), `workflow.py`, `scripts/improve_run.py`, `rounds_run.py`, `blind_report.py`, `uncertainty_report.py`. |
| `<job>/kept.txt`, `preds_<split>.json` | The worker: the images that passed the check; a model's detections per image at 0.25 (local only). | The server: `train` gives the kept lists to the training, and `show_failures` draws its sheets from the detections. |
| `calls.jsonl` | The server, one line per tool call (`tool_log.logged`). | `export_evidence.py` (the manifests), the reports (call counts, run times), the tests that replay the stored runs. |
| `final.json`, `report.md` | The server's `submit_final`, once: the submitted model, its image sets and training seed, the images and trainings used, and in rounds every round's D_dev and D_val numbers; the agent's own report. | `improve_run.py final`, `rounds_run.py final` (retrain on data seeds 1 and 2, score on D_test), the reports. |
| `agent.jsonl` | `qwen_agent.py`: the local agent's turns. | `export_evidence.py` (the manifests' token totals), the reports. |
| `workflow/rounds.json` | `workflow.py`, after every round: the round's sets, model, D_dev and D_val results, the server's round report, `stop`, and under stop rule v2 the verdict (`prev`, `weak`, `weak_run`, `best`, `submit`). A restart resumes from it. | `workflow.py` (resume, the submit rule), `blind_report.py`, tests that replay the stored runs. |
| `workflow/r<k>/` | `workflow.py`: the planner's prompt, each answer, the accepted plan, the jobs started. | `blind_report.py` (how many answers the plan check sent back), tests that replay the plan check. |
| `blind/shown.jsonl`, `blind/naming_r<k>.json` | The blind server (what `show_failures` showed, with Open Images' kinds; local only) and `workflow.py` (the model's name for each photo next to the kind). | `workflow.py` reads `shown.jsonl` to know which photos to name; `blind_report.py` reads the names. No tool reads either out. |

Job ids: `gNN` is an image set, `tNN` a training. The folders `reference/` (start0, start1),
`final/` (`<run>_d0`, `_d1`, `_d2`: the submitted model, and its sets on data seeds 1 and 2;
`<run>_t<k>_d0`: its sets on data seed 0 at training seed k, the model the tables use there,
configs/runs.toml `seed0`) and `roundtest/` hold the jobs that scripts start outside the agent. A tuning run, in
`runs/tune/<arm>/<run>/`, has `spec.json`, `progress.jsonl`, `result.json` and a `stop` file.

## The run registry, and adding a run

[configs/runs.toml](configs/runs.toml) has one `[[run]]` entry per agent run; the file's header
explains every key. The server reads its arms, generation seeds, blind runs and stop-rule version
from it, the report scripts their rows, and the evidence export its manifests. To add a run:

1. Add its entry: `arm`, `mode` (free, rounds, workflow), `model`, `check`, and a `seed_base` no
   other run has. Set `blind = true` or `stop = 2` if it is that kind of run. The server refuses
   an arm that has no entry.
2. Run it and score it. Workflow mode: `zsh scripts/workflow_queue.sh <arm>` (`blind_queue.sh`,
   `stop2_queue.sh` take several arms). An agent: the queues and prompts in
   [docs/reproduce.md](docs/reproduce.md). Scoring is `scripts/rounds_run.py final <arm>`
   (`improve_run.py final <arm>` in free mode).
3. Fill in what the run left: `boxed` and `no_box` (the kept images of its submitted sets) and
   `scored` (where its three D_test results are).
4. `uv run python scripts/export_evidence.py`, then the report scripts, then `make check`.
   Tests compare the registry with evidence/ and pin the list of runs and seeds
   ([tests/test_config.py](tests/test_config.py)), so the new run goes in there too.

A run that is not blind and has `listed = true` (the default) goes into the first reports'
tables, which also need its models scored at equal recall (`scripts/reinfer_test.py`). A blind
run, or one with `listed = false`, goes into [reports/blind.md](reports/blind.md) only.
[reports/uncertainty.md](reports/uncertainty.md) takes every run that has three D_test results.

## Where the rules are

- **Stop rules and submit rule:** [improve/rules.py](src/agentic_synth/improve/rules.py), the only
  implementation. `server.py` (`round_verdict`) applies it to a run's job folders and words the
  round report, `workflow.py` stops and submits by it, and `rounds_run.py` and `blind_report.py`
  work the verdicts out again from stored D_val results. The constants are `STOP_AP`, `STOP_FA`,
  `PATIENCE` and `BEST_AP`. They are part of the experiments: the task text and the stored runs
  quote them.
- **Success rule:** `success` in [improve/analysis.py](src/agentic_synth/improve/analysis.py),
  on D_test against the control. Fixed before the runs; the reports only apply it.
- **Image check:** [improve/check.py](src/agentic_synth/improve/check.py).
- **Tool surface:** the tools' names, descriptions and arguments are pinned in
  `tests/tool_surface*.json`. A changed word there is a change of the experiment's setup.

## Rebuilding the reports

`make verify` runs the eight report scripts that read no model with `ASD_RUNS_DIR=evidence/runs`
and fails if a byte of `reports/` differs from git's index: `agent_cost.py`, `matched_recall.py`,
`val_report.py`, `improve_run.py report`, `rounds_run.py report`, `blind_report.py`,
`uncertainty_report.py` and `tune_run.py report --no-chart`. A new or changed file in `reports/`
has to be staged first: the check stops on unstaged changes, and git does not compare a file it
does not track. The other reports need the local `runs/`, the models or the DuckDB file;
[reports/README.md](reports/README.md) names the script behind each one.
