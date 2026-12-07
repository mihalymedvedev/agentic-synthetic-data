# Evidence

What the agents did, as the MCP servers and the agent loop logged it. The files are copied from
`runs/`, which is not in git, by [scripts/export_evidence.py](../scripts/export_evidence.py),
with this repo's absolute path replaced by a relative one. The layout is the same as `runs/`.

| folder | what |
|---|---|
| `runs/improve/a1`, `a2` | B data agent, free: Claude Code |
| `runs/improve/q1`, `q2` | B data agent, free: Qwen3.5-9B on the same Mac |
| `runs/rounds/c1`, `c2` | B data agent in rounds: Claude Code |
| `runs/rounds/q1`, `q2` | B data agent in rounds: Qwen3.5-9B |
| `runs/rounds/q3`, `q4`, `q5` | B data agent in rounds: Qwen3.5-9B, with the image check v2 |
| `runs/rounds/w1` to `w4` | B in rounds, workflow mode: fixed code calls the tools, Qwen3.5-9B writes each round's image sets; image check v2 |
| `runs/rounds/w5` to `w9` | the same, with stop rule v2 |
| `runs/rounds/b1` to `b10` | the same as blind discovery: no tool says what is in the false-alarm photos, and Qwen3.5-9B names them from the photos; b6 to b10 with stop rule v2 |
| `runs/rounds/b11` to `b13` | the same as b6 to b10, with the photos from the server's `show_photo` and image check v3 |
| `runs/rounds/o1` to `o3` | the open loop: workflow mode with one round of 150 images, planned before any false alarm |
| `runs/tune/agent` | B training supervisor: Claude Code |
| `runs/tune/random` | the random search with the same step budget |
| `runs/*/reference` | the start models and the default recipe, scored on the dev splits |
| `runs/*/final`, `runs/rounds/roundtest` | the submitted models and their retrains, outside the agent, scored on D_test; on data seed 0 the tables use the retrain at another training seed (`<run>_t<k>_d0`, configs/runs.toml `seed0`) |
| `runs/reinfer` | the README table's models on D_test again at conf 0.01: the curves behind the equal-recall numbers |
| `runs/val_metrics` | the same models' Ultralytics P, R, mAP and confusion matrices |
| `runs/bears` | the hand-made arms of experiment B (start set and controls); `_t<k>`: trained again at training seed k (`scripts/seed_queue.sh`) |
| `runs/agent` | experiment A: the local planner's logs and both planners' reports |
| `runs/rounds_invalid/q1_relative_root` | a discarded attempt, in no report: Qwen3.5-9B's first try at its run 1 in rounds |

Run names: `improve/a1` and `a2` are Opus 5.5's free runs 1 and 2, `improve/q1` and `q2` Qwen's;
`rounds/c1` and `c2` are Opus 5.5's runs in rounds, `rounds/q1` to `q5` Qwen's, and
`rounds/w1` to `w9`, `rounds/b1` to `b13` and `rounds/o1` to `o3` the workflow mode's. In `final/`, `<run>_d1` is the run's submitted image
sets trained on data seed 1 (`_d0`: the agent's own model), and `<run>_t0_d1` the same trained at
training seed 0.

`runs/agent` has four logs of the local planner, and Experiment A reports two runs of it:
- `agent-20261112-235724-60515a` is run 1 and `agent-20261113-122246-002e97` run 2, each with
  its report.
- `agent-20261112-202223-18ca60` is a smoke run of the loop before them: fire hydrant only,
  with a budget of 6 images and no training, 9 minutes, with the report it wrote.
- `agent-20261112-235247-e59300` is a start that was stopped in its first step, after two of
  three failure analyses, five minutes before run 1 began. It has no report.

`runs/rounds_invalid/q1_relative_root` is Qwen's first try at its run 1 in rounds, on
2026-11-17: `calls.jsonl`, each job's `spec.json` and `result.json`, and `manifest.json`. The
harness had started the server with a relative jobs folder, which doubled the path in each
training's data file. All four of its trainings failed on that, after 109 tool calls and 150
generated images, and it submitted nothing. The run was started again with the folder fixed:
that is `runs/rounds/q1`. No report reads the discarded attempt.

`make verify` rebuilds eight reports from this folder on a fresh clone, with no model, and
fails if a byte of `reports/` changes: `agent_cost.md`, `matched_recall.md`, `val_metrics.md`,
`improve.md`, `rounds.md`, `blind.md`, `uncertainty.md` and `tune.md`, with the twelve reports
the agents wrote, which `improve.md`, `rounds.md` and `tune.md` copy from here. It runs each
report's script with `ASD_RUNS_DIR=evidence/runs`, which puts this folder in the place of the
local `runs/` ([config.py](../src/agentic_synth/config.py)). `matched_recall.md` also reads the
photo sets' manifest, [data/yolo_bears/manifest.json](../data/yolo_bears/manifest.json), for the
look-alike kinds' counts.

`uncertainty.md` works from each model's stored counts: how many D_test photos without a bear
or panda got a detection, overall and by kind. Which photos those were is not in this folder
(predictions are not copied, below), so that report has no paired interval over the photos.

In each experiment B agent run:

- **`manifest.json`**: who ran it and how, when, for how long, which tools it called, and its
  token totals.
  - For Claude Code these come from the session's own totals record, read from the
    transcript's metadata.
  - For Qwen they come from `agent.jsonl`.
  - In workflow mode, from the workflow's own record (below) and `calls.jsonl`.
- **`calls.jsonl`**: one line per tool call, as the MCP server received it: `t` (Unix time),
  `tool`, `args`, `result` (the text the agent got back), `seconds`, `error`. The server now
  also marks a call that ended in an exception it did not expect: `error` is true,
  `unexpected` is true, and `result` is the exception's text, where the agent got only the MCP
  library's "Error executing tool". No call in these runs is one. An id that is no job now
  gets the answer "no job <id>". In these runs the agent got the bare id back, in quotes:
  call 12 of `improve/q2` and call 6 of `rounds/q1`.
- **`agent.jsonl`** (Qwen only): the planner's turns, including its thinking, its text and the
  token counts.
- **`final.json`**: the model the agent submitted. **`report.md`**: its own report; in
  workflow mode, the code's one-line note.
- **`workflow/`** (workflow mode only): `rounds.json`, the code's record of each round, and
  one folder per round: `prompt.txt`, the text the planner read (the failure sheets went
  with it as images); `planner_raw_N.txt`, each of its answers with the thinking; `plan.json`,
  the answer that passed the plan check; `jobs.json`, the jobs started from it. In some rounds
  of the later runs also `namer.jsonl`: the planner's answers where the plan check asked it
  whether a caption names its animal by another word. `rounds/b1/workflow/r1/attempt1/` is
  that round's first start, which gave no plan: its prompt, its three answers and a note.
- **`blind/naming_r<k>.json`** (blind runs only): the look step of round k. For each
  false-alarm photo of D_dev that was shown: what Qwen3.5-9B called it, its one-sentence
  description, and the kind Open Images gives the photo, which the planner never got.
- **`gNN/`, `tNN/`, `rNN/`**: one folder per job (generation, training, tuning run).
  - `spec.json` is what was asked.
  - `result.json` is what came back.
  - `kept.txt` lists the images that passed the check.

Not here:
- images, labels, predictions, worker logs and weights;
- the DuckDB file;
- the image sheets the agents were shown, because they show dataset photos;
- the Claude Code session transcripts. Their totals are in `manifest.json`.

Experiment A's Claude Code planners logged their tool calls to the DuckDB file only.

## Checking a claim

Three checks, from a clone:

```bash
# a1 submitted a model trained at training seed 1; the table retrains its images at seed 0
python3 -c "import json; print(json.load(open('evidence/runs/improve/a1/final.json'))['train_seed'])"

# a1's first 60 generated images: how many passed the check
python3 -c "import json; r = json.load(open('evidence/runs/improve/a1/g01/result.json')); print(r['n_kept'], 'of', r['n_generated'])"

# Qwen q2 called train three times, every time with the same images and training seed 0
python3 -c "
import json
for line in open('evidence/runs/improve/q2/calls.jsonl'):
    c = json.loads(line)
    if c['tool'] == 'train': print(c['args']['train_seed'], c['args']['image_sets'])"
```
