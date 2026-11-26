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
| `runs/tune/agent` | B training supervisor: Claude Code |
| `runs/tune/random` | the random search with the same step budget |
| `runs/*/reference` | the start models and the default recipe, scored on the dev splits |
| `runs/*/final`, `runs/rounds/roundtest` | the submitted models and their retrains, outside the agent, scored on D_test |
| `runs/reinfer` | the README table's models on D_test again at conf 0.01: the curves behind the equal-recall numbers |
| `runs/val_metrics` | the same models' Ultralytics P, R, mAP and confusion matrices |
| `runs/bears` | the hand-made arms of experiment B (start set and controls) |
| `runs/agent` | experiment A: the local planner's logs and both planners' reports |

Run names: `improve/a1` and `a2` are Opus 5.5's free runs 1 and 2, `improve/q1` and `q2` Qwen's;
`rounds/c1` and `c2` are Opus 5.5's runs in rounds, `rounds/q1` to `q5` Qwen's, and
`rounds/w1` to `w4` the workflow mode's. In `final/`, `<run>_d1` is the run's submitted image
sets trained on data seed 1 (`_d0`: the agent's own model), and `<run>_t0_d1` the same trained at
training seed 0.

Three reports can be rebuilt from this folder on a fresh clone, byte for byte, by
`scripts/agent_cost.py`, `scripts/matched_recall.py` and `scripts/val_report.py`.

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
  library's "Error executing tool". No call in these runs is one.
- **`agent.jsonl`** (Qwen only): the planner's turns, including its thinking, its text and the
  token counts.
- **`final.json`**: the model the agent submitted. **`report.md`**: its own report; in
  workflow mode, the code's one-line note.
- **`workflow/`** (workflow mode only): `rounds.json`, the code's record of each round, and
  one folder per round: `prompt.txt`, the text the planner read (the failure sheets went
  with it as images); `planner_raw_N.txt`, each of its answers with the thinking; `plan.json`,
  the answer that passed the plan check; `jobs.json`, the jobs started from it.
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
