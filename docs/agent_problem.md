# A problem with agents: the report said one thing, the log another

**The setup.** In the README's example ([Experiment B](experiment_b.md)), an agent improves a
bear and panda detector through MCP tools:
- it looks at the detector's mistakes, generates images and trains;
- then it submits one model and writes a report of what it did;
- the MCP server logs every tool call it receives (`calls.jsonl`);
- the submitted model is scored outside the agent's tools, on a test set it never sees.

**What went wrong.** The reports of the local agent, Qwen3.5-9B, did not match its logs, in two
of its runs and in two ways. Both runs were in free mode, with the whole budget to use in any
order.

- **A training seed taken for a result.** The training seed is the training's own randomness,
  such as batch order and augmentation; the data and the steps stay the same.
  - In its first run, nothing the agent generated passed the image check, so it trained
    nothing. It compared the two start models it was given, which differ only in their training
    seed: start0 at seed 0, start1 at seed 1. It wrote that "start1 outperformed start0"
    ([its report](../evidence/runs/improve/q1/report.md)), and submitted start1
    ([final.json](../evidence/runs/improve/q1/final.json)). A second training seed alone moved
    the start model's test AP by +1.8 on average ([reports/improve.md](../reports/improve.md)).
  - In its second run, the report lists its third training as "seed 1", and calls the three
    results a "consistent improvement across seeds". The server log shows three `train` calls
    with the same three image sets and training seed 0 each time; only the free-text notes the
    agent wrote in those calls say "different seed" and "seed 1"
    ([calls.jsonl](../evidence/runs/improve/q2/calls.jsonl)). The differences the report
    explains are run-to-run noise.
- **The wrong cause.**
  - In the first run, the agent asked for red pandas, pandas and raccoons, but its captions
    named no animal: "in a tree", "at night", "close up"
    ([its first image request](../evidence/runs/improve/q1/g01/spec.json)).
  - The tool uses each caption as the whole text an image is drawn from (`improve/worker.py`).
    The image check dropped all 150 images: in 149, OWLv2, the open-vocabulary detector that
    checks each generated image, did not find the requested animal, and in one it saw a bear
    or a giant panda (the results of its [first](../evidence/runs/improve/q1/g01/result.json),
    [second](../evidence/runs/improve/q1/g02/result.json) and
    [third](../evidence/runs/improve/q1/g03/result.json) image sets).
  - The report blamed the check: red pandas were "too similar to bears/giant pandas for OWLv2
    to distinguish" ([its report](../evidence/runs/improve/q1/report.md)).

**How it is handled.**

- **The result that counts is not the agent's.**
  - Outside its tools, the submitted model's image sets are trained again on two more data
    seeds, two more draws of the real training photos, and scored on the test set
    ([scripts/improve_run.py](../scripts/improve_run.py),
    [scripts/rounds_run.py](../scripts/rounds_run.py)). On the run's own data seed the
    submitted model is not scored: the agent picked it on the dev splits, so the sets are
    trained again there at another training seed, and the control at the same seed. Opus
    5.5's two free runs submitted models at training seed 1, so their sets were also trained
    again on all three data seeds at training seed 0, the control's training seed (the
    control: the start set plus 136 more generated bears and pandas).
  - A run that submits the start model at another seed gets no credit for it. The README table
    leaves those runs out; [reports/val_metrics.md](../reports/val_metrics.md) keeps Qwen's run
    in rounds that did so, marked "start model, seed 1": its gain over the start model comes
    only from the other training seed.
- **In rounds, the server fixes the seed.** When the agent works in rounds of at most 30 images
  and one training, `train` refuses any training seed but 0
  ([improve/server.py](../src/agentic_synth/improve/server.py)), so a round cannot look better
  by a seed alone.
- **The tool now refuses a caption that does not name its animal.** The first run's captions
  would fail before any image is generated, with the reason (check v2, the image check in the
  code now: [reports/check.md](../reports/check.md)).
- **In workflow mode, the code runs the loop.** Fixed code calls the tools, trains, stops and
  submits, and writes the submission's note; Qwen3.5-9B only writes each round's image sets,
  which are checked before any image is generated
  ([experiment_b.md](experiment_b.md#in-rounds-workflow-mode)). Its only free text is a
  one- or two-sentence reason per round, kept with its plan.

**What this changed.**
- An agent's report is a claim; the server-side log is the evidence.
- A tool can also give the answer away. In this version, `evaluate` listed the false alarms per
  species, and the failure image sheets carried the species names. So the agents did not have
  to find the look-alike animals on their own.
- The next experiment hides the species names and measures what an agent finds without them.
- In the next version of the environment, the agent records its claims through tools: what it
  diagnosed, what it chose, and why. The server can then check them against its own log,
  instead of reading a free-text report.
