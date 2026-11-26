#!/bin/zsh
# The data agent in rounds (Experiment B), four runs one after another, detached:
#   screen -dmS asd-rounds caffeinate -is zsh scripts/rounds_queue.sh
# Waits for the 150-image Qwen queue (screen asd-qwen) to end, so only one job uses the GPU.
# 1. start0 and start1 on D_dev and D_val;
# 2. c1, c2: Claude Code sessions with configs/rounds_agent.mcp.json and prompts/rounds_agent.md,
#    each waiting in get_task until its gate opens; the queue waits for its submission (at most
#    7 h), then retrains its sets on data seeds 1-2 and scores D_test;
# 3. q1, q2: the local Qwen agent, the same way;
# 4. reports/rounds.md.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
ROOT=$PWD/runs/rounds   # absolute: a relative root broke every Qwen training once
mkdir -p $ROOT
log() { print -r -- "[rounds] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> runs/rounds_queue.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/rounds_queue.log)"; return 1; fi
}
submitted() {
  log "$1 submitted: $(uv run python -c "import json;d=json.load(open('$ROOT/$1/final.json'));print(d['model'], d['set_ids'], [(r['model'], r['val']['mean'] and round(r['val']['mean'],1)) for r in d['rounds']])")"
}
claude() {
  local a=$1 waited=0
  if [[ ! -f $ROOT/$a/final.json ]]; then
    touch $ROOT/ready_$a
    log "opened $a, waiting for its submission"
  fi
  until [[ -f $ROOT/$a/final.json ]]; do
    sleep 60; waited=$((waited + 1))
    if (( waited > 420 )); then log "$a did not submit within 7 h"; return 0; fi
  done
  submitted $a
  step "final $a" uv run python scripts/rounds_run.py final $a
}
qwen() {
  local a=$1
  if [[ -f $ROOT/skip_$a ]]; then log "$a skipped"; return 0; fi
  touch $ROOT/ready_$a
  step "agent $a" uv run python -m agentic_synth.improve.qwen_agent --arm $a --root $ROOT \
    --rounds 5 --round-images 30 --prompt prompts/rounds_agent.md
  if [[ -f $ROOT/$a/final.json ]]; then
    submitted $a
    step "final $a" uv run python scripts/rounds_run.py final $a
  else
    log "$a did not submit"
  fi
}

log "waiting for the 150-image Qwen runs to end"
while screen -ls | grep -q asd-qwen; do sleep 120; done
log "queue start"
step reference uv run python scripts/rounds_run.py reference || { log "FAILED, queue stopped"; exit 1; }
claude c1
claude c2
qwen q1
qwen q2
step report uv run python scripts/rounds_run.py report
log "all done"
