#!/bin/zsh
# The data agent on Experiment B with a local model, two runs one after another, detached:
#   screen -dmS asd-qwen caffeinate -is zsh scripts/improve_qwen_queue.sh
# Qwen3.5-9B (src/agentic_synth/improve/qwen_agent.py) gets the same task, prompt, budget and
# tools as the Claude Code sessions a1 and a2. For each run (q1, q2): open its gate, run the
# agent until it submits (at most 6 h), then retrain its sets on data seeds 1-2 and score
# D_test. Then reports/improve.md with all agents.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
mkdir -p runs/improve
log() { print -r -- "[qwen] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> runs/improve_qwen_queue.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/improve_qwen_queue.log)"; return 1; fi
}
agent() {
  local a=$1
  touch runs/improve/ready_$a
  step "agent $a" uv run python -m agentic_synth.improve.qwen_agent --arm $a
  if [[ -f runs/improve/$a/final.json ]]; then
    log "$a submitted: $(uv run python -c "import json;d=json.load(open('runs/improve/$a/final.json'));print(d['model'], d['set_ids'], round(d['dev']['mean'],1), round(d['dev']['fa'],1))")"
    step "final $a" uv run python scripts/improve_run.py final $a
  else
    log "$a did not submit"
  fi
}

log "queue start"
step reference uv run python scripts/improve_run.py reference || { log "FAILED, queue stopped"; exit 1; }
agent q1
agent q2
step report uv run python scripts/improve_run.py report
log "all done"
