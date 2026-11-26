#!/bin/zsh
# The data agent on Experiment B, two agents one after another, detached:
#   screen -dmS asd-improve caffeinate -is zsh scripts/improve_queue.sh
# 1. the start model's reference runs, then opens agent a1 (runs/improve/ready_a1);
# 2. waits for a1's submission (at most 6 h), retrains its sets on data seeds 1-2, opens a2;
# 3. the same for a2, then reports/improve.md.
# The agents are Claude Code sessions with the asd-improve MCP server (prompts/improve_agent.md);
# each waits in get_task until its gate file appears.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
mkdir -p runs/improve
log() { print -r -- "[improve] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> runs/improve_queue.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/improve_queue.log)"; return 1; fi
}
agent() {
  local a=$1 waited=0
  touch runs/improve/ready_$a
  log "opened $a, waiting for its submission"
  until [[ -f runs/improve/$a/final.json ]]; do
    sleep 60; waited=$((waited + 1))
    if (( waited > 360 )); then log "$a did not submit within 6 h"; return 0; fi
  done
  log "$a submitted: $(uv run python -c "import json;d=json.load(open('runs/improve/$a/final.json'));print(d['model'], d['set_ids'], round(d['dev']['mean'],1), round(d['dev']['fa'],1))")"
  step "final $a" uv run python scripts/improve_run.py final $a
}

log "queue start"
step reference uv run python scripts/improve_run.py reference || { log "FAILED, queue stopped"; exit 1; }
agent a1
agent a2
step report uv run python scripts/improve_run.py report
log "all done"
