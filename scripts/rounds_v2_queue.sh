#!/bin/zsh
# Four more Qwen3.5-9B runs in rounds, all with the image check v2, to compare agent mode and
# workflow mode under the same check: q4 (agent), w3 (workflow), q5 (agent), w4 (workflow), one
# after the other. q4 and w3 share their generation seeds, and so do q5 and w4 (seed_base in
# configs/runs.toml). Each run is scored as the other rounds runs (rounds_run.py final: the
# submitted image sets trained again on data seeds 1 and 2, scored on D_test). A failed run is
# logged and the queue goes on. Needs rounds_run.py reference first. Detached:
#   screen -dmS asd-v2 caffeinate -is zsh scripts/rounds_v2_queue.sh
set -u
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1
LOG=runs/rounds_v2_queue.log
mkdir -p runs/rounds
log() { print -r -- "[rounds-v2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

agent() {  # the same command as q3's run (docs/reproduce.md)
  local A=$1
  log "agent run $A"
  touch runs/rounds/ready_$A
  uv run python -m agentic_synth.improve.qwen_agent --arm $A --root runs/rounds --rounds 5 \
    --round-images 30 --prompt prompts/rounds_agent.md >> $LOG 2>&1 || { log "run $A failed"; return 1 }
  log "scoring: rounds_run.py final $A"
  uv run python scripts/rounds_run.py final $A >> $LOG 2>&1 || { log "scoring $A failed"; return 1 }
  log "done $A"
}

workflow() {  # run and scoring, logged in runs/workflow_queue.log
  local A=$1
  log "workflow run $A"
  zsh scripts/workflow_queue.sh $A || { log "workflow $A failed"; return 1 }
  log "done $A"
}

for step in "agent q4" "workflow w3" "agent q5" "workflow w4"; do
  ${=step} || log "going on after: $step"
done
log "all done"
