#!/bin/zsh
# Agent run 2 (2026-11-13), detached:  screen -dmS asd-ag2 caffeinate -is zsh scripts/archive/agent2_queue.sh
# The local planner with the measured playbook in its system prompt, the same task and budget as
# run 1. Afterwards (by hand): a static run with the same image count, both models on D_test.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[ag2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
log "start agent"
if uv run asd-agent --planner local --class "fire hydrant, stop sign and parking meter" \
    --minutes 210 --images 120 --trainings 3 --steps 40 > runs/ag2_agent.log 2>&1; then
  log "done  agent"
else
  log "FAILED agent (see runs/ag2_agent.log)"
fi
log "all done"
