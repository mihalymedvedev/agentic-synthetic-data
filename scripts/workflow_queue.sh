#!/bin/zsh
# Experiment B in workflow mode (src/agentic_synth/improve/workflow.py): one run, then its scoring
# as for the agents' rounds runs (rounds_run.py final: the submitted image sets trained again on
# data seeds 1 and 2, scored on D_test). Needs rounds_run.py reference first. Detached:
#   screen -dmS asd-wf caffeinate -is zsh scripts/workflow_queue.sh w1
set -u
cd "${0:A:h}/.."
A=${1:?usage: workflow_queue.sh <arm>, e.g. w1}
LOG=runs/workflow_queue.log
mkdir -p runs
log() { print -r -- "[workflow] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
log "workflow run $A"
uv run python -m agentic_synth.improve.workflow run --arm $A >> $LOG 2>&1 || { log "run $A failed"; exit 1 }
log "scoring: rounds_run.py final $A"
uv run python scripts/rounds_run.py final $A >> $LOG 2>&1 || { log "scoring $A failed"; exit 1 }
log "done $A"
