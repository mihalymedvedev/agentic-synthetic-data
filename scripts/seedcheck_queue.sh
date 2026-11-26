#!/bin/zsh
# Training-seed check for the 150-image data agent runs, detached:
#   screen -dmS asd-seedcheck caffeinate -is zsh scripts/seedcheck_queue.sh
# a1 and a2 submitted models trained at training seed 1; the control and the start set were
# trained at seed 0. Waits for the rounds queue (screen asd-rounds) to end, so only one job uses
# the GPU, then trains a1's and a2's image sets at seed 0 on data seeds 0-2 (6 trainings, about
# 2 h) and writes reports/improve.md again.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
log() { print -r -- "[seed] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> runs/seedcheck_queue.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/seedcheck_queue.log)"; return 1; fi
}
log "waiting for the rounds queue to end"
while screen -ls | grep -q asd-rounds; do sleep 120; done
log "queue start"
step "seed0 a1" uv run python scripts/improve_run.py seed0 a1
step "seed0 a2" uv run python scripts/improve_run.py seed0 a2
step report uv run python scripts/improve_run.py report
log "all done"
