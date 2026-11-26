#!/bin/zsh
# Check v2's effect on the detector, detached:
#   screen -dmS asd-checkv2 caffeinate -is zsh scripts/check_queue.sh
# Waits for the check scores (screen asd-checkscore: scripts/check_eval.py score), then trains the
# four Claude Code runs' image sets again with the look-alikes check v2 keeps, on data seeds 0-2
# (12 trainings, about 3.6 h), validates them on D_test, predicts it again for false alarms at
# equal recall and writes reports/check.md.
set -u
cd "${0:A:h}/.."
mkdir -p runs/checkv2
LOG=runs/checkv2/queue.log
log() { print -r -- "[checkv2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> runs/checkv2/queue_steps.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/checkv2/queue_steps.log)"; return 1; fi
}
log "waiting for the check scores"
while screen -ls | grep -q asd-checkscore; do sleep 30; done
log "queue start"
step lists uv run python scripts/check_retrain.py lists || exit 1
for run in a1 a2 c1 c2; do
  step "train $run" uv run python scripts/check_retrain.py train $run || exit 1
done
step val uv run python scripts/check_retrain.py val || exit 1
step curves uv run python scripts/check_retrain.py curves || exit 1
step summary uv run python scripts/check_retrain.py summary || exit 1
step report uv run python scripts/check_eval.py report
log "all done"
