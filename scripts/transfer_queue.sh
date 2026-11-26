#!/bin/zsh
# The bear/panda agent's recipe on Experiment A (scripts/recipe_transfer.py), detached:
#   screen -dmS asd-xfer caffeinate -is zsh scripts/transfer_queue.sh
# Three trainings (data seeds 0-2), then D_test and D_test2, then reports/recipe_transfer.md.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
POOL=runs/gen/judge_pool
log() { print -r -- "[xfer] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/xfer_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/xfer_$name.log)"; fi
}
log "queue start"
for s in 0 1 2; do
  step agentrecipe_s$s uv run python scripts/train_synth.py $POOL --n 20 --seed $s \
    --tag agentrecipe_s$s --lr0 0.0008 --close-mosaic-steps 500
done
step eval uv run python scripts/recipe_transfer.py eval
step report uv run python scripts/recipe_transfer.py report
log "all done"
