#!/bin/zsh
# The 9 baselines again with the new fine-tuning recipe (yolo.FT_RECIPE), detached:
#   screen -dmS asd-r2 caffeinate -is zsh scripts/archive/baseline_r2_queue.sh   (attach: screen -r asd-r2)
# Resumable: finished runs are skipped, so it can simply be started again.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[r2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/r2_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/r2_$name.log)"; return 1; fi
}

step baseline uv run asd-baseline --shots 20 50 100 --seeds 0 1 2 || exit 1
step report   uv run asd-report-baseline
log "all done"
