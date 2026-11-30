#!/bin/zsh
# Day 3 GPU checks, detached:  screen -dmS asd-d3 caffeinate -is zsh scripts/archive/day3_queue.sh
# One GPU job at a time: box source for stop sign and parking meter, then the 77-class labeller.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[d3] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/d3_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/d3_$name.log)"; fi
}
step box_stop_sign     uv run python scripts/archive/box_source_check.py --class "stop sign"
step box_parking_meter uv run python scripts/archive/box_source_check.py --class "parking meter"
step labeler           uv run python scripts/archive/labeler_check.py
log "all done"
