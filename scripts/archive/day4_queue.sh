#!/bin/zsh
# Day 4 pool, detached:  screen -dmS asd-d4 caffeinate -is zsh scripts/archive/day4_queue.sh
# Generates the 243-image pool, then pseudo-labels and judges it. Resumable.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[d4] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/d4_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/d4_$name.log)"; return 1; fi
}
step gen         uv run python scripts/judge_pool.py || exit 1
step label_judge uv run python scripts/label_judge.py runs/gen/judge_pool
log "all done"
