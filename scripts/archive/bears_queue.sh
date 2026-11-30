#!/bin/zsh
# Experiment B after the night queue, detached like scripts/archive/night.sh:
#   screen -dmS asd-bears-run caffeinate -is zsh scripts/archive/bears_queue.sh
# Waits for the learning-rate probe (the last GPU job of the night) so there is one GPU job and
# one DuckDB writer at a time, then generates, labels, trains and reports.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[bears] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

until grep -q 'lr_probe exit=' $LOG; do sleep 60; done
while pgrep -f 'scripts/archive/bears_label_check.py' >/dev/null; do sleep 60; done

step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/bears_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/bears_$name.log)"; return 1; fi
}

step gen   uv run python scripts/bears_run.py gen   || exit 1
step label uv run python scripts/bears_run.py label || exit 1
# training needs the reviewed labels (data/yolo_bears/label_fixes.json, applied by the builder)
until grep -q '"label_fixes"' data/yolo_bears/manifest.json 2>/dev/null; do sleep 300; done
step train  uv run python scripts/bears_run.py train  || exit 1
step report uv run python scripts/bears_run.py report
log "all done"
