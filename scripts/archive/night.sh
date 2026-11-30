#!/bin/zsh
# Overnight queue, meant to run detached so it does not depend on any app or terminal:
#   screen -dmS asd caffeinate -is zsh scripts/archive/night.sh     (attach: screen -r asd)
# caffeinate -i blocks idle sleep for the whole chain, -s also system sleep on AC power.
# A closed lid still sleeps a MacBook unless an external display is connected.
#
# Every step is resumable, so the script can simply be started again after an interruption.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[night] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

# Let a training or report started elsewhere finish first; never two GPU jobs or two DuckDB
# writers at once. The pattern matches the Python entry points, not shells that mention them.
busy() { pgrep -f 'venv/bin/(asd-baseline|asd-report-baseline|asd-train-base)' >/dev/null }
while busy; do sleep 60; done
sleep 120
while busy; do sleep 60; done

step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/night_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/night_$name.log)"; fi
}

step baseline    uv run asd-baseline --seeds 0 1 2
step report      uv run asd-report-baseline
step gen_smoke   uv run python scripts/archive/gen_smoke.py --n 4
step ft_curve    uv run python scripts/archive/ft_curve.py --shots 20 50 100 --iters 2000 --every 100
log "all done"
