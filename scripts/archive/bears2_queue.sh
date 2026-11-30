#!/bin/zsh
# Night 5 (2026-11-15), detached:  screen -dmS asd-b2 caffeinate -is zsh scripts/archive/bears2_queue.sh
# Experiment B, round 2: does a synthetic set need hard negatives? The day-3 run (one data seed)
# found that the synthetic bears and pandas raise false alarms on look-alike animals (23% -> 35%
# of look-alike images with a detection at N = 50), because the set has no negative images.
# A. the N + S arms on data seeds 1 and 2 (seed 0 exists), the reference for B
# B. waits for runs/bears2_ready, then generates and checks the new sets (bears_run.py gen2,
#    label2): look-alike animals in the bears' scenes without a box, and as many more free-mode
#    bears and pandas as a control (more images of any kind vs negatives)
# C. N = 10 / 50 + S + negatives, and + S + control, on data seeds 0-2
# D. the real-only arms on seeds 1 and 2; then the report (reports/bears_negatives.md)
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[b2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
train() {  # train <seed> <arms...>
  local seed=$1; shift
  log "start seed $seed: $*"
  if uv run python scripts/bears_run.py train --seed $seed --arms "$@" >> runs/b2_train.log 2>&1; then
    log "done  seed $seed: $*"
  else
    log "FAILED seed $seed: $* (see runs/b2_train.log)"
  fi
}

log "A. N + S on data seeds 1, 2"
for s in 1 2; do train $s real10_synth real50_synth; done

log "B. waiting for runs/bears2_ready"
until [[ -f runs/bears2_ready ]]; do sleep 60; done
if uv run python scripts/bears_run.py gen2 > runs/b2_gen.log 2>&1 \
    && uv run python scripts/bears_run.py label2 >> runs/b2_gen.log 2>&1; then
  log "new sets: $(grep '^\[bears\] label2' runs/b2_gen.log | tail -1)"
  log "C. negatives and control"
  for s in 0 1 2; do train $s real10_neg real10_pos real50_neg real50_pos; done
else
  log "FAILED gen2/label2 (see runs/b2_gen.log)"
fi

log "D. real only on data seeds 1, 2"
for s in 1 2; do train $s real10 real50; done

log "report"
uv run python scripts/bears_run.py report2 > runs/b2_report.log 2>&1 || log "FAILED report2"
log "all done"
