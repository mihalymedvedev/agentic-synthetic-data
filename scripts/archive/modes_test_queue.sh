#!/bin/zsh
# Diagnostic (2026-11-13): D_test for the three generation-mode runs (26 judged images each), to
# see whether layout-mode images, which both agents used most, transfer to D_test as well as
# free-mode images. Waits for scripts/archive/compare_queue.sh to finish, so the GPU runs one job.
#   screen -dmS asd-modes caffeinate -is zsh scripts/archive/modes_test_queue.sh
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
until grep -q '^\[cmp\] .* all done' $LOG; do sleep 60; done
print -r -- "[modes] $(date '+%Y-%m-%d %H:%M') start D_test mode runs" | tee -a $LOG
uv run python scripts/test_eval.py synth_n20_s0_386098 synth_n20_s0_a597c4 synth_n20_s0_a272ae \
  >> runs/test_eval.log 2>&1
print -r -- "[modes] $(date '+%Y-%m-%d %H:%M') all done" | tee -a $LOG
