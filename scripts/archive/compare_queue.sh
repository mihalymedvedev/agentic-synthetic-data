#!/bin/zsh
# Agent vs. static recipe (2026-11-13), detached:
#   screen -dmS asd-cmp caffeinate -is zsh scripts/archive/compare_queue.sh
# 1. D_test for the agent models: local planner run 2 and the three Claude Code planner models.
# 2. The static recipe (a seeded random sample of runs/gen/judge_pool) with the same number of
#    judged images as each agent's final model: 32 (local run 2) and 57 (Claude Code); 48 exists.
#    share = n / (n + 60 real images), so build_list takes exactly n synthetic images.
# 3. D_test for the two static models.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[cmp] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

AGENT_MODELS=(synth_n20_s0_2222da synth_n20_s0_364b3e synth_n20_s0_6e2668 synth_n20_s0_e2a6ab)
log "start D_test agent models"
uv run python scripts/test_eval.py $AGENT_MODELS >> runs/test_eval.log 2>&1 \
  && log "done  D_test agent models" || log "FAILED D_test agent models"

STATIC=()
for n in 32 57; do
  share=$(uv run python -c "print(round($n / ($n + 60), 7))")
  log "start static_$n (share $share)"
  if uv run python scripts/train_synth.py runs/gen/judge_pool --n 20 --seed 0 --share $share \
      --tag static_$n > runs/static_$n.log 2>&1; then
    id=$(grep -o '"model_id": "[^"]*"' runs/static_$n.log | tail -1 | cut -d'"' -f4)
    STATIC+=($id)
    log "done  static_$n -> $id"
  else
    log "FAILED static_$n (see runs/static_$n.log)"
  fi
done

if (( ${#STATIC} )); then
  log "start D_test static models"
  uv run python scripts/test_eval.py $STATIC >> runs/test_eval.log 2>&1 \
    && log "done  D_test static models" || log "FAILED D_test static models"
fi
log "all done"
