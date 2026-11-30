#!/bin/zsh
# Night of 2026-11-13, detached:  screen -dmS asd-n2 caffeinate -is zsh scripts/archive/night2_queue.sh
# 1. one real agent run (local planner, all three classes);
# 2. day-7 ablations on the judged day-4 pool (runs/gen/judge_pool), N = 20 unless noted:
#    seeds 1 and 2 (noise of the seed-0 result), judge off, synthetic share 0.1 / 0.3 / 0.5,
#    one generation mode at a time (share 0.3 = 26 images each, the insert mode's count),
#    N = 50 and 100. Each run carries a tag in runs.config for the report.
# Steps run one after another (one GPU); a failed step is logged and the queue goes on.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
POOL=runs/gen/judge_pool
log() { print -r -- "[n2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" > runs/n2_$name.log 2>&1; then log "done  $name"; else log "FAILED $name (see runs/n2_$name.log)"; fi
}
train() { local tag=$1; shift; step $tag uv run python scripts/train_synth.py $POOL --tag $tag "$@" }

until grep -q "^EXIT" runs/size_check.log 2>/dev/null; do sleep 30; done
log "queue start"
step agent uv run asd-agent --planner local --class "fire hydrant, stop sign and parking meter" \
  --minutes 210 --images 120 --trainings 3 --steps 40
train all_s1 --seed 1
train all_s2 --seed 2
train unjudged --unjudged
train share_0.1 --share 0.1
train share_0.3 --share 0.3
train share_0.5 --share 0.5
train mode_free --share 0.3 --modes free
train mode_layout --share 0.3 --modes layout
train mode_insert --share 0.3 --modes insert
train all_n50 --n 50
train all_n100 --n 100
log "queue done"
