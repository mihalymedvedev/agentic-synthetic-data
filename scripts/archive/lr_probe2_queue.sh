#!/bin/zsh
# Second learning-rate probe after experiment B, detached like scripts/archive/night.sh:
#   screen -dmS asd-lr2 caffeinate -is zsh scripts/archive/lr_probe2_queue.sh
# The first probe (AdamW 1e-3) lost most base-class mAP in the first steps. With an explicit
# optimizer Ultralytics keeps warmup_bias_lr = 0.1 (optimizer=auto sets 0), so the biases get a
# 100x step at the start. Same probe with warmup_bias_lr = 0 to separate the two effects.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[lr2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

while screen -ls | grep -q asd-bears-run; do sleep 60; done
log "start lr_probe2"
uv run python scripts/archive/ft_curve.py --shots 20 100 --iters 1000 --every 100 \
  --optimizer AdamW --lr0 0.001 --warmup-bias-lr 0 --tag _adamw1e-3_wb0 > runs/lr_probe2.log 2>&1
log "lr_probe2 exit=$?"
