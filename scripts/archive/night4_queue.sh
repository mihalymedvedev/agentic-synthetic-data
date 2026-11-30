#!/bin/zsh
# Day run (2026-11-14), detached:  screen -dmS asd-n4 caffeinate -is zsh scripts/archive/night4_queue.sh
# caffeinate keeps the Mac awake (on power) for the whole queue. Every model is evaluated right
# after its training on D_dev, D_dev + 5000 negatives, D_test and D_test2, so a cut-short run
# still leaves usable results. Logs: runs/night.log ([n4] lines), runs/n4_*.log.
# 1. D_test2: every unused train2017 image with a target + 10000 negatives (scripts/test2_build.py);
#    every model measured so far is evaluated on it.
# 2. Targeting test: template-prompt images in v3's number and mix (scripts/archive/untargeted_pool.py) on
#    top of the static pool, train seeds 0-2; v3's images retrained with train seeds 1 and 2.
# 3. Data seeds 1 and 2: the pool + v3's images, and the pool + the template images.
# 4. Forgetting: baselines with 6x and 15x replay (scripts/archive/replay_baseline.py), the pool on each.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[n4] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
POOL=runs/gen/judge_pool
UNT=runs/gen/untargeted_82
V3=(${(f)"$(uv run python -c '
import json, duckdb
con = duckdb.connect("runs/asd.duckdb", read_only=True)
c = con.execute("SELECT config FROM runs WHERE kind = '\''det_synth'\'' AND config->>'\''name'\'' = '\''synth_n20_s0_4a86f0'\''").fetchall()[0][0]
print("\n".join(json.loads(c)["folders"] if isinstance(c, str) else c["folders"]))
')"})

evals() {  # every split the model has not been measured on yet; test_eval skips the rest
  for split in dev dev_neg5000 test test2; do
    uv run python scripts/test_eval.py "$@" --split $split >> runs/n4_eval.log 2>&1 \
      || log "FAILED eval $split $*"
  done
}
model_id() { grep -o '"model_id": "[^"]*"' $1 | tail -1 | cut -d'"' -f4 }
train() {  # train <tag> <train_synth args...>
  local tag=$1; shift
  log "start $tag"
  if uv run python scripts/train_synth.py "$@" --tag $tag > runs/n4_$tag.log 2>&1; then
    local id=$(model_id runs/n4_$tag.log)
    log "done  $tag -> $id"
    evals $id
    log "evaluated $tag"
  else
    log "FAILED $tag (see runs/n4_$tag.log)"
  fi
}

log "start; v3's images come from ${#V3} runs"

log "1. D_test2"
if uv run python scripts/test2_build.py > runs/n4_test2.log 2>&1; then
  log "built: $(tail -1 runs/n4_test2.log)"
  OLD=(${(f)"$(uv run python -c '
import duckdb
con = duckdb.connect("runs/asd.duckdb", read_only=True)
q = "SELECT DISTINCT r.name, r.role FROM det_runs r JOIN det_ap a ON a.name = r.name AND a.split = '\''test'\'' WHERE r.role IN ('\''baseline_r2'\'', '\''synth'\'') ORDER BY r.role, r.name"
print("\n".join(n for n, _ in con.execute(q).fetchall()))
')"})
  log "evaluating ${#OLD} models on D_test2"
  for m in $OLD; do
    uv run python scripts/test_eval.py $m --split test2 >> runs/n4_eval.log 2>&1 \
      || log "FAILED eval test2 $m"
  done
  log "evaluated the earlier models on D_test2"
else
  log "FAILED D_test2 (see runs/n4_test2.log)"
fi

log "2. targeting test"
if uv run python scripts/archive/untargeted_pool.py gen > runs/n4_untargeted.log 2>&1 \
    && uv run python scripts/label_judge.py runs/gen/untargeted >> runs/n4_untargeted.log 2>&1 \
    && uv run python scripts/archive/untargeted_pool.py subset >> runs/n4_untargeted.log 2>&1; then
  log "template set: $(grep '^\[untargeted\]' runs/n4_untargeted.log | tr '\n' ' ')"
  for s in 0 1 2; do train untargeted_t$s $POOL $UNT --n 20 --seed 0 --train-seed $s; done
else
  log "FAILED template set (see runs/n4_untargeted.log)"
fi
for s in 1 2; do train v3_t$s $POOL $V3 --n 20 --seed 0 --train-seed $s; done

log "3. data seeds"
for d in 1 2; do train v3_d$d $POOL $V3 --n 20 --seed $d; done
if [[ -f $UNT/judge.json ]]; then
  for d in 1 2; do train untargeted_d$d $POOL $UNT --n 20 --seed $d; done
fi

log "4. replay"
for f in 6 15; do
  log "start baseline_rp$f"
  if uv run python scripts/archive/replay_baseline.py --factor $f > runs/n4_rp$f.log 2>&1; then
    id=$(model_id runs/n4_rp$f.log)
    log "done  baseline_rp$f -> $id"
    evals $id
    log "evaluated baseline_rp$f"
    train all_s0_rp$f $POOL --n 20 --seed 0 --ft ft_n20_s0_rp$f --reference $id
  else
    log "FAILED baseline_rp$f (see runs/n4_rp$f.log)"
  fi
done

log "reports"
uv run python scripts/ablation_report.py > runs/n4_reports.log 2>&1
uv run python scripts/archive/noise_report.py >> runs/n4_reports.log 2>&1
log "all done"
