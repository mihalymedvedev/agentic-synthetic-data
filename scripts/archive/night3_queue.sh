#!/bin/zsh
# Night 3 (2026-11-14), detached:  screen -dmS asd-n3 caffeinate -is zsh scripts/archive/night3_queue.sh
# caffeinate keeps the Mac awake (on power) for the whole queue, the Claude Code planner included.
# 1. Wait for the Claude Code planner v3 (prompts/claude_planner_v3.md: on top of the static pool,
#    scored on D_dev + 5000 negatives); it writes runs/agent/claude_planner_v3_report.md.
# 2. Evaluate its models on D_dev, D_dev + 5000 negatives and D_test.
# 3. Training noise: the same images with train seeds 1 and 2 (static pool, Claude's 57, a random
#    57 of the pool), two other random samples of 57, and the pool + Claude's 57. Each model is
#    evaluated right after its training, so a short night still leaves usable results.
# 4. Reports: ablations, split agreement, noise.
set -u
cd "${0:A:h}/../.."
LOG=runs/night.log
log() { print -r -- "[n3] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
POOL=runs/gen/judge_pool
SHARE57=0.4871795  # 57 / (57 + 60 real images)
REPORT=runs/agent/claude_planner_v3_report.md
CLAUDE=(${(f)"$(uv run python -c '
import json, duckdb
con = duckdb.connect("runs/asd.duckdb", read_only=True)
c = con.execute("SELECT config FROM runs WHERE kind = '\''det_synth'\'' AND config->>'\''name'\'' = '\''synth_n20_s0_e2a6ab'\''").fetchall()[0][0]
print("\n".join(json.loads(c)["folders"] if isinstance(c, str) else c["folders"]))
')"})

evals() {  # every split the model has not been measured on yet; test_eval skips the rest
  for split in dev dev_neg5000 test; do
    uv run python scripts/test_eval.py "$@" --split $split >> runs/n3_eval.log 2>&1 \
      || log "FAILED eval $split $*"
  done
}

train() {  # train <tag> <train_synth args...>
  local tag=$1; shift
  log "start $tag"
  if uv run python scripts/train_synth.py "$@" --n 20 --seed 0 --tag $tag > runs/n3_$tag.log 2>&1
  then
    local id=$(grep -o '"model_id": "[^"]*"' runs/n3_$tag.log | tail -1 | cut -d'"' -f4)
    log "done  $tag -> $id"
    evals $id
    log "evaluated $tag"
  else
    log "FAILED $tag (see runs/n3_$tag.log)"
  fi
}

log "start; Claude's 57 come from ${#CLAUDE} runs; waiting for the planner (at most 5 h)"
deadline=$(( $(date +%s) + 5 * 3600 ))
until [[ -f $REPORT ]] || (( $(date +%s) > deadline )); do sleep 60; done
if [[ -f $REPORT ]]; then log "planner done"; else log "no planner report after 5 h, going on"; fi
sleep 120  # let the planner's last tool call finish

V3=(${(f)"$(uv run python -c '
import json, duckdb
con = duckdb.connect("runs/asd.duckdb", read_only=True)
for (c,) in con.execute("SELECT config FROM runs WHERE kind = '\''det_synth'\'' ORDER BY started_at").fetchall():
    c = json.loads(c) if isinstance(c, str) else c
    if c.get("reference") == "synth_n20_s0_a2bf57":
        print(c["name"])
')"})
log "planner models: ${V3[*]:-none}"
(( ${#V3} )) && evals $V3 && log "evaluated planner models"

train all_s0_t1 $POOL --train-seed 1
train all_s0_t2 $POOL --train-seed 2
train claude_final_t1 $CLAUDE --train-seed 1
train claude_final_t2 $CLAUDE --train-seed 2
train static_57_t1 $POOL --share $SHARE57 --train-seed 1
train static_57_t2 $POOL --share $SHARE57 --train-seed 2
train static_57_s1 $POOL --share $SHARE57 --sample-seed 1
train static_57_s2 $POOL --share $SHARE57 --sample-seed 2
train pool_plus_claude $POOL $CLAUDE

log "reports"
uv run python scripts/ablation_report.py > runs/n3_reports.log 2>&1
uv run python scripts/archive/split_agreement.py >> runs/n3_reports.log 2>&1
uv run python scripts/archive/noise_report.py >> runs/n3_reports.log 2>&1
log "all done"
