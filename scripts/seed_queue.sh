#!/bin/zsh
# Training-seed replicates for Experiment B, one after the other (36 trainings of about 18
# minutes, about 11 h). A training whose result is stored is skipped, so the queue can be run
# again after it is extended. Detached:
#   screen -dmS asd-seeds caffeinate -is zsh scripts/seed_queue.sh
#
# 1. A check: b6's submitted sets on data seed 0 at training seed 0, the seeds its submitted
#    model was trained at. The same D_test numbers as final/b6_d0 would mean that a training is
#    repeated exactly, so a retrain on data seed 0 cannot stand in for the model the run picked.
# 2. The control and the look-alikes chosen by hand at training seed 1, data seeds 0 to 2.
# 3. Every workflow run's submitted sets (b6-b10 and w5-w9 first, then b1-b5 and w1-w4) on data
#    seed 0 at training seed 1: a model of data seed 0 that no run picked on D_dev or D_val, next
#    to the control's at the same seeds.
# 4. The control at training seed 2, data seeds 0 to 2.
# 5. The other runs that submitted images at training seed 0 on data seed 0 at training seed 1:
#    c1, c2 and q2 to q5 in rounds/, and q2 in improve/. a1 and a2 submitted models of training
#    seed 1, and their sets at training seed 0 are stored (improve_run.py seed0).
# 6. The look-alikes chosen by hand at training seed 2, data seeds 0 to 2.
#
# A failed step is logged and the queue goes on. It takes the lock of the blind and stop2 queues
# (runs/blind_queue.lock) and waits while another job of this repo is running. No download.
set -u
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
LOG=runs/seed_queue.log
LOCK=runs/blind_queue.lock
log() { print -r -- "[seeds] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

waited=0
until mkdir $LOCK 2>/dev/null; do
  holder=$(cat $LOCK/pid 2>/dev/null)
  if [[ -n $holder ]] && ! kill -0 $holder 2>/dev/null; then
    log "the lock's holder ($holder) is gone: taking the lock"
    rm -rf $LOCK
    continue
  fi
  (( waited++ )) || log "waiting for the queue that is running (pid ${holder:-?})"
  sleep 60
done
print $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
trap 'exit 130' INT TERM

JOBS='agentic_synth\.(improve|tune)\.(worker|workflow|qwen_agent)|scripts/(rounds|improve|tune|bears)_run\.py|scripts/check_retrain\.py'
gpu_free() {
  local said=0
  while pgrep -f "$JOBS" > /dev/null; do
    (( said++ )) || log "waiting for another job of this repo to end: $(pgrep -fl "$JOBS" | head -1 | cut -c1-120)"
    sleep 60
  done
}

step() {  # step <label> <command ...>
  local label=$1; shift
  gpu_free
  log "start $label"
  if "$@" >> $LOG 2>&1; then log "done  $label"; else log "FAILED $label (see $LOG)"; fi
}

control() {  # control <arm> <training seed>: the arm on data seeds 0 to 2
  for k in 0 1 2; do
    [[ -f runs/bears/bears_$1_s${k}_t$2.json ]] && continue
    step "$1 data seed $k, training seed $2" \
      uv run python scripts/bears_run.py train --arms $1 --seed $k --train-seed $2
  done
}

retrain() {  # retrain <training seed> <data seed> <run ...>
  local ts=$1 ds=$2; shift 2
  for A in "$@"; do
    grep -qs '"state": "finished"' runs/rounds/final/${A}_t${ts}_d${ds}/result.json && continue
    step "$A data seed $ds, training seed $ts" \
      uv run python scripts/rounds_run.py retrain $A --data-seed $ds --train-seed $ts
  done
}

retrain_improve() {  # retrain_improve <training seed> <data seed> <run ...>: runs in improve/
  local ts=$1 ds=$2; shift 2
  for A in "$@"; do
    grep -qs '"state": "finished"' runs/improve/final/${A}_t${ts}_d${ds}/result.json && continue
    step "improve $A data seed $ds, training seed $ts" \
      uv run python scripts/improve_run.py retrain $A --data-seed $ds --train-seed $ts
  done
}

log "queue start"
retrain 0 0 b6
control real50_pos 1
control real50_neg 1
retrain 1 0 b6 b7 b8 b9 b10 w5 w6 w7 w8 w9
retrain 1 0 b1 b2 b3 b4 b5 w1 w2 w3 w4
control real50_pos 2
retrain 1 0 c1 c2 q2 q3 q4 q5
retrain_improve 1 0 q2
control real50_neg 2

# D_test at 0.25 for everything above, next to the stored models at training seed 0.
uv run python - >> $LOG 2>&1 <<'PY'
import json
from agentic_synth.config import RUNS_DIR
from agentic_synth.detector.bears_eval import rates

def job(name):
    f = RUNS_DIR / "rounds" / "final" / name / "result.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    t = r.get("test") if r.get("state") == "finished" else None
    return (t["mean"], t["fa"]) if t else None

def arm(a, k, t):
    f = RUNS_DIR / "bears" / (f"bears_{a}_s{k}" + (f"_t{t}" if t else "") + ".json")
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return 50 * (r["test"]["bear"] + r["test"]["panda"]), rates(r["test_confusion"])["fa"]

def fmt(v):
    return "-" if v is None else f"AP {v[0]:.1f}, false alarms {v[1]:.1f}%"

print("[seeds] D_test at confidence 0.25")
print(f"check b6, data seed 0: submitted model {fmt(job('b6_d0'))}; "
      f"retrained at training seed 0 {fmt(job('b6_t0_d0'))}")
for a, label in (("real50_pos", "control"), ("real50_neg", "chosen by hand")):
    for t in (0, 1, 2):
        print(f"{label}, training seed {t}: " + "; ".join(f"d{k} {fmt(arm(a, k, t))}" for k in (0, 1, 2)))
groups = {"b1-b5": [f"b{i}" for i in range(1, 6)], "w1-w4": [f"w{i}" for i in range(1, 5)],
          "b6-b10": [f"b{i}" for i in range(6, 11)], "w5-w9": [f"w{i}" for i in range(5, 10)]}
for g, runs in groups.items():
    got = {r: job(f"{r}_t1_d0") for r in runs}
    fas = [v[1] for v in got.values() if v]
    mean = f"{sum(fas) / len(fas):.1f}%" if fas else "-"
    print(f"{g}, data seed 0, training seed 1: mean false alarms {mean} over {len(fas)} runs; "
          + "; ".join(f"{r} {fmt(v)}" for r, v in got.items()))
PY
log "all done"
