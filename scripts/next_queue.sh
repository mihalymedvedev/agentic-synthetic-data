#!/bin/zsh
# The next queue's runs (TODO.md), one after the other: open-loop runs (o1-o5, mode "open") and
# blind runs with check 3 and the server's photo tool (b11-b15). Each is a queued run of
# configs/runs.toml, and differs from the stored runs with stop rule v2 (b6-b10) in one thing.
# Per run: the workflow, then for a blind run the kinds into its naming log
# (scripts/blind_kinds.py), then the scoring: its sets on data seeds 1 and 2 at training seed 0
# (rounds_run.py final) and on data seed 0 at training seed 1, the model the tables use there
# (rounds_run.py retrain). About 2.6 h for an open-loop run and 3.9 h for a blind one.
#   screen -dmS asd-next caffeinate -is zsh scripts/next_queue.sh o1 b11 o2 b12 o3 b13
#
# A failed run is logged and the queue goes on. A run that has its final.json is not run again;
# a scoring job that has its result is skipped (improve_run.ensure). It takes the lock of the
# other queues (runs/blind_queue.lock) and waits while another job of this repo runs. No download.
set -u
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
(( $# )) || { print -u2 "usage: next_queue.sh <arm> [<arm> ...], e.g. o1 b11 o2 b12"; exit 2 }
LOG=runs/next_queue.log
LOCK=runs/blind_queue.lock
mkdir -p runs/rounds
log() { print -r -- "[next] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

uv run python - "$@" >> $LOG 2>&1 <<'PY' || { log "refused: $* (see $LOG)"; exit 2 }
import sys
from agentic_synth.config import run_registry
reg = run_registry()
ok = {r.arm for r in reg.queued if r.mode == "open" or (r.blind and r.check == 3)}
bad = [a for a in sys.argv[1:] if a not in ok]
sys.exit(f"no queued open-loop or check-3 blind run in configs/runs.toml: {bad}" if bad else 0)
PY

waited=0
until mkdir $LOCK 2>/dev/null; do
  holder=$(cat $LOCK/pid 2>/dev/null)
  if [[ -n $holder ]] && ! kill -0 $holder 2>/dev/null; then
    log "the lock's holder ($holder) is gone: taking the lock"
    rm -rf $LOCK
    continue
  fi
  (( waited++ )) || log "waiting for the queue that is running (pid ${holder:-?}): $*"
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

summary() {  # an arm's rounds on D_val, what it submitted, and its D_test results
  uv run python - $1 <<'PY'
import json, sys
from agentic_synth.config import RUNS_DIR
arm = sys.argv[1]
d = RUNS_DIR / "rounds" / arm
rounds = json.loads((d / "workflow" / "rounds.json").read_text())
out = [f"r{h['round']} {h['model']} AP {h['val']['mean']:.1f}, false alarms {h['val']['fa']:.1f}%"
       for h in rounds]
line = f"{len(rounds)} rounds on D_val: " + "; ".join(out)
line += f". Submitted {json.loads((d / 'final.json').read_text())['model']}. D_test (conf 0.25): "
got = []
for job in (f"{arm}_t1_d0", f"{arm}_d1", f"{arm}_d2"):
    f = RUNS_DIR / "rounds" / "final" / job / "result.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    t = res.get("test") if res.get("state") == "finished" else None
    got.append(f"{job}: " + (f"AP {t['mean']:.1f}, false alarms {t['fa']:.1f}%" if t else "no result"))
print(line + "; ".join(got))
sys.exit(any("no result" in x for x in got))
PY
}

run_arm() {
  local A=$1
  gpu_free
  log "workflow run $A"
  uv run python -m agentic_synth.improve.workflow run --arm $A >> $LOG 2>&1 || { log "run $A failed"; return 1 }
  if [[ $A == b* ]]; then
    uv run python scripts/blind_kinds.py $A >> $LOG 2>&1 || { log "kinds of $A failed"; return 1 }
  fi
  log "scoring $A: data seeds 1 and 2, and data seed 0 at training seed 1"
  uv run python scripts/rounds_run.py final $A >> $LOG 2>&1 || { log "scoring $A failed"; return 1 }
  uv run python scripts/rounds_run.py retrain $A --data-seed 0 --train-seed 1 >> $LOG 2>&1 \
    || { log "data seed 0 of $A failed"; return 1 }
  local res
  res=$(summary $A 2>> $LOG) || { log "scoring $A is not complete: $res"; return 1 }
  log "done $A. $res"
}

log "queue start: $*"
for A in "$@"; do
  run_arm $A || log "going on after: $A"
done
log "all done: $*"
