#!/bin/zsh
# Experiment B, blind discovery in workflow mode: the arms given, one after the other. Each is a
# run of src/agentic_synth/improve/workflow.py for an arm with blind = true in configs/runs.toml
# (no tool says what the false alarms are; Qwen3.5-9B names them from the photos), then its
# scoring as for the other rounds runs (rounds_run.py final: the submitted image sets trained
# again on data seeds 1 and 2, scored on D_test). A failed run is logged and the queue goes on.
# One GPU: a second queue waits for the first (runs/blind_queue.lock), and each run waits while
# another of this repo's jobs is running. No download: HF_HUB_OFFLINE=1. Needs rounds_run.py
# reference first. Detached:
#   screen -dmS asd-blind caffeinate -is zsh scripts/blind_queue.sh b1
#   screen -dmS asd-blind2 caffeinate -is zsh scripts/blind_queue.sh b2 b3 b4
set -u
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1
(( $# )) || { print -u2 "usage: blind_queue.sh <arm> [<arm> ...], e.g. b1"; exit 2 }
LOG=runs/blind_queue.log
LOCK=runs/blind_queue.lock
mkdir -p runs/rounds
log() { print -r -- "[blind] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

# Each arm has to be a blind workflow run of the registry: any other arm would get the tools
# that name the kinds, and an arm with no entry no server at all.
uv run python - "$@" >> $LOG 2>&1 <<'PY' || { log "refused: $* (see $LOG)"; exit 2 }
import sys
from agentic_synth.config import run_registry
blind = {r.arm for r in run_registry().blind if r.mode == "workflow"}
bad = [a for a in sys.argv[1:] if a not in blind]
sys.exit(f"no blind workflow run in configs/runs.toml: {bad}" if bad else 0)
PY

# One queue at a time. The lock is a folder with the holder's pid; a holder that is gone (a
# queue that was killed) no longer holds it.
waited=0
until mkdir $LOCK 2>/dev/null; do
  holder=$(cat $LOCK/pid 2>/dev/null)
  if [[ -n $holder ]] && ! kill -0 $holder 2>/dev/null; then
    log "the lock's holder ($holder) is gone: taking the lock"
    rm -rf $LOCK
    continue
  fi
  (( waited++ )) || log "waiting for the blind queue that is running (pid ${holder:-?}): $*"
  sleep 60
done
print $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
trap 'exit 130' INT TERM

# Another queue's run, scoring or job of this repo (the workers are the GPU's users).
JOBS='agentic_synth\.(improve|tune)\.(worker|workflow|qwen_agent)|scripts/(rounds|improve|tune|bears)_run\.py|scripts/check_retrain\.py'
gpu_free() {
  local said=0
  while pgrep -f "$JOBS" > /dev/null; do
    (( said++ )) || log "waiting for another job of this repo to end: $(pgrep -fl "$JOBS" | head -1 | cut -c1-120)"
    sleep 60
  done
}

scored() {  # the three D_test results of an arm's submitted sets: data seeds 0, 1, 2
  uv run python - $1 <<'PY'
import json, sys
from agentic_synth.config import RUNS_DIR
out = []
for k in (0, 1, 2):
    f = RUNS_DIR / "rounds" / "final" / f"{sys.argv[1]}_d{k}" / "result.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    t = res.get("test") if res.get("state") == "finished" else None
    out.append(f"d{k}: " + (f"AP {t['mean']:.1f}, false alarms {t['fa']:.1f}%" if t else "no result"))
print("; ".join(out))
sys.exit(any("no result" in x for x in out))
PY
}

run_arm() {
  local A=$1
  gpu_free
  log "blind workflow run $A"
  uv run python -m agentic_synth.improve.workflow run --arm $A >> $LOG 2>&1 || { log "run $A failed"; return 1 }
  log "scoring: rounds_run.py final $A"
  uv run python scripts/rounds_run.py final $A >> $LOG 2>&1 || { log "scoring $A failed"; return 1 }
  local res
  res=$(scored $A 2>> $LOG) || { log "scoring $A is not complete: $res"; return 1 }
  log "done $A. D_test (conf 0.25): $res. Naming log: runs/rounds/$A/blind/naming_r*.json"
}

log "queue start: $*"
for A in "$@"; do
  run_arm $A || log "going on after: $A"
done
log "all done: $*"
