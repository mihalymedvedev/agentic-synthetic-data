#!/bin/zsh
# Experiment B, workflow mode with stop rule v2: the arms given, one after the other, blind or
# not. Each is a run of src/agentic_synth/improve/workflow.py for a workflow arm with stop = 2 in
# configs/runs.toml (one weak round does not end the run, two in a row do: improve/rules.py,
# verdicts), then its scoring as for the other rounds runs (rounds_run.py final: the
# submitted image sets trained again on data seeds 1 and 2, scored on D_test). A failed run is
# logged and the queue goes on. One GPU: this queue and the blind queue (blind_queue.sh) share a
# lock (runs/blind_queue.lock), so a second queue of either kind waits for the first, and each
# run waits while another of this repo's jobs is running. No download: HF_HUB_OFFLINE=1. Needs
# rounds_run.py reference first. Detached:
#   screen -dmS asd-stop2 caffeinate -is zsh scripts/stop2_queue.sh b6 b7 w5
set -u
cd "${0:A:h}/.."
export HF_HUB_OFFLINE=1
(( $# )) || { print -u2 "usage: stop2_queue.sh <arm> [<arm> ...], e.g. b6 b7 w5"; exit 2 }
LOG=runs/stop2_queue.log
LOCK=runs/blind_queue.lock
mkdir -p runs/rounds
log() { print -r -- "[stop2] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }

# Each arm has to be a workflow run of the registry with stop rule v2: any other arm would run
# with the first stop rule, and an arm with no entry would get no server at all.
uv run python - "$@" >> $LOG 2>&1 <<'PY' || { log "refused: $* (see $LOG)"; exit 2 }
import sys
from agentic_synth.config import run_registry
reg = run_registry()
ok = {r.arm for r in reg.every if r.mode == "workflow"} & reg.stop2_arms()
bad = [a for a in sys.argv[1:] if a not in ok]
sys.exit(f"no workflow run with stop = 2 in configs/runs.toml: {bad}" if bad else 0)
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
  (( waited++ )) || log "waiting for the queue that is running (pid ${holder:-?}): $*"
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

rounds_of() {  # an arm's rounds on D_val, each with its weak rounds in a row, and what it submitted
  uv run python - $1 <<'PY'
import json, sys
from agentic_synth.config import RUNS_DIR
d = RUNS_DIR / "rounds" / sys.argv[1]
rounds = json.loads((d / "workflow" / "rounds.json").read_text())
out = [
    f"r{h['round']} {h['model']} AP {h['val']['mean']:.1f}, false alarms {h['val']['fa']:.1f}%"
    f" (weak in a row: {h['verdict']['weak_run']})"
    for h in rounds
]
print(f"{len(rounds)} rounds on D_val: " + "; ".join(out)
      + f". Submitted {json.loads((d / 'final.json').read_text())['model']}")
PY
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
  log "workflow run $A, stop rule v2"
  uv run python -m agentic_synth.improve.workflow run --arm $A >> $LOG 2>&1 || { log "run $A failed"; return 1 }
  log "$A: $(rounds_of $A 2>> $LOG)"
  log "scoring: rounds_run.py final $A"
  uv run python scripts/rounds_run.py final $A >> $LOG 2>&1 || { log "scoring $A failed"; return 1 }
  local res
  res=$(scored $A 2>> $LOG) || { log "scoring $A is not complete: $res"; return 1 }
  log "done $A. D_test (conf 0.25): $res"
}

log "queue start: $*"
for A in "$@"; do
  run_arm $A || log "going on after: $A"
done
log "all done: $*"
