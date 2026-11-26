#!/bin/zsh
# Training supervisor (2026-11-15), detached:  screen -dmS asd-tune caffeinate -is zsh scripts/tune_queue.sh
# 1. The default recipe twice (train seeds 0, 1): the reference both tuners see.
# 2. Wait for the agent (a Claude Code session with the asd-tune MCP server, prompts/tune_agent.md);
#    it writes runs/tune/agent/final.json when it submits.
# 3. Random search with the same budget, knobs and selection rule.
# 4. Both picks on data seeds 1 and 2, every pick on D_test; then reports/tune.md.
set -u
cd "${0:A:h}/.."
LOG=runs/night.log
log() { print -r -- "[tune] $(date '+%Y-%m-%d %H:%M') $*" | tee -a $LOG }
step() { uv run python scripts/tune_run.py "$@" >> runs/tune_queue.log 2>&1 || log "FAILED $*" }

log "1. reference runs"
step reference
touch runs/tune/reference_ready
log "2. waiting for the agent's submission"
while [[ ! -f runs/tune/agent/final.json ]]; do sleep 60; done
log "agent submitted: $(uv run python -c 'import json;d=json.load(open("runs/tune/agent/final.json"));print(d["run_id"], d["config"], d["dev"]["mean"])')"
log "3. random search"
step random
log "4. final retrains"
step final
step report
log "all done"
