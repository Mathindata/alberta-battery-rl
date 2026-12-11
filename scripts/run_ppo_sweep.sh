#!/usr/bin/env bash
# PPO runs. One lane per seed, lanes run in parallel (one CPU core each).
#   Stage 1:  bash scripts/run_ppo_sweep.sh 1 0 1
#   Stage 2:  START=P2_beta bash scripts/run_ppo_sweep.sh 2 0 1      (live learner, started from <START>_s<seed>)
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=$1; shift; SEEDS=("$@")
OUT=${OUT:-results/ppo/runs}; LOG=${LOG:-results/ppo/logs}; PY=${PY:-python}; mkdir -p "$LOG"

run() {   # name, seed, script, extra args...
  local name=$1 seed=$2 script=$3; shift 3
  if [ -f "$OUT/${name}_s${seed}/years.json" ]; then echo "skip $name s$seed (done)"; return; fi
  for attempt in 1 2; do
    "$PY" -u "$script" --name "$name" --seed "$seed" --out "$OUT" "$@" > "$LOG/${name}_s${seed}.log" 2>&1 && break
    echo "$name s$seed failed (attempt $attempt): $(tail -n 1 "$LOG/${name}_s${seed}.log")"; sleep $((20 + 10 * seed))
  done
  tail -n 1 "$LOG/${name}_s${seed}.log"
}

lane() {
  local s=$1
  if [ "$STAGE" = 1 ]; then
    run P2_beta          "$s" scripts/10_train_ppo.py --action beta
    run P1_discrete      "$s" scripts/10_train_ppo.py --action discrete
    run P3_beta_forecast "$s" scripts/10_train_ppo.py --action beta --forecast
  else
    run P4_live "$s" scripts/11_live_ppo.py --start "$OUT/${START}_s${s}"
  fi
}

for s in "${SEEDS[@]}"; do lane "$s" & sleep 15; done
wait
