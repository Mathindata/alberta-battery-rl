#!/usr/bin/env bash
# DQN sweeps. One lane per seed, lanes run in parallel (one CPU core each).
#   Stage A (encoders, double + dueling + 12-step):   bash scripts/run_dqn_sweep.sh A 40000 0 1
#   Stage B (variants on one encoder):                 BEST=E2_resmlp bash scripts/run_dqn_sweep.sh B 40000 0 1
# On a GPU machine, add more seeds (e.g. 0 1 2 3 4).
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=$1; UPD=$2; shift 2; SEEDS=("$@")
OUT=${OUT:-results/dqn/runs}; LOG=${LOG:-results/dqn/logs}; PY=${PY:-python}; mkdir -p "$LOG"

run() {   # name, seed, extra args...
  local name=$1 seed=$2; shift 2
  if [ -f "$OUT/${name}_s${seed}/years.json" ]; then echo "skip $name s$seed (done)"; return; fi
  for attempt in 1 2; do              # one retry: a library load can fail when two runs start at the same moment
    "$PY" -u scripts/07_train_dqn.py --name "$name" --seed "$seed" --updates "$UPD" --out "$OUT" "$@" > "$LOG/${name}_s${seed}.log" 2>&1 && break
    echo "$name s$seed failed (attempt $attempt): $(tail -n 1 "$LOG/${name}_s${seed}.log")"; sleep $((20 + 10 * seed))
  done
  tail -n 1 "$LOG/${name}_s${seed}.log"
}

lane() {
  local s=$1
  if [ "$STAGE" = A ]; then
    for e in E1_mlp E3_densemlp E2_resmlp E5_gru E6_transformer E4_tcn; do run "$e" "$s" --encoder "$e"; done
  else
    run "${BEST}_vanilla"   "$s" --encoder "$BEST" --no-double --no-dueling --n-step 1
    run "${BEST}_double"    "$s" --encoder "$BEST" --no-dueling --n-step 1
    run "${BEST}_dueling"   "$s" --encoder "$BEST" --n-step 1
    run "${BEST}_quantile"  "$s" --encoder "$BEST" --quantiles 32
    run "${BEST}_forecast"  "$s" --encoder "$BEST" --forecast
  fi
}

for s in "${SEEDS[@]}"; do lane "$s" & sleep 15; done   # stagger the lanes
wait
"$PY" scripts/08_eval_dqn.py --runs "$OUT"
