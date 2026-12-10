#!/usr/bin/env bash
# COLM revision: run new models for main results via OpenRouter.
# 3 models x 4 main-body datasets x {hint, nohint} = 24 jobs total.
# Models run sequentially; the 8 dataset-x-framing jobs within a model run in parallel.
#
# Usage:  bash scripts/run_new_models_openrouter.sh
# Tunable: N=250 WORKERS=10 bash scripts/run_new_models_openrouter.sh
set -uo pipefail

cd "$(dirname "$0")/.."
set -a; source .env; set +a

PY="/Users/mdisorbo/madm/.venv/bin/python"
N="${N:-250}"
WORKERS="${WORKERS:-10}"
DATASETS=(HotelBookings LendingClub WikipediaToxicity MovieLens)
MODELS=(
  # "qwen/qwen3.5-27b"  # dropped: OpenRouter ignores enable_thinking=False, ~$400 cost
  "google/gemma-3-4b-it"
  "google/gemma-3-12b-it"
)
mkdir -p logs

for model in "${MODELS[@]}"; do
  short=$(echo "$model" | awk -F/ '{print $NF}')
  echo "=== $model | N=$N | WORKERS=$WORKERS/job | $(date) ==="
  pids=()
  for ds in "${DATASETS[@]}"; do
    for hint in hint nohint; do
      nh=""; [ "$hint" = "nohint" ] && nh="1"
      log="logs/or_${short}_${ds}_${hint}.log"
      PROVIDER=openrouter MODEL="$model" THINKING=0 NOHINT="$nh" \
        N_PER_CONDITION="$N" WORKERS="$WORKERS" DATASET="$ds" \
        "$PY" scripts/study3.py >"$log" 2>&1 &
      pids+=($!)
      echo "  launched $short / $ds / $hint  (pid $!)"
    done
  done
  echo "=== waiting on ${#pids[@]} jobs for $short ==="
  fail=0
  for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail+1)); done
  echo "=== $short DONE | $fail non-zero | $(date) ==="
done
echo "ALL MODELS DONE | $(date)"
