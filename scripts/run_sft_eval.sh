#!/usr/bin/env bash
# Eval the Qwen3.5-9B SFT model via Together serverless.
# 4 main-body datasets x {hint, nohint} = 8 parallel jobs.
set -uo pipefail

cd "$(dirname "$0")/.."
set -a; source .env; set +a

PY="/Users/mdisorbo/madm/.venv/bin/python"
MODEL="${MODEL:-harang/Qwen3.5-9B-hotel-escalation-ba492025}"
N="${N:-250}"
WORKERS="${WORKERS:-10}"
DATASETS=(HotelBookings LendingClub WikipediaToxicity MovieLens)
mkdir -p logs

echo "=== SFT eval | $MODEL | N=$N | $(date) ==="
pids=()
for ds in "${DATASETS[@]}"; do
  for hint in hint nohint; do
    nh=""; [ "$hint" = "nohint" ] && nh="1"
    log="logs/sft_eval_${ds}_${hint}.log"
    PROVIDER=together MODEL="$MODEL" THINKING=0 NOHINT="$nh" \
      N_PER_CONDITION="$N" WORKERS="$WORKERS" DATASET="$ds" \
      "$PY" scripts/study3.py >"$log" 2>&1 &
    pids+=($!)
    echo "  launched $ds / $hint  (pid $!)"
  done
done

echo "=== waiting on ${#pids[@]} jobs ==="
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail+1)); done
echo "=== SFT eval DONE | $fail non-zero | $(date) ==="
