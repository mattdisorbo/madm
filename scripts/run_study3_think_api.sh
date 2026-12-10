#!/usr/bin/env bash
# COLM revision: re-run Qwen3.5-9B extended-thinking runs at higher N.
#
# The thinking runs were the only n=50 results in the paper (everything else is
# n=250); reviewers flagged the small sample. This tops them up to N (default
# 200) across the 4 main-body datasets x {baseline, cost4 framing} = 8 jobs run
# in parallel. study3.py's resume logic appends to existing CSVs, so this is
# safe to re-run if interrupted.
#
# Usage:           bash scripts/run_study3_think_api.sh
# Tunable:  N=200 WORKERS=8 bash scripts/run_study3_think_api.sh
set -uo pipefail

cd "$(dirname "$0")/.."                       # repo root
set -a; source .env; set +a                   # TOGETHER_API_KEY

PY="/Users/mdisorbo/madm/.venv/bin/python"    # reuse existing venv, no uv sync
N="${N:-200}"
WORKERS="${WORKERS:-8}"
DATASETS=(HotelBookings LendingClub WikipediaToxicity MovieLens)
mkdir -p logs

echo "=== Qwen3.5-9B thinking runs | N=$N | WORKERS=$WORKERS/job | $(date) ==="
pids=()
for ds in "${DATASETS[@]}"; do
  for framing in baseline cost4; do
    cost=""; [ "$framing" = "cost4" ] && cost="4"
    log="logs/think_${ds}_${framing}.log"
    PROVIDER=together MODEL="Qwen/Qwen3.5-9B" THINKING=1 \
      N_PER_CONDITION="$N" WORKERS="$WORKERS" DATASET="$ds" COST_RATIO="$cost" \
      "$PY" scripts/study3.py >"$log" 2>&1 &
    pids+=($!)
    echo "  launched $ds / $framing  (pid $!)  -> $log"
  done
done

echo "=== ${#pids[@]} jobs running. Waiting for completion... ==="
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=$((fail+1)); done
echo "=== DONE | $fail job(s) exited non-zero | $(date) ==="
