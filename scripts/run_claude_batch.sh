#!/usr/bin/env bash
# Run Claude Sonnet 4.6 and Opus 4.7 via Anthropic Batch API (50% discount).
# Two-pass batches per (model, dataset, hint) — sequential across configs.
#
# Usage:  bash scripts/run_claude_batch.sh
# Requires: ANTHROPIC_API_KEY in .env
set -uo pipefail

cd "$(dirname "$0")/.."
set -a; source .env; set +a

PY="/Users/mdisorbo/madm/.venv/bin/python"
N="${N:-250}"
MODELS=("claude-sonnet-4-6" "claude-opus-4-7")
DATASETS=(HotelBookings LendingClub WikipediaToxicity MovieLens)
mkdir -p logs

for model in "${MODELS[@]}"; do
  short="${model//\//_}"
  for ds in "${DATASETS[@]}"; do
    for hint in hint nohint; do
      nh=""; [ "$hint" = "nohint" ] && nh="1"
      log="logs/anthropic_${short}_${ds}_${hint}.log"
      echo "=== $model / $ds / $hint  | $(date) ==="
      MODEL="$model" DATASET="$ds" NOHINT="$nh" N_PER_CONDITION="$N" \
        "$PY" scripts/study3_batch_anthropic.py > "$log" 2>&1
      echo "    done at $(date)"
    done
  done
done
echo "ALL CLAUDE BATCHES DONE at $(date)"
