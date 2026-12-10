#!/usr/bin/env bash
# Data fixes of 2026-12-09 (see results/study3/_archive/2026-12-09/README.md).
#  1. Rerun Hotel lead_under_30_special for Qwen3.5-9B without thinking (baseline and cost framing):
#     the old files held lead_under_30 cases.
#  2. Top up Qwen3.5-9B thinking conditions to 100 distinct cases after removing repeated cases.
# Original runs used Together directly; that key no longer works, so calls go through OpenRouter
# pinned to Together (no fallback). Every request and response is saved to *_raw.jsonl.gz.
# Each job runs up to 3 passes so parse failures are refilled.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
PY=.venv/bin/python
COMMON=(PROVIDER=openrouter OPENROUTER_PROVIDER=Together MODEL=qwen/qwen3.5-9b MODEL_OUTPUT_NAME=Qwen3.5-9B WORKERS=8)

job() {  # name, then env assignments
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== $name pass $pass $(date)" >> "logs/fix_${name}.log"
    env "${COMMON[@]}" "$@" "$PY" scripts/study3.py >> "logs/fix_${name}.log" 2>&1
  done
}

H_BASE=has_special_requests,lead_under_30_special,lead_under_30,lead_under_7,no_deposit,no_prev_cancel,repeated_special
L_ALL=dti_under_10,fico_650_680,fico_650_700_dti_under_20,fico_over_700,fico_over_750_dti_under_20,fico_over_750_loan_under_20000,loan_over_25000
M_ALL=avg_diff_030_050,avg_diff_050_070,avg_diff_070_100,avg_diff_100_130,avg_diff_130_160,avg_diff_160_200,avg_diff_over_200
W_BASE=contains_article,contains_link,contains_love,contains_please,contains_thank,contains_wikipedia
W_COST=contains_article,contains_link,contains_love,contains_page,contains_please,contains_thank,contains_wikipedia

job hotel_lu30s_nothink      DATASET=HotelBookings THINKING=0 N_PER_CONDITION=250 ONLY_CONDITIONS=lead_under_30_special &
job hotel_lu30s_nothink_c4   DATASET=HotelBookings THINKING=0 N_PER_CONDITION=250 ONLY_CONDITIONS=lead_under_30_special COST_RATIO=4 &
job think_hotel              DATASET=HotelBookings THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$H_BASE &
job think_hotel_c4           DATASET=HotelBookings THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$H_BASE COST_RATIO=4 &
job think_lending            DATASET=LendingClub LENDING_LEGACY=1 THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$L_ALL &
job think_lending_c4         DATASET=LendingClub LENDING_LEGACY=1 THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$L_ALL COST_RATIO=4 &
job think_movielens          DATASET=MovieLens THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$M_ALL &
job think_movielens_c4       DATASET=MovieLens THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$M_ALL COST_RATIO=4 &
job think_wiki               DATASET=WikipediaToxicity THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$W_BASE &
job think_wiki_c4            DATASET=WikipediaToxicity THINKING=1 N_PER_CONDITION=100 ONLY_CONDITIONS=$W_COST COST_RATIO=4 &
wait
echo "ALL DONE $(date)"
