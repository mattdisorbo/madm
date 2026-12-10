#!/usr/bin/env bash
# GPT-5-mini, minimal reasoning, no signal, for the self-estimate in Figures 4-5 (2026-12-09).
# The paper's GPT-5-mini baseline is minimal reasoning; its no-signal runs existed only at medium
# reasoning. Same three datasets as the minimal signal runs (MovieLens was never run at minimal).
# The direct OpenAI key's project is archived, so calls go through OpenRouter pinned to OpenAI with
# the same settings (reasoning effort minimal, max 2048 tokens). Every request and response is saved
# to *_raw.jsonl.gz. LendingClub uses the pre-2026-12-09 prompt format, like every LLM run.
# ONLY_CONDITIONS lists all conditions so the per-run summary is not written; rebuild it afterwards.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
PY=.venv/bin/python
COMMON=(PROVIDER=openrouter OPENROUTER_PROVIDER=OpenAI MODEL=openai/gpt-5-mini MODEL_OUTPUT_NAME=gpt-5-mini
        NOREASONING=1 NOHINT=1 THINKING=0 N_PER_CONDITION=250 WORKERS=16)
H=no_special_requests,lead_90_180,lead_30_90,no_prev_cancel,no_deposit,has_special_requests,lead_under_30,lead_under_30_special,lead_under_7,repeated_special
W=contains_troll,contains_vandal,contains_stop,contains_love,contains_wikipedia,contains_page,contains_article,contains_please,contains_link,contains_thank
L=dti_over_30,loan_under_5000,dti_over_25,dti_under_10,loan_over_25000,fico_650_680,fico_650_700_dti_under_20,fico_over_700,fico_over_750_dti_under_20,fico_over_750_loan_under_20000

job() {
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== $name pass $pass $(date)" >> "logs/gpt5mini_minimal_nohint_${name}.log"
    env "${COMMON[@]}" "$@" "$PY" scripts/study3.py >> "logs/gpt5mini_minimal_nohint_${name}.log" 2>&1
  done
}
job hotel   DATASET=HotelBookings ONLY_CONDITIONS=$H &
job wiki    DATASET=WikipediaToxicity ONLY_CONDITIONS=$W &
job lending DATASET=LendingClub LENDING_LEGACY=1 ONLY_CONDITIONS=$L &
wait
echo "ALL DONE $(date)"
