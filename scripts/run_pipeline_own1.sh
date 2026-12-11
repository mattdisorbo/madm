#!/usr/bin/env bash
# "own1" variant, 2026-12-10: Jev predicts, LLM escalates, single user message calling it "your prediction".
# Identical to the told variant (scripts/run_pipeline_told.sh, part B) except the attribution words.
# Same five models and settings. Three passes each; finished files are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
export OWN1=1
mkdir -p logs
job() {
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== B own1 $name pass $pass $(date)"
    env PROVIDER=openrouter THINKING=0 NOHINT=0 MODEL_OUTPUT_NAME=$name "$@" .venv/bin/python scripts/pipeline_jev_llm.py
  done >> logs/pipeline_own1_B_$name.log 2>&1
}
job Qwen3.5-9B     OPENROUTER_PROVIDER=Together  MODEL=qwen/qwen3.5-9b &
job gemma-3-4b-it  OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-4b-it &
job gemma-3-12b-it OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-12b-it &
job gpt-5-nano     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-nano &
job gpt-5-mini     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-mini NOREASONING=1 &
wait
echo "ALL DONE $(date)"
