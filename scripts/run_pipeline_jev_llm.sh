#!/usr/bin/env bash
# Pipeline B (Jev 1.14 predicts, LLM escalates), 2026-12-10. Settings match each model's main runs:
# Qwen3.5-9B thinking off on Together; Gemma via OpenRouter (pinned to DeepInfra here; the original runs
# were unpinned); GPT-5-nano at OpenAI's default medium reasoning; GPT-5-mini at minimal reasoning.
# Qwen3.5-4B is not served on OpenRouter and the Together key is dead, so it is not included.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
job() {
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== $name pass $pass $(date)"
    env PROVIDER=openrouter THINKING=0 NOHINT=0 MODEL_OUTPUT_NAME=$name "$@" .venv/bin/python scripts/pipeline_jev_llm.py
  done >> logs/pipeline_jev_llm_$name.log 2>&1
}
job Qwen3.5-9B     OPENROUTER_PROVIDER=Together  MODEL=qwen/qwen3.5-9b &
job gemma-3-4b-it  OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-4b-it &
job gemma-3-12b-it OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-12b-it &
job gpt-5-nano     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-nano &
job gpt-5-mini     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-mini NOREASONING=1 &
wait
echo "ALL DONE $(date)"
