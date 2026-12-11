#!/usr/bin/env bash
# "Told" variants, 2026-12-10: the downstream model is told the prediction came from another AI model.
# A: LLM predicts, Jev 1.14 escalates (all eight LLMs). B: Jev predicts, LLM escalates (same five models and
# settings as scripts/run_pipeline_jev_llm.sh). Three passes each; finished files are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
export TOLD=1
mkdir -p logs
for m in Qwen3.5-4B Qwen3.5-9B gemma-3-4b-it gemma-3-12b-it claude-sonnet-4-6 claude-opus-4-7 gpt-5-nano gpt-5-mini; do
  ( for pass in 1 2 3; do echo "=== A told $m pass $pass $(date)"; .venv/bin/python scripts/pipeline_llm_jev.py --models $m; done ) >> logs/pipeline_told_A_$m.log 2>&1 &
done
job() {
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== B told $name pass $pass $(date)"
    env PROVIDER=openrouter THINKING=0 NOHINT=0 MODEL_OUTPUT_NAME=$name "$@" .venv/bin/python scripts/pipeline_jev_llm.py
  done >> logs/pipeline_told_B_$name.log 2>&1
}
job Qwen3.5-9B     OPENROUTER_PROVIDER=Together  MODEL=qwen/qwen3.5-9b &
job gemma-3-4b-it  OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-4b-it &
job gemma-3-12b-it OPENROUTER_PROVIDER=DeepInfra MODEL=google/gemma-3-12b-it &
job gpt-5-nano     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-nano &
job gpt-5-mini     OPENROUTER_PROVIDER=OpenAI    MODEL=openai/gpt-5-mini NOREASONING=1 &
wait
echo "ALL DONE $(date)"
