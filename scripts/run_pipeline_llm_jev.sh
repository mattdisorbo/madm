#!/usr/bin/env bash
# Pipeline A (LLM predicts, Jev 1.14 escalates), 2026-12-10. Waits for Qwen3.5-9B's regenerated Turn 1
# (scripts/pipeline_qwen9b_turn1.py) before running it. Three passes each; finished files are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
for m in Qwen3.5-4B gemma-3-4b-it gemma-3-12b-it claude-sonnet-4-6 claude-opus-4-7 gpt-5-nano gpt-5-mini; do
  ( for pass in 1 2 3; do echo "=== $m pass $pass $(date)"; .venv/bin/python scripts/pipeline_llm_jev.py --models $m; done ) >> logs/pipeline_llm_jev_$m.log 2>&1 &
done
while [ "$(ls results/pipelines/qwen9b_turn1/*.csv 2>/dev/null | wc -l)" -lt 30 ] || pgrep -f pipeline_qwen9b_turn1.py >/dev/null; do sleep 20; done
for pass in 1 2 3; do echo "=== Qwen3.5-9B pass $pass $(date)"; .venv/bin/python scripts/pipeline_llm_jev.py --models Qwen3.5-9B; done >> logs/pipeline_llm_jev_Qwen3.5-9B.log 2>&1
wait
echo "ALL DONE $(date)"
