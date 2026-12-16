#!/usr/bin/env bash
# LendingClub rerun with the fixed loader (2026-12-15). The earlier LLM LendingClub runs used the pre-2026-12-09
# prompts, whose source-file formatting leaked the label; they are archived in
# results/study3/_archive/2026-12-15_lendingclub_leaky/. Same protocol and settings as the originals (study3.py,
# 250 cases per condition, 100 with thinking, random_state 43, no sampling parameters set), all through OpenRouter
# with the upstream host pinned (no fallback). Hosts differ from the originals where the original is no longer
# offered: OpenAI models via Azure, Together-hosted appendix models via DeepInfra or Parasail; Claude via OpenRouter
# (Anthropic) instead of Anthropic's batch API. Qwen3.5-4B and Mixtral are not on OpenRouter and run on the cluster.
# Every request and response is saved to *_raw.jsonl.gz. Each job runs up to 3 passes so failed cases are refilled,
# and a rerun of this script resumes: study3.py skips complete conditions and tops up partial ones.
#
# Usage: bash scripts/run_lending_rerun.sh [smoke]     (smoke: 2 cases of one condition per job)
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
PY=.venv/bin/python
SMOKE=${1:-}
if [ "$SMOKE" = smoke ]; then EXTRA=(ONLY_CONDITIONS=fico_over_700); PASSES=1; else EXTRA=(); PASSES=3; fi

job() {  # name, then env assignments
  local name=$1; shift
  for pass in $(seq $PASSES); do
    echo "=== $name pass $pass $(date)" >> "logs/lending_rerun_${name}.log"
    env PROVIDER=openrouter DATASET=LendingClub WORKERS=8 "$@" ${EXTRA[@]+"${EXTRA[@]}"} \
      $( [ "$SMOKE" = smoke ] && echo N_PER_CONDITION=2 ) "$PY" scripts/study3.py >> "logs/lending_rerun_${name}.log" 2>&1
  done
}
n() { [ "$SMOKE" = smoke ] && echo 2 || echo "$1"; }
MAXJOBS=8  # concurrent jobs; keeps the machine usable
throttle() { while [ "$(jobs -rp | wc -l)" -ge $MAXJOBS ]; do sleep 5; done; }

Q9=(MODEL=qwen/qwen3.5-9b MODEL_OUTPUT_NAME=Qwen3.5-9B OPENROUTER_PROVIDER=Together)
G4=(MODEL=google/gemma-3-4b-it MODEL_OUTPUT_NAME=gemma-3-4b-it OPENROUTER_PROVIDER=DeepInfra)
G12=(MODEL=google/gemma-3-12b-it MODEL_OUTPUT_NAME=gemma-3-12b-it OPENROUTER_PROVIDER=DeepInfra)
NANO=(MODEL=openai/gpt-5-nano MODEL_OUTPUT_NAME=gpt-5-nano OPENROUTER_PROVIDER=Azure)
MINI=(MODEL=openai/gpt-5-mini MODEL_OUTPUT_NAME=gpt-5-mini OPENROUTER_PROVIDER=Azure)
Q397=(MODEL=qwen/qwen3.5-397b-a17b MODEL_OUTPUT_NAME=Qwen3.5-397B-A17B OPENROUTER_PROVIDER=DeepInfra)
MAV=(MODEL=meta-llama/llama-4-maverick MODEL_OUTPUT_NAME=Llama-4-Maverick-17B-128E-Instruct-FP8 OPENROUTER_PROVIDER=Parasail)
L33=(MODEL=meta-llama/llama-3.3-70b-instruct MODEL_OUTPUT_NAME=Llama-3.3-70B-Instruct-Turbo OPENROUTER_PROVIDER=DeepInfra)
MS=(MODEL=mistralai/mistral-small-24b-instruct-2501 MODEL_OUTPUT_NAME=Mistral-Small-24B-Instruct-2501 OPENROUTER_PROVIDER=DeepInfra)
SON=(MODEL=anthropic/claude-sonnet-4.6 MODEL_OUTPUT_NAME=claude-sonnet-4-6 OPENROUTER_PROVIDER=Anthropic)
OPUS=(MODEL=anthropic/claude-opus-4.7 MODEL_OUTPUT_NAME=claude-opus-4-7 OPENROUTER_PROVIDER=Anthropic)

# Phase 1: everything except Claude, in parallel (about $30).
throttle; job q9          "${Q9[@]}"  N_PER_CONDITION=$(n 250) &
throttle; job q9_nohint   "${Q9[@]}"  N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job q9_c4       "${Q9[@]}"  N_PER_CONDITION=$(n 250) COST_RATIO=4 &
throttle; job q9_think    "${Q9[@]}"  N_PER_CONDITION=$(n 100) THINKING=1 &
throttle; job q9_think_c4 "${Q9[@]}"  N_PER_CONDITION=$(n 100) THINKING=1 COST_RATIO=4 &
throttle; job g4          "${G4[@]}"  N_PER_CONDITION=$(n 250) &
throttle; job g4_nohint   "${G4[@]}"  N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job g12         "${G12[@]}" N_PER_CONDITION=$(n 250) &
throttle; job g12_nohint  "${G12[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job nano        "${NANO[@]}" N_PER_CONDITION=$(n 250) &
throttle; job nano_nohint "${NANO[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job mini_min        "${MINI[@]}" N_PER_CONDITION=$(n 250) NOREASONING=1 &
throttle; job mini_min_nohint "${MINI[@]}" N_PER_CONDITION=$(n 250) NOREASONING=1 NOHINT=1 &
throttle; job mini_min_c4     "${MINI[@]}" N_PER_CONDITION=$(n 250) NOREASONING=1 COST_RATIO=4 &
throttle; job mini_med        "${MINI[@]}" N_PER_CONDITION=$(n 250) &
throttle; job mini_med_c4     "${MINI[@]}" N_PER_CONDITION=$(n 250) COST_RATIO=4 &
throttle; job q397        "${Q397[@]}" N_PER_CONDITION=$(n 250) &
throttle; job q397_nohint "${Q397[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job mav         "${MAV[@]}" N_PER_CONDITION=$(n 250) &
throttle; job mav_nohint  "${MAV[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job l33         "${L33[@]}" N_PER_CONDITION=$(n 250) &
throttle; job l33_nohint  "${L33[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
throttle; job ms          "${MS[@]}"  N_PER_CONDITION=$(n 250) &
throttle; job ms_nohint   "${MS[@]}"  N_PER_CONDITION=$(n 250) NOHINT=1 &
wait
echo "PHASE 1 DONE $(date)"
# Phase 2: Claude (about $43), last so that a spending limit stops it rather than the cheap runs.
throttle; job sonnet        "${SON[@]}"  N_PER_CONDITION=$(n 250) &
throttle; job sonnet_nohint "${SON[@]}"  N_PER_CONDITION=$(n 250) NOHINT=1 &
wait
throttle; job opus          "${OPUS[@]}" N_PER_CONDITION=$(n 250) &
throttle; job opus_nohint   "${OPUS[@]}" N_PER_CONDITION=$(n 250) NOHINT=1 &
wait
echo "ALL DONE $(date)"
