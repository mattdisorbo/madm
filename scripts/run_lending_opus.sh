#!/usr/bin/env bash
# Finish the Claude Opus 4.7 part of the LendingClub rerun (scripts/run_lending_rerun.sh stopped at the spending
# limit). Same settings; study3.py tops up partial conditions and skips complete ones. Up to 3 passes.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
OPUS=(PROVIDER=openrouter DATASET=LendingClub WORKERS=8 N_PER_CONDITION=250 MODEL=anthropic/claude-opus-4.7 MODEL_OUTPUT_NAME=claude-opus-4-7 OPENROUTER_PROVIDER=Anthropic)
for pass in 1 2 3; do
  echo "=== opus pass $pass $(date)" >> logs/lending_rerun_opus.log
  env "${OPUS[@]}" .venv/bin/python scripts/study3.py >> logs/lending_rerun_opus.log 2>&1 &
  echo "=== opus_nohint pass $pass $(date)" >> logs/lending_rerun_opus_nohint.log
  env "${OPUS[@]}" NOHINT=1 .venv/bin/python scripts/study3.py >> logs/lending_rerun_opus_nohint.log 2>&1 &
  wait
done
.venv/bin/python scripts/rebuild_study3_summaries.py LendingClub > /dev/null
echo "OPUS DONE $(date)"
