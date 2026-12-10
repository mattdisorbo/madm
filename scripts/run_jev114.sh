#!/usr/bin/env bash
# Jev 1.14 (typesafe/jev-1.14, served as jev-1.14-20261014), same protocol, cases and cost settings
# as the Jev 1.13 runs in results/decision_models/full_logged and full_nohint_logged (2026-12-10).
# Output: results/decision_models/jev-1.14/{full_logged,full_nohint_logged}/, one CSV and one
# *_raw.jsonl.gz (every request and full response) per condition. LendingClub uses the fixed loader.
# Each job runs up to 3 passes; finished conditions are skipped, so later passes retry only failures.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
mkdir -p logs
PY=.venv/bin/python
job() {
  local name=$1; shift
  for pass in 1 2 3; do
    echo "=== $name pass $pass $(date)" >> "logs/jev114_${name}.log"
    env JEV_MODEL=typesafe/jev-1.14 N=250 WORKERS=8 "$@" "$PY" scripts/jev_pilot.py >> "logs/jev114_${name}.log" 2>&1
  done
}
for ds in HotelBookings LendingClub WikipediaToxicity MovieLens; do
  job "full_${ds}"   DATASET=$ds RATIOS=none,2,4,8,10,20,50 TAG=jev-1.14/full_logged &
  job "nohint_${ds}" DATASET=$ds NOHINT=1 RATIOS=none TAG=jev-1.14/full_nohint_logged &
done
wait
echo "ALL DONE $(date)"
