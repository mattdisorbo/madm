#!/bin/bash
#SBATCH -J interp-pilot
#SBATCH -o logs/interp_pilot.%j.out
#SBATCH -e logs/interp_pilot.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
# Qwen3.5-4B interpretability pilot (scripts/interp_pilot.py). Runs in $WORK/madm_interp, a separate
# directory with its own venv; pass extra arguments through, e.g. --limit 6 --stages forward,generate.
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1
export HF_HOME=/work1/harangju/harang/.cache/huggingface
export HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp
mkdir -p "$TMPDIR" logs
.venv/bin/python scripts/interp_pilot.py "$@"
echo "EXIT $? at $(date)"
